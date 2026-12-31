from __future__ import annotations

import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, cast

from recsys_lab.config.loader import dump_yaml_file, load_yaml_file
from recsys_lab.data.processed import load_processed_dataset_manifest, load_ratings_data_from_manifest
from recsys_lab.data.splitters import (
    RatingsSplit,
    official_ml100k_inner_validation_split,
    official_ml100k_paper_faithful_split,
    random_split_with_train_coverage,
)
from recsys_lab.experiments.common import (
    SplitConfig,
    build_base_run_manifest,
    build_run_id,
    git_snapshot,
    paper_faithful_ml100k_inner_split_id,
    paper_faithful_ml100k_split_id,
    ratings_summary,
    reserve_timestamped_artifact_dir,
    split_id,
    split_summary,
    utc_timestamp,
    write_json,
    write_log,
)
from recsys_lab.experiments.performance import PeakMemoryMonitor, StageProfiler, build_system_metrics
from recsys_lab.experiments.runtime import resolve_runtime_threading_config, runtime_execution_context
from recsys_lab.experiments.split_cache import load_or_build_split_cache, resolve_split_cache_policy
from recsys_lab.models.config_schemas import ModelProfileSchema
from recsys_lab.models.registry import (
    ModelAdapter,
    build_cb_semantics,
    model_requirements_payload,
    pydantic_profile_payload,
    validate_model_config_payload,
)
from recsys_lab.utils.manifests import validate_manifest_file
from recsys_lab.utils.paths import discover_repo_root, repo_path_string

from .fit_artifacts import _resolve_fit_artifacts
from .run_report import (
    _build_caches_payload,
    _build_cb_diagnostics,
    _build_model_payload,
    _build_rating_metrics_payload,
)


@dataclass(frozen=True, slots=True)
class ExperimentServices:
    git_snapshot_fn: Callable[[Path], dict[str, Any]]
    paper_faithful_split_fn: Callable[..., RatingsSplit]
    inner_validation_split_fn: Callable[..., RatingsSplit]


DEFAULT_EXPERIMENT_SERVICES = ExperimentServices(
    git_snapshot_fn=git_snapshot,
    paper_faithful_split_fn=official_ml100k_paper_faithful_split,
    inner_validation_split_fn=official_ml100k_inner_validation_split,
)


def build_experiment_services(
    *,
    git_snapshot_fn: Callable[[Path], dict[str, Any]] | None = None,
    paper_faithful_split_fn: Callable[..., RatingsSplit] | None = None,
    inner_validation_split_fn: Callable[..., RatingsSplit] | None = None,
) -> ExperimentServices:
    return ExperimentServices(
        git_snapshot_fn=git_snapshot_fn or DEFAULT_EXPERIMENT_SERVICES.git_snapshot_fn,
        paper_faithful_split_fn=paper_faithful_split_fn or DEFAULT_EXPERIMENT_SERVICES.paper_faithful_split_fn,
        inner_validation_split_fn=inner_validation_split_fn or DEFAULT_EXPERIMENT_SERVICES.inner_validation_split_fn,
    )


def run_unified_experiment(
    *,
    processed_manifest_path: Path,
    model_config_path: Path,
    runtime_config_path: Path,
    device_config_path: Path,
    split_config: SplitConfig,
    model_seed: int,
    repo_root: Path | None = None,
    command: str | None = None,
    model_name: str | None = None,
    split_family: str | None = None,
    inner_validation_seed: int | None = None,
    evaluate_test: bool = True,
    use_split_cache: bool | None = None,
    reuse_precomputed_indices: bool = True,
    use_training_index_cache: bool = False,
    use_cluster_artifact_cache: bool = False,
    services: ExperimentServices | None = None,
) -> dict[str, Any]:
    root = (repo_root or discover_repo_root()).resolve()
    experiment_services = services or DEFAULT_EXPERIMENT_SERVICES

    processed_manifest_path = processed_manifest_path.resolve()
    model_config_path = model_config_path.resolve()
    runtime_config_path = runtime_config_path.resolve()
    device_config_path = device_config_path.resolve()

    processed_manifest = load_processed_dataset_manifest(processed_manifest_path)
    dataset_short_name = str(processed_manifest["dataset_short_name"])
    requested_split_family = split_family or str(processed_manifest["split_family"])

    runtime_config_payload = load_yaml_file(runtime_config_path)
    device_config_payload = load_yaml_file(device_config_path)
    raw_model_config_payload = load_yaml_file(model_config_path)
    adapter, model_profile = validate_model_config_payload(
        raw_model_config_payload,
        expected_model_name=model_name,
    )
    runtime_dtype = adapter.runtime_dtype(model_profile)
    threading_config = resolve_runtime_threading_config(device_config_payload=device_config_payload)
    split_cache_policy = resolve_split_cache_policy(
        split_family=requested_split_family,
        use_split_cache=use_split_cache,
    )
    _validate_cache_options(
        adapter=adapter,
        use_training_index_cache=use_training_index_cache,
        use_cluster_artifact_cache=use_cluster_artifact_cache,
    )

    run_context_slug = _run_context_slug(
        requested_split_family=requested_split_family,
        split_config=split_config,
        inner_validation_seed=inner_validation_seed,
    )
    device_profile_name = str(device_config_payload["device_profile"]["name"])
    timestamp, run_id, run_dir = reserve_timestamped_artifact_dir(
        artifacts_root=root / "artifacts" / "runs",
        id_from_timestamp=lambda reserved_timestamp: build_run_id(
            timestamp=reserved_timestamp,
            dataset_short_name=dataset_short_name,
            model_name=adapter.name,
            device_profile_name=device_profile_name,
            model_seed=model_seed,
            split_id_value=run_context_slug,
        ),
    )

    config_snapshot_path = run_dir / "config_snapshot.yaml"
    metrics_path = run_dir / "metrics.json"
    stdout_log_path = run_dir / "stdout.log"
    run_manifest_path = run_dir / "run_manifest.json"
    git = experiment_services.git_snapshot_fn(root)
    command_string = command or _default_command_string(
        adapter=adapter,
        processed_manifest_path=processed_manifest_path,
        model_config_path=model_config_path,
        runtime_config_path=runtime_config_path,
        device_config_path=device_config_path,
        root=root,
        requested_split_family=requested_split_family,
        split_config=split_config,
        inner_validation_seed=inner_validation_seed,
        evaluate_test=evaluate_test,
        use_split_cache=use_split_cache,
        use_training_index_cache=use_training_index_cache,
        use_cluster_artifact_cache=use_cluster_artifact_cache,
        model_seed=model_seed,
    )
    cb_semantics = _cb_semantics_for_profile(adapter=adapter, model_profile=model_profile)

    with runtime_execution_context(threading_config=threading_config):
        stage_profiler = StageProfiler()
        base_manifest = build_base_run_manifest(
            timestamp=timestamp,
            run_id=run_id,
            command=command_string,
            repo_root=root,
            git=git,
            processed_manifest=processed_manifest,
            processed_manifest_path=processed_manifest_path,
            model_name=adapter.name,
            model_scope=str(model_profile.model.scope),
            model_config_path=model_config_path,
            device_profile_name=device_profile_name,
            runtime_dtype=runtime_dtype,
            device_config_payload=device_config_payload,
            model_seed=model_seed,
            split_config=split_config,
            config_snapshot_path=config_snapshot_path,
            metrics_path=metrics_path,
            stdout_log_path=stdout_log_path,
            split_family_name=requested_split_family,
            split_id_value=run_context_slug,
        )
        base_manifest = {
            **base_manifest,
            "profiling": stage_profiler.to_payload(),
        }
        if cb_semantics is not None:
            base_manifest["cb_semantics"] = cb_semantics

        dump_yaml_file(
            config_snapshot_path,
            {
                "run_id": run_id,
                "command": command_string,
                "inputs": {
                    "processed_manifest": repo_path_string(processed_manifest_path, repo_root=root),
                    "model_config": repo_path_string(model_config_path, repo_root=root),
                    "runtime_config": repo_path_string(runtime_config_path, repo_root=root),
                    "device_config": repo_path_string(device_config_path, repo_root=root),
                },
                "split": asdict(split_config),
                "split_family": requested_split_family,
                "inner_validation_seed": inner_validation_seed,
                "model_seed": model_seed,
                "model_requirements": model_requirements_payload(adapter),
                "use_split_cache": split_cache_policy.effective_use_cache,
                "use_split_cache_policy_requested": split_cache_policy.requested_policy,
                "use_split_cache_decision_reason": split_cache_policy.decision_reason,
                "reuse_precomputed_indices": reuse_precomputed_indices,
                "use_training_index_cache": use_training_index_cache,
                "use_cluster_artifact_cache": use_cluster_artifact_cache,
                "loaded_configs": {
                    "processed_manifest": processed_manifest,
                    "model": raw_model_config_payload,
                    "validated_model": pydantic_profile_payload(model_profile),
                    "runtime": runtime_config_payload,
                    "device": device_config_payload,
                },
            },
        )

        write_log(
            stdout_log_path,
            [
                f"[{timestamp}] run_id={run_id}",
                f"command={command_string}",
                f"processed_manifest={repo_path_string(processed_manifest_path, repo_root=root)}",
            ],
        )
        write_json(run_manifest_path, base_manifest)

        try:
            with stage_profiler.stage("data_load", metadata={"processed_manifest": str(processed_manifest_path)}):
                ratings_data = load_ratings_data_from_manifest(processed_manifest_path)

            split_id_for_cache = str(base_manifest["dataset"]["split_id"])
            with stage_profiler.stage(
                "split_resolution",
                metadata={
                    "split_family": requested_split_family,
                    "split_id": split_id_for_cache,
                    "cache_enabled": split_cache_policy.effective_use_cache,
                },
            ) as split_stage:
                split_result = load_or_build_split_cache(
                    data=ratings_data,
                    dataset_short_name=dataset_short_name,
                    split_family=requested_split_family,
                    split_id=split_id_for_cache,
                    processed_manifest_path=processed_manifest_path,
                    repo_root=root,
                    runtime_config_payload=runtime_config_payload,
                    build_split=lambda: _build_split(
                        ratings_data=ratings_data,
                        processed_manifest_path=processed_manifest_path,
                        requested_split_family=requested_split_family,
                        split_config=split_config,
                        inner_validation_seed=inner_validation_seed,
                        services=experiment_services,
                    ),
                    use_cache=split_cache_policy.effective_use_cache,
                )
                split_stage["cache_status"] = split_result.metadata.cache_status
            split = split_result.split

            with stage_profiler.stage("config_build"):
                model_config = adapter.build_model_config(
                    model_profile,
                    model_seed=model_seed,
                    runtime_dtype=runtime_dtype,
                )
                induction_config = adapter.build_induction_config(
                    model_config, model_seed=model_seed, model_profile=model_profile
                )

            clustering_seconds = 0.0
            with PeakMemoryMonitor() as memory_monitor:
                artifact_resolution = _resolve_fit_artifacts(
                    adapter=adapter,
                    split=split,
                    model_profile=model_profile,
                    induction_config=induction_config,
                    dataset_short_name=dataset_short_name,
                    requested_split_family=requested_split_family,
                    split_id_for_cache=split_id_for_cache,
                    processed_manifest_path=processed_manifest_path,
                    root=root,
                    runtime_config_payload=runtime_config_payload,
                    runtime_dtype=runtime_dtype,
                    use_training_index_cache=use_training_index_cache,
                    use_cluster_artifact_cache=use_cluster_artifact_cache,
                    stage_profiler=stage_profiler,
                )
                fit_artifacts = artifact_resolution["artifacts"]
                clustering_seconds = float(artifact_resolution["cluster_induction_wall_clock_seconds"])

                with stage_profiler.stage("model_initialization"):
                    model = adapter.instantiate(model_config, artifacts=fit_artifacts)

                training_started = perf_counter()
                with stage_profiler.stage(
                    "main_training",
                    metadata={"epochs": _model_epochs(model_config), "train_rows": len(split.train)},
                ):
                    adapter.fit(
                        model,
                        split.train,
                        artifacts=fit_artifacts,
                        reuse_precomputed_indices=reuse_precomputed_indices,
                    )
                training_seconds = perf_counter() - training_started

                inference_started = perf_counter()
                with stage_profiler.stage("inference_train", metadata={"rows": len(split.train)}):
                    train_predictions = model.predict_dataset(split.train)
                validation_predictions = None
                if split.validation is not None:
                    with stage_profiler.stage("inference_validation", metadata={"rows": len(split.validation)}):
                        validation_predictions = model.predict_dataset(split.validation)
                test_predictions = None
                if evaluate_test:
                    with stage_profiler.stage("inference_test", metadata={"rows": len(split.test)}):
                        test_predictions = model.predict_dataset(split.test)
                inference_seconds = perf_counter() - inference_started

            inference_rows = len(split.train)
            if split.validation is not None:
                inference_rows += len(split.validation)
            if evaluate_test:
                inference_rows += len(split.test)

            system_metrics = build_system_metrics(
                train_rows=len(split.train),
                epochs=_model_epochs(model_config),
                training_wall_clock_seconds=training_seconds,
                inference_rows=inference_rows,
                inference_wall_clock_seconds=inference_seconds,
                peak_memory_bytes=memory_monitor.peak_rss_bytes,
                baseline_memory_bytes=memory_monitor.start_rss_bytes,
                model=model,
                epoch_durations_seconds=getattr(model, "epoch_durations_seconds", []),
                train_time_total_seconds=(
                    clustering_seconds + training_seconds
                    if adapter.requirements.needs_cluster_artifacts
                    else training_seconds
                ),
                extra_fields=(
                    {
                        "cluster_induction_wall_clock_seconds": float(clustering_seconds),
                        "main_training_wall_clock_seconds": float(training_seconds),
                    }
                    if adapter.requirements.needs_cluster_artifacts
                    else None
                ),
            )

            profiling_payload = stage_profiler.to_payload()
            caches_payload = _build_caches_payload(
                split_result=split_result,
                artifact_resolution=artifact_resolution,
                repo_root=root,
            )
            model_payload = _build_model_payload(
                adapter=adapter,
                model=model,
                model_config=model_config,
                model_profile=model_profile,
                fit_artifacts=fit_artifacts,
                split_result=split_result,
                artifact_resolution=artifact_resolution,
                split_id_for_cache=split_id_for_cache,
                split_cache_policy=split_cache_policy,
                use_training_index_cache=use_training_index_cache,
                use_cluster_artifact_cache=use_cluster_artifact_cache,
                reuse_precomputed_indices=reuse_precomputed_indices,
                repo_root=root,
                cb_semantics=cb_semantics,
            )

            metrics_payload: dict[str, Any] = {
                "run_id": run_id,
                "profiling": profiling_payload,
                "caches": caches_payload,
                "dataset": ratings_summary(ratings_data),
                "split": {
                    "family": requested_split_family,
                    **asdict(split_config),
                    "inner_validation_seed": inner_validation_seed,
                    "test_metrics_available": evaluate_test,
                    **split_summary(split),
                },
                "model": model_payload,
                "timing": {
                    "training_wall_clock_seconds": training_seconds,
                    "inference_wall_clock_seconds": inference_seconds,
                    **(
                        {"cluster_induction_wall_clock_seconds": clustering_seconds}
                        if adapter.requirements.needs_cluster_artifacts
                        else {}
                    ),
                },
                "system_metrics": system_metrics,
                "metrics": _build_rating_metrics_payload(
                    train_ratings=split.train.ratings,
                    train_predictions=train_predictions,
                    validation_ratings=None if split.validation is None else split.validation.ratings,
                    validation_predictions=validation_predictions,
                    test_ratings=split.test.ratings if evaluate_test else None,
                    test_predictions=test_predictions,
                    rating_min=ratings_data.rating_min,
                    rating_max=ratings_data.rating_max,
                ),
            }
            if cb_semantics is not None:
                metrics_payload["cb_semantics"] = cb_semantics
                metrics_payload["cb_diagnostics"] = _build_cb_diagnostics(
                    model=model,
                    train_data=split.train,
                    fit_artifacts=fit_artifacts,
                    cb_semantics=cb_semantics,
                )
            write_json(metrics_path, metrics_payload)

            finished_at = utc_timestamp()
            validation_rmse = metrics_payload["metrics"]["validation_rmse"]
            test_rmse = metrics_payload["metrics"]["test_rmse"]
            validation_rmse_display = "NA" if validation_rmse is None else format(validation_rmse, ".6f")
            test_rmse_display = "NA" if test_rmse is None else format(test_rmse, ".6f")
            write_log(
                stdout_log_path,
                [
                    f"[{timestamp}] run_id={run_id}",
                    f"command={command_string}",
                    f"processed_manifest={repo_path_string(processed_manifest_path, repo_root=root)}",
                    (
                        f"train_rows={len(split.train)} "
                        f"validation_rows={0 if split.validation is None else len(split.validation)} "
                        f"test_rows={len(split.test)}"
                    ),
                    (
                        "rmse "
                        f"train={metrics_payload['metrics']['train_rmse']:.6f} "
                        f"validation={validation_rmse_display} "
                        f"test={test_rmse_display}"
                    ),
                    f"training_wall_clock_seconds={training_seconds:.6f}",
                    (
                        "system_metrics "
                        f"ratings_per_second_train={system_metrics['ratings_per_second_train']:.6f} "
                        f"ratings_per_second_inference={system_metrics['ratings_per_second_inference']:.6f} "
                        f"peak_memory_mb={system_metrics['peak_memory_mb']:.6f} "
                        f"model_size_mb={system_metrics['model_size_mb']:.6f}"
                    ),
                    (
                        "stage_profile "
                        f"stage_count={profiling_payload['stage_count']} "
                        "total_profiled_wall_clock_seconds="
                        f"{profiling_payload['total_profiled_wall_clock_seconds']:.6f}"
                    ),
                    f"[{finished_at}] status=completed",
                ],
            )

            completed_manifest = {
                **base_manifest,
                "status": "completed",
                "generated_at_utc": finished_at,
                "profiling": profiling_payload,
                "caches": caches_payload,
                "timing": {
                    **base_manifest["timing"],
                    "finished_at_utc": finished_at,
                },
            }
            write_json(run_manifest_path, completed_manifest)
            validate_manifest_file(run_manifest_path, repo_root=root)
            return {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "run_manifest": str(run_manifest_path),
                "metrics": metrics_payload["metrics"],
            }
        except Exception:
            finished_at = utc_timestamp()
            profiling_payload = stage_profiler.to_payload()
            write_log(
                stdout_log_path,
                [
                    f"[{timestamp}] run_id={run_id}",
                    f"command={command_string}",
                    f"[{finished_at}] status=failed",
                    traceback.format_exc().strip(),
                ],
            )
            failed_manifest = {
                **base_manifest,
                "status": "failed",
                "generated_at_utc": finished_at,
                "profiling": profiling_payload,
                "timing": {
                    **base_manifest["timing"],
                    "finished_at_utc": finished_at,
                },
            }
            write_json(run_manifest_path, failed_manifest)
            validate_manifest_file(run_manifest_path, repo_root=root)
            raise


def _validate_cache_options(
    *,
    adapter: type[ModelAdapter],
    use_training_index_cache: bool,
    use_cluster_artifact_cache: bool,
) -> None:
    requirements = adapter.requirements
    if use_training_index_cache and not (
        requirements.needs_implicit_history or requirements.needs_explicit_feedback
    ):
        raise ValueError(f"training-index cache is not applicable to model '{adapter.name}'")
    if use_cluster_artifact_cache and not requirements.needs_cluster_artifacts:
        raise ValueError(f"cluster-artifact cache is not applicable to model '{adapter.name}'")


def _run_context_slug(
    *,
    requested_split_family: str,
    split_config: SplitConfig,
    inner_validation_seed: int | None,
) -> str:
    if requested_split_family == "paper_faithful_ml100k_v1":
        return paper_faithful_ml100k_split_id(split_config.seed)
    if requested_split_family == "paper_faithful_ml100k_inner_v1":
        if inner_validation_seed is None:
            raise ValueError("inner_validation_seed is required for paper_faithful_ml100k_inner_v1")
        return paper_faithful_ml100k_inner_split_id(
            fold_index=split_config.seed,
            validation_ratio=split_config.validation_ratio,
            inner_seed=inner_validation_seed,
        )
    return split_id(requested_split_family, split_config)


def _build_split(
    *,
    ratings_data,
    processed_manifest_path: Path,
    requested_split_family: str,
    split_config: SplitConfig,
    inner_validation_seed: int | None,
    services: ExperimentServices,
) -> RatingsSplit:
    if requested_split_family == "benchmark_random_v1":
        return random_split_with_train_coverage(
            ratings_data,
            train_ratio=split_config.train_ratio,
            validation_ratio=split_config.validation_ratio,
            seed=split_config.seed,
        )
    if requested_split_family == "paper_faithful_ml100k_v1":
        return services.paper_faithful_split_fn(
            ratings_data,
            processed_manifest_path=processed_manifest_path,
            fold_index=split_config.seed,
        )
    if requested_split_family == "paper_faithful_ml100k_inner_v1":
        if inner_validation_seed is None:
            raise ValueError("inner_validation_seed is required for paper_faithful_ml100k_inner_v1")
        return services.inner_validation_split_fn(
            ratings_data,
            processed_manifest_path=processed_manifest_path,
            fold_index=split_config.seed,
            validation_ratio=split_config.validation_ratio,
            inner_seed=inner_validation_seed,
        )
    raise ValueError(f"unsupported split family: {requested_split_family}")


def _default_command_string(
    *,
    adapter: type[ModelAdapter],
    processed_manifest_path: Path,
    model_config_path: Path,
    runtime_config_path: Path,
    device_config_path: Path,
    root: Path,
    requested_split_family: str,
    split_config: SplitConfig,
    inner_validation_seed: int | None,
    evaluate_test: bool,
    use_split_cache: bool | None,
    use_training_index_cache: bool,
    use_cluster_artifact_cache: bool,
    model_seed: int,
) -> str:
    split_cache_fragment = (
        "" if use_split_cache is None else f"--split-cache {'enable' if use_split_cache else 'disable'} "
    )
    return (
        "recsys-lab train "
        f"--model {adapter.name} "
        f"--processed-manifest {repo_path_string(processed_manifest_path, repo_root=root)} "
        f"--model-config {repo_path_string(model_config_path, repo_root=root)} "
        f"--runtime-config {repo_path_string(runtime_config_path, repo_root=root)} "
        f"--device-config {repo_path_string(device_config_path, repo_root=root)} "
        f"--split-family {requested_split_family} "
        f"--train-ratio {split_config.train_ratio} "
        f"--validation-ratio {split_config.validation_ratio} "
        f"--split-seed {split_config.seed} "
        f"{'' if inner_validation_seed is None else f'--inner-validation-seed {inner_validation_seed} '}"
        f"{'' if evaluate_test else '--skip-test-eval '}"
        f"{split_cache_fragment}"
        f"{'--training-index-cache ' if use_training_index_cache else '--disable-training-index-cache '}"
        f"{'--cluster-artifact-cache ' if use_cluster_artifact_cache else '--disable-cluster-artifact-cache '}"
        f"--model-seed {model_seed}"
    )


def _cb_semantics_for_profile(
    *,
    adapter: type[ModelAdapter],
    model_profile: ModelProfileSchema,
) -> dict[str, Any] | None:
    alpha = adapter.cb_alpha(model_profile)
    if alpha is None:
        return None
    return build_cb_semantics(alpha)


def _model_epochs(model_config: object) -> int:
    return int(cast(Any, model_config).epochs)
