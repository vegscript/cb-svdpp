from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from recsys_lab.experiments.split_cache import SplitCacheResult
from recsys_lab.metrics import rating_error_metrics
from recsys_lab.models.cb_asvdpp import CBASVDppRecommender
from recsys_lab.models.cb_svdpp import CBSVDppRecommender
from recsys_lab.models.config_schemas import ModelProfileSchema
from recsys_lab.models.registry import (
    FitArtifacts,
    ModelAdapter,
    model_requirements_payload,
)
from recsys_lab.utils.paths import repo_path_string

from .fit_artifacts import _clustering_config


def _build_rating_metrics_payload(
    *,
    train_ratings: np.ndarray,
    train_predictions: np.ndarray,
    validation_ratings: np.ndarray | None,
    validation_predictions: np.ndarray | None,
    test_ratings: np.ndarray | None,
    test_predictions: np.ndarray | None,
    rating_min: float,
    rating_max: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for name, ratings, predictions in (
        ("train", train_ratings, train_predictions),
        ("validation", validation_ratings, validation_predictions),
        ("test", test_ratings, test_predictions),
    ):
        if ratings is None or predictions is None:
            payload[name] = payload[f"{name}_rmse"] = None
            continue
        metrics = rating_error_metrics(ratings, predictions, rating_min=rating_min, rating_max=rating_max)
        payload[name] = metrics
        payload.update({f"{name}_{key}": value for key, value in metrics.items()})
    return payload


def _build_caches_payload(
    *,
    split_result: SplitCacheResult,
    artifact_resolution: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "split": {
            "status": split_result.metadata.cache_status,
            "manifest": repo_path_string(split_result.metadata.cache_manifest_path, repo_root=repo_root),
            "cache_root": repo_path_string(split_result.metadata.cache_root, repo_root=repo_root),
            "source_fingerprint_sha256": split_result.metadata.source_fingerprint.sha256,
        }
    }
    history_result = artifact_resolution["user_history_result"]
    if history_result is not None:
        payload["training_user_history"] = {
            "status": history_result.metadata.cache_status,
            "manifest": repo_path_string(history_result.metadata.cache_manifest_path, repo_root=repo_root),
            "cache_root": repo_path_string(history_result.metadata.cache_root, repo_root=repo_root),
            "train_fingerprint_sha256": history_result.metadata.train_fingerprint.sha256,
        }
    explicit_result = artifact_resolution["explicit_feedback_result"]
    if explicit_result is not None:
        payload["training_explicit_feedback"] = {
            "status": explicit_result.metadata.cache_status,
            "manifest": repo_path_string(explicit_result.metadata.cache_manifest_path, repo_root=repo_root),
            "cache_root": repo_path_string(explicit_result.metadata.cache_root, repo_root=repo_root),
            "train_fingerprint_sha256": explicit_result.metadata.train_fingerprint.sha256,
        }
    cluster_result = artifact_resolution["cluster_artifact_result"]
    if cluster_result is not None:
        payload["cluster_artifacts"] = {
            "status": cluster_result.metadata.cache_status,
            "manifest": repo_path_string(cluster_result.metadata.cache_manifest_path, repo_root=repo_root),
            "cache_root": repo_path_string(cluster_result.metadata.cache_root, repo_root=repo_root),
            "cache_key": cluster_result.metadata.cache_key,
            "cache_fingerprint_sha256": cluster_result.metadata.cache_fingerprint_sha256,
            "train_fingerprint_sha256": cluster_result.metadata.train_fingerprint.sha256,
        }
    cluster_history_result = artifact_resolution["cluster_history_result"]
    if cluster_history_result is not None:
        payload["user_cluster_history"] = {
            "status": cluster_history_result.metadata.cache_status,
            "manifest": repo_path_string(cluster_history_result.metadata.cache_manifest_path, repo_root=repo_root),
            "cache_root": repo_path_string(cluster_history_result.metadata.cache_root, repo_root=repo_root),
            "cache_key": cluster_history_result.metadata.cache_key,
            "cache_fingerprint_sha256": cluster_history_result.metadata.cache_fingerprint_sha256,
            "train_fingerprint_sha256": cluster_history_result.metadata.train_fingerprint.sha256,
        }
    return payload


def _build_model_payload(
    *,
    adapter: type[ModelAdapter],
    model: object,
    model_config: object,
    model_profile: ModelProfileSchema,
    fit_artifacts: FitArtifacts,
    split_result: SplitCacheResult,
    artifact_resolution: dict[str, Any],
    split_id_for_cache: str,
    split_cache_policy,
    use_training_index_cache: bool,
    use_cluster_artifact_cache: bool,
    reuse_precomputed_indices: bool,
    repo_root: Path,
    cb_semantics: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": adapter.name,
        "family": adapter.family,
        "scope": str(model_profile.model.scope),
        "config": adapter.config_payload(model_config),
        "requirements": model_requirements_payload(adapter),
        "available_fit_artifacts": fit_artifacts.available_artifact_names(),
        "precomputed_index_reuse": reuse_precomputed_indices,
        "split_cache": {
            "enabled": split_cache_policy.effective_use_cache,
            "requested_policy": split_cache_policy.requested_policy,
            "decision_reason": split_cache_policy.decision_reason,
            "split_id": split_id_for_cache,
            "status": split_result.metadata.cache_status,
            "manifest": repo_path_string(split_result.metadata.cache_manifest_path, repo_root=repo_root),
        },
    }
    training_backend = getattr(model, "training_backend_effective", None)
    if training_backend is not None:
        payload["training_backend_effective"] = training_backend
    if cb_semantics is not None:
        payload["cb_semantics"] = cb_semantics

    history_result = artifact_resolution["user_history_result"]
    explicit_result = artifact_resolution["explicit_feedback_result"]
    cluster_history_result = artifact_resolution["cluster_history_result"]
    cluster_result = artifact_resolution["cluster_artifact_result"]

    if history_result is not None or explicit_result is not None or cluster_history_result is not None:
        training_index_cache: dict[str, Any] = {
            "enabled": use_training_index_cache,
            "split_id": split_id_for_cache,
        }
        if history_result is not None:
            training_index_cache["cache_root"] = repo_path_string(
                history_result.metadata.cache_root,
                repo_root=repo_root,
            )
            training_index_cache["train_fingerprint_sha256"] = history_result.metadata.train_fingerprint.sha256
            training_index_cache["user_history"] = {
                "status": history_result.metadata.cache_status,
                "manifest": repo_path_string(history_result.metadata.cache_manifest_path, repo_root=repo_root),
            }
            payload["implicit_summary"] = _implicit_summary(history_result.index)
        if explicit_result is not None:
            training_index_cache["cache_root"] = repo_path_string(
                explicit_result.metadata.cache_root,
                repo_root=repo_root,
            )
            training_index_cache["train_fingerprint_sha256"] = explicit_result.metadata.train_fingerprint.sha256
            training_index_cache["explicit_feedback"] = {
                "status": explicit_result.metadata.cache_status,
                "manifest": repo_path_string(explicit_result.metadata.cache_manifest_path, repo_root=repo_root),
            }
            payload["explicit_summary"] = _explicit_summary(explicit_result.index)
        if cluster_history_result is not None:
            training_index_cache["user_cluster_history"] = {
                "enabled": use_cluster_artifact_cache,
                "status": cluster_history_result.metadata.cache_status,
                "manifest": repo_path_string(cluster_history_result.metadata.cache_manifest_path, repo_root=repo_root),
                "cache_root": repo_path_string(cluster_history_result.metadata.cache_root, repo_root=repo_root),
                "cache_key": cluster_history_result.metadata.cache_key,
                "cache_fingerprint_sha256": cluster_history_result.metadata.cache_fingerprint_sha256,
                "train_fingerprint_sha256": cluster_history_result.metadata.train_fingerprint.sha256,
            }
        payload["training_index_cache"] = training_index_cache

    if cluster_result is not None:
        cluster_cache_payload = {
            "enabled": use_cluster_artifact_cache,
            "status": cluster_result.metadata.cache_status,
            "manifest": repo_path_string(cluster_result.metadata.cache_manifest_path, repo_root=repo_root),
            "cache_root": repo_path_string(cluster_result.metadata.cache_root, repo_root=repo_root),
            "cache_key": cluster_result.metadata.cache_key,
            "cache_fingerprint_sha256": cluster_result.metadata.cache_fingerprint_sha256,
            "train_fingerprint_sha256": cluster_result.metadata.train_fingerprint.sha256,
        }
        payload["cluster_artifact_cache"] = cluster_cache_payload
        payload["cluster_history_cache"] = (
            None
            if cluster_history_result is None
            else payload["training_index_cache"]["user_cluster_history"]
        )
        payload["clustering"] = _clustering_payload(
            model_profile=model_profile,
            fit_artifacts=fit_artifacts,
            artifact_resolution=artifact_resolution,
        )
    return payload


def _implicit_summary(index) -> dict[str, Any]:
    counts = index.counts.astype("int64", copy=False)
    return {
        "users_with_history": int((counts > 0).sum()),
        "mean_history_size": float(counts.mean()),
        "max_history_size": int(counts.max()),
    }


def _explicit_summary(index) -> dict[str, Any]:
    counts = index.counts.astype("int64", copy=False)
    return {
        "users_with_explicit_history": int((counts > 0).sum()),
        "mean_explicit_history_size": float(counts.mean()),
        "max_explicit_history_size": int(counts.max()),
    }


def _clustering_payload(
    *,
    model_profile: ModelProfileSchema,
    fit_artifacts: FitArtifacts,
    artifact_resolution: dict[str, Any],
) -> dict[str, Any]:
    cluster_artifacts = fit_artifacts.cluster_artifacts
    history_index = fit_artifacts.user_history_index
    cluster_history_index = fit_artifacts.user_cluster_history_index
    if cluster_artifacts is None or history_index is None or cluster_history_index is None:
        raise ValueError("clustering payload requires cluster, user-history, and user-cluster-history artifacts")

    clustering_config = _clustering_config(model_profile)
    history_counts = history_index.counts.astype("int64", copy=False)
    per_user_active_cluster_counts = np.diff(cluster_history_index.indptr).astype("int64", copy=False)
    r_star_counts = cluster_artifacts.r_star_counts.astype("int64", copy=False)
    nonempty_cluster_pairs = int((r_star_counts > 0).sum())
    total_cluster_pairs = int(r_star_counts.size)
    observed = cluster_artifacts.r_star_means[r_star_counts > 0]
    return {
        "induction_model": "biased_mf",
        "induction_config": asdict(artifact_resolution["induction_config"]),
        "algorithm": clustering_config.algorithm,
        "kmeans_n_init": clustering_config.kmeans_n_init,
        "train_only_assignments": True,
        "fixed_assignments_during_cb_training": True,
        "r_star_role": "diagnostic_only",
        "n_user_clusters": int(cluster_artifacts.r_star_counts.shape[0]),
        "n_item_clusters": int(cluster_artifacts.r_star_counts.shape[1]),
        "user_cluster_summary": _cluster_size_summary(cluster_artifacts.user_cluster_sizes),
        "item_cluster_summary": _cluster_size_summary(cluster_artifacts.item_cluster_sizes),
        "history_cluster_summary": {
            "mean_active_item_clusters_per_user": float(per_user_active_cluster_counts.mean()),
            "max_active_item_clusters_per_user": int(per_user_active_cluster_counts.max()),
            "users_with_history": int((history_counts > 0).sum()),
        },
        "r_star_summary": {
            "nonempty_pairs": nonempty_cluster_pairs,
            "total_pairs": total_cluster_pairs,
            "density": float(nonempty_cluster_pairs / total_cluster_pairs) if total_cluster_pairs else 0.0,
            "observed_rating_min": None if observed.size == 0 else float(observed.min()),
            "observed_rating_max": None if observed.size == 0 else float(observed.max()),
        },
        "induction_diagnostics": {
            "train_rmse": cluster_artifacts.induction_train_rmse,
            "user_kmeans_inertia": cluster_artifacts.user_kmeans_inertia,
            "item_kmeans_inertia": cluster_artifacts.item_kmeans_inertia,
        },
    }


def _cluster_size_summary(sizes: np.ndarray) -> dict[str, Any]:
    size_values = np.asarray(sizes, dtype=np.int64)
    if size_values.size == 0:
        return {
            "min_size": None,
            "max_size": None,
            "mean_size": None,
            "empty_cluster_count": 0,
            "near_empty_cluster_count_le1": 0,
            "nonempty_cluster_count": 0,
        }
    return {
        "min_size": int(size_values.min()),
        "max_size": int(size_values.max()),
        "mean_size": float(size_values.mean()),
        "empty_cluster_count": int((size_values == 0).sum()),
        "near_empty_cluster_count_le1": int((size_values <= 1).sum()),
        "nonempty_cluster_count": int((size_values > 0).sum()),
    }


def _build_cb_diagnostics(
    *,
    model: object,
    train_data,
    fit_artifacts: FitArtifacts,
    cb_semantics: dict[str, Any],
) -> dict[str, Any]:
    cluster_artifacts = fit_artifacts.cluster_artifacts
    missing_expected_artifacts = _missing_expected_cb_artifacts(fit_artifacts)
    missing_expected_model_fields = _missing_expected_cb_model_fields(model)
    diagnostic_warnings: list[str] = []

    user_cluster_sizes = (
        np.asarray(cluster_artifacts.user_cluster_sizes, dtype=np.int64)
        if cluster_artifacts is not None
        else np.asarray([], dtype=np.int64)
    )
    item_cluster_sizes = (
        np.asarray(cluster_artifacts.item_cluster_sizes, dtype=np.int64)
        if cluster_artifacts is not None
        else np.asarray([], dtype=np.int64)
    )

    contribution: np.ndarray | None = None
    try:
        sample_indices = _diagnostic_sample_indices(train_data, max_rows=10_000)
        users = train_data.user_ids[sample_indices]
        items = train_data.item_ids[sample_indices]
        actual = model.predict_many(users, items, clip=False)
        alpha_zero = _predict_alpha_zero(model=model, user_ids=users, item_ids=items)
        contribution = np.asarray(actual - alpha_zero, dtype=np.float64)
        diagnostic_sample_rows = int(sample_indices.shape[0])
    except Exception as exc:  # pragma: no cover - defensive diagnostic path
        diagnostic_sample_rows = 0
        diagnostic_warnings.append(f"cluster contribution diagnostic failed: {type(exc).__name__}: {exc}")

    individual_factor_norm_mean = _factor_norm_mean(
        model,
        ("user_factors", "item_factors"),
    )
    cluster_factor_norm_mean = _factor_norm_mean(
        model,
        ("user_cluster_factors", "item_cluster_factors"),
    )
    cluster_to_individual_norm_ratio = _safe_ratio(
        numerator=cluster_factor_norm_mean,
        denominator=individual_factor_norm_mean,
    )
    cluster_contribution_measured = (
        _cluster_contribution_measured(contribution) if contribution is not None else None
    )
    return {
        "alpha": float(cb_semantics["alpha"]),
        "effective_alpha": float(cb_semantics["alpha"]),
        "cluster_artifacts_present": cluster_artifacts is not None,
        "user_cluster_count": int(user_cluster_sizes.size) if cluster_artifacts is not None else None,
        "item_cluster_count": int(item_cluster_sizes.size) if cluster_artifacts is not None else None,
        "empty_user_clusters": _empty_cluster_count(user_cluster_sizes),
        "empty_item_clusters": _empty_cluster_count(item_cluster_sizes),
        "user_cluster_size_min": _cluster_size_min(user_cluster_sizes),
        "user_cluster_size_max": _cluster_size_max(user_cluster_sizes),
        "item_cluster_size_min": _cluster_size_min(item_cluster_sizes),
        "item_cluster_size_max": _cluster_size_max(item_cluster_sizes),
        "individual_factor_norm_mean": individual_factor_norm_mean,
        "cluster_factor_norm_mean": cluster_factor_norm_mean,
        "cluster_to_individual_norm_ratio": cluster_to_individual_norm_ratio,
        "implicit_factor_norm_mean": _factor_norm_mean(model, ("implicit_factors",)),
        "implicit_cluster_factor_norm_mean": _factor_norm_mean(model, ("implicit_cluster_factors",)),
        "explicit_factor_norm_mean": _factor_norm_mean(model, ("explicit_factors",)),
        "explicit_cluster_factor_norm_mean": _factor_norm_mean(model, ("explicit_cluster_factors",)),
        "missing_expected_artifacts": missing_expected_artifacts,
        "missing_expected_model_fields": missing_expected_model_fields,
        "diagnostic_claim_ready": False,
        "diagnostic_warnings": diagnostic_warnings,
        "cluster_contribution_config_enabled": bool(cb_semantics["cluster_contribution_config_enabled"]),
        "cluster_contribution_measured": cluster_contribution_measured,
        "cb_claim_eligible": bool(cb_semantics["cb_claim_eligible"]),
        "claim_gate_reason": str(cb_semantics["claim_gate_reason"]),
        "cluster_factor_norm_ratio": cluster_to_individual_norm_ratio,
        "average_absolute_cluster_prediction_contribution": (
            float(np.mean(np.abs(contribution))) if contribution is not None else None
        ),
        "diagnostic_sample_rows": diagnostic_sample_rows,
        "r_star_density": (
            _r_star_density(cluster_artifacts.r_star_counts) if cluster_artifacts is not None else None
        ),
        "cluster_size_distribution": {
            "users": _cluster_size_summary(user_cluster_sizes),
            "items": _cluster_size_summary(item_cluster_sizes),
        },
        "cluster_coverage": {
            "user_cluster_coverage": _cluster_coverage(user_cluster_sizes),
            "item_cluster_coverage": _cluster_coverage(item_cluster_sizes),
        },
        "alpha_zero_ablation_reference": {
            "available": False,
            "reason": "no same-split alpha=0 reference run was supplied to the unified runner",
        },
    }


def _missing_expected_cb_artifacts(fit_artifacts: FitArtifacts) -> list[str]:
    missing: list[str] = []
    if fit_artifacts.cluster_artifacts is None:
        missing.append("cluster_artifacts")
    if fit_artifacts.user_cluster_history_index is None:
        missing.append("user_cluster_history_index")
    return missing


def _missing_expected_cb_model_fields(model: object) -> list[str]:
    if isinstance(model, CBSVDppRecommender):
        expected = (
            "user_factors",
            "item_factors",
            "implicit_factors",
            "user_cluster_factors",
            "item_cluster_factors",
            "implicit_cluster_factors",
            "user_histories",
            "user_cluster_histories",
        )
    elif isinstance(model, CBASVDppRecommender):
        expected = (
            "user_factors",
            "item_factors",
            "explicit_factors",
            "implicit_factors",
            "user_cluster_factors",
            "item_cluster_factors",
            "explicit_cluster_factors",
            "implicit_cluster_factors",
            "explicit_feedback",
            "implicit_history",
            "implicit_cluster_history",
        )
    else:
        return ["unsupported_cb_model_type"]
    return [name for name in expected if getattr(model, name, None) is None]


def _cluster_contribution_measured(contribution: np.ndarray | None) -> bool:
    if contribution is None:
        return False
    values = np.asarray(contribution, dtype=np.float64)
    return bool(values.size and np.max(np.abs(values)) > 1.0e-12)


def _empty_cluster_count(sizes: np.ndarray) -> int | None:
    values = np.asarray(sizes, dtype=np.int64)
    return int((values == 0).sum()) if values.size else None


def _cluster_size_min(sizes: np.ndarray) -> int | None:
    values = np.asarray(sizes, dtype=np.int64)
    return int(values.min()) if values.size else None


def _cluster_size_max(sizes: np.ndarray) -> int | None:
    values = np.asarray(sizes, dtype=np.int64)
    return int(values.max()) if values.size else None


def _diagnostic_sample_indices(data, *, max_rows: int) -> np.ndarray:
    row_count = len(data)
    if row_count <= max_rows:
        return np.arange(row_count, dtype=np.int64)
    return np.unique(np.linspace(0, row_count - 1, num=max_rows, dtype=np.int64))


def _r_star_density(r_star_counts: np.ndarray) -> float:
    counts = np.asarray(r_star_counts)
    return float((counts > 0).sum() / counts.size) if counts.size else 0.0


def _cluster_coverage(sizes: np.ndarray) -> float:
    size_values = np.asarray(sizes)
    return float((size_values > 0).sum() / size_values.size) if size_values.size else 0.0


def _factor_norm_mean(model: object, factor_names: tuple[str, ...]) -> float | None:
    row_norms: list[np.ndarray] = []
    for factor_name in factor_names:
        factor = getattr(model, factor_name, None)
        if factor is None:
            continue
        values = np.asarray(factor, dtype=np.float64)
        if values.size == 0:
            continue
        if values.ndim == 1:
            row_norms.append(np.abs(values))
        else:
            rows = values.reshape(values.shape[0], -1)
            row_norms.append(np.linalg.norm(rows, axis=1))
    if not row_norms:
        return None
    return float(np.mean(np.concatenate(row_norms)))


def _safe_ratio(*, numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    return float(numerator / denominator)


def _predict_alpha_zero(*, model: object, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
    if isinstance(model, CBSVDppRecommender):
        return _predict_cb_svdpp_alpha_zero(model=model, user_ids=user_ids, item_ids=item_ids)
    if isinstance(model, CBASVDppRecommender):
        return _predict_cb_asvdpp_alpha_zero(model=model, user_ids=user_ids, item_ids=item_ids)
    raise TypeError("alpha-zero CB diagnostic supports cb_svdpp and cb_asvdpp models")


def _predict_cb_svdpp_alpha_zero(
    *,
    model: CBSVDppRecommender,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
) -> np.ndarray:
    if (
        model.user_bias is None
        or model.item_bias is None
        or model.user_factors is None
        or model.item_factors is None
        or model.implicit_factors is None
        or model.user_histories is None
    ):
        raise RuntimeError("model parameters are not initialized")
    users = np.asarray(user_ids, dtype=np.int64)
    items = np.asarray(item_ids, dtype=np.int64)
    contexts = model.user_factors.astype(np.float64, copy=True)
    for user_id in np.unique(users):
        history = model.user_histories.items_for_user(int(user_id))
        if history.size > 0:
            norm = float(model.user_histories.norms[int(user_id)])
            contexts[int(user_id)] += norm * np.sum(
                model.implicit_factors[history].astype(np.float64, copy=False),
                axis=0,
            )
    return np.asarray(
        model.global_mean
        + model.user_bias[users].astype(np.float64, copy=False)
        + model.item_bias[items].astype(np.float64, copy=False)
        + np.sum(contexts[users] * model.item_factors[items].astype(np.float64, copy=False), axis=1),
        dtype=np.float64,
    )


def _predict_cb_asvdpp_alpha_zero(
    *,
    model: CBASVDppRecommender,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
) -> np.ndarray:
    if (
        model.user_bias is None
        or model.item_bias is None
        or model.user_factors is None
        or model.item_factors is None
        or model.explicit_factors is None
        or model.implicit_factors is None
        or model.explicit_feedback is None
        or model.implicit_history is None
    ):
        raise RuntimeError("model parameters are not initialized")
    users = np.asarray(user_ids, dtype=np.int64)
    items = np.asarray(item_ids, dtype=np.int64)
    contexts = model.user_factors.astype(np.float64, copy=True)
    for user_id in np.unique(users):
        user_index = int(user_id)
        explicit_items = model.explicit_feedback.items_for_user(user_index)
        if explicit_items.size > 0:
            explicit_ratings = model.explicit_feedback.ratings_for_user(user_index).astype(np.float64, copy=False)
            residual_weights = explicit_ratings - (
                model.global_mean
                + float(model.user_bias[user_index])
                + model.item_bias[explicit_items].astype(np.float64, copy=False)
            )
            contexts[user_index] += float(model.explicit_feedback.norms[user_index]) * np.sum(
                residual_weights[:, None] * model.explicit_factors[explicit_items].astype(np.float64, copy=False),
                axis=0,
            )
        implicit_items = model.implicit_history.items_for_user(user_index)
        if implicit_items.size > 0:
            contexts[user_index] += float(model.implicit_history.norms[user_index]) * np.sum(
                model.implicit_factors[implicit_items].astype(np.float64, copy=False),
                axis=0,
            )
    return np.asarray(
        model.global_mean
        + model.user_bias[users].astype(np.float64, copy=False)
        + model.item_bias[items].astype(np.float64, copy=False)
        + np.sum(contexts[users] * model.item_factors[items].astype(np.float64, copy=False), axis=1),
        dtype=np.float64,
    )
