"""Profile a reference fit or record a validation trajectory in a fresh process."""

import argparse
import json
import os
import resource
import subprocess
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from recsys_lab.metrics import mae, rmse
from scripts.classic_study import BayesianTrial, Trial, design, fingerprint
from scripts.stream_bayes import posterior_mean
from scripts.study_inputs import REGISTRY, verify


def split_identity(train, validation):
    return dict(
        train_rows=len(train),
        validation_rows=len(validation),
        train_hash=fingerprint(train.row_indices),
        validation_hash=fingerprint(validation.row_indices),
    )


def history_visits(model, train):
    """Count one history traversal per rating or per contiguous user block."""
    offsets = (model.user_histories.indptr, model.user_cluster_histories.indptr)
    if model.config.sgd_order == "user":
        items, groups = (int(ptr[-1]) for ptr in offsets)
    else:
        ratings = np.bincount(train.user_ids, minlength=train.n_users)
        items, groups = (int(ratings @ np.diff(ptr)) for ptr in offsets)
    return dict(item_visits_per_pass=items, group_visits_per_pass=groups)


def profile(train, validation, trial, seed):
    bayes = isinstance(trial, BayesianTrial)
    if bayes:
        import myfm  # noqa: F401  Keep imports outside the timed fit.

    start_cpu = process_time()
    start = perf_counter()
    if bayes:
        model = trial.model(seed)
        features = design(train)
        ready = perf_counter()
        trial.fit(model, train, features)
        del features

        def predict():
            return np.clip(model.predict(design(validation)), train.rating_min, train.rating_max)
    else:
        model = trial.model(train, seed)
        ready = perf_counter()
        model.fit(train)

        def predict():
            return model.predict_dataset(validation)

    fitted = perf_counter()
    fit_cpu = process_time() - start_cpu
    scores = predict()
    cold = perf_counter()
    error = rmse(validation.ratings, scores)
    validated = perf_counter()
    validation_cpu = process_time() - start_cpu
    repeat = predict()
    finished = perf_counter()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.testing.assert_array_equal(scores, repeat)
    if not np.isfinite(error):
        raise ValueError("nonfinite validation error")

    if bayes:
        # Count parameter values, without materializing another copy of all retained draws.
        work = dict(
            samples=trial.retained,
            posterior_values=trial.retained * (1 + (train.n_users + train.n_items) * (1 + trial.rank)),
        )
    else:
        work = dict(epoch_s=model.epoch_durations_seconds, **history_visits(model, train))
    return dict(
        trial=asdict(trial),
        seed=seed,
        **split_identity(train, validation),
        prediction_hash=fingerprint(scores),
        validation_rmse=error,
        validation_mae=mae(validation.ratings, scores),
        setup_s=ready - start,
        training_s=fitted - ready,
        fit_s=fitted - start,
        fit_cpu_s=fit_cpu,
        cold_s=cold - fitted,
        through_validation_s=validated - start,
        through_validation_cpu_s=validation_cpu,
        warm_s=finished - validated,
        peak_rss_kib=peak,
        **work,
    )


def trajectory(train, valid, trial, seed):
    bayes = isinstance(trial, BayesianTrial)
    if bayes:
        import myfm  # noqa: F401  Exclude imports, as in the reference profiles.

    curve = []
    start_cpu = process_time()
    start = perf_counter()

    def elapsed():
        return dict(
            wall_s=perf_counter() - start,
            cpu_s=process_time() - start_cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )

    def record(step, error, **diagnostics):
        if not np.isfinite(error):
            raise ValueError("nonfinite validation error")
        curve.append(dict(step=step, rmse=error, **diagnostics, **elapsed()))

    if bayes:
        truth = valid.ratings

        def observe(step, draw, raw):
            scores = np.clip(raw, train.rating_min, train.rating_max)
            record(step, rmse(truth, scores), draw_mean=float(draw.mean()), draw_rmse=rmse(truth, draw))

        raw = posterior_mean(trial, train, valid, seed, observe=observe)
        prediction = np.clip(raw, train.rating_min, train.rating_max)
    else:
        model = trial.model(train, seed)
        setup = elapsed()

        def record_epoch(step, error):
            record(step, error, validation_cpu_s=model.validation_cpu_seconds)

        model.fit(train, validation=valid, on_validation=record_epoch)
        prediction = model.predict_dataset(valid)
    finished = elapsed()
    if not curve or rmse(valid.ratings, prediction) != curve[-1]["rmse"]:
        raise ValueError("final score does not reproduce the validation curve")
    work = {}
    if not bayes:
        work = dict(
            setup=setup,
            epoch_s=model.epoch_durations_seconds,
            assignment_hashes=[fingerprint(ids) for ids in (model.user_clusters, model.item_clusters)],
            **history_visits(model, train),
        )
    return dict(
        trial=asdict(trial),
        seed=seed,
        curve=curve,
        prediction_hash=fingerprint(prediction),
        **split_identity(train, valid),
        **finished,
        **work,
    )


def screening_trials(method):
    root = Path("configs/experiments")
    plan = json.loads((root / "scale-1m-screen.json").read_text())
    if method == "bayes":
        return [BayesianTrial()] + [BayesianTrial(**(plan["bayes_base"] | row)) for row in plan["bayes"]]
    control = Trial(**json.loads((root / "classic-confirmation.json").read_text())[method])
    changes = plan["sgd"] + (plan["cb"] if method == "cb" else [])
    return [control] + [replace(control, **(plan["sgd_base"] | row)) for row in changes]


def execution_context():
    """Bind the binary, pinned CPU and clean source tree before training."""
    cpus = os.sched_getaffinity(0)
    if len(cpus) != 1:
        raise ValueError("pin the reference process to one logical CPU")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("use a clean checkout for measurements")
    return dict(
        cpu=next(iter(cpus)),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        extension=fingerprint(np.fromfile(_native.__file__, dtype=np.uint8)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ml100k", "ml1m", "ml10m", "ml20m", "ml32m"])
    parser.add_argument("method", choices=["cb", "svd", "bayes"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--curve", action="store_true", help="time each validation checkpoint")
    mode.add_argument("--ablation", action="store_true", help="compare fixed CB cluster assignments")
    parser.add_argument("--seed", type=int, choices=[1, 3, 7], default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--overrides", type=json.loads, default={})
    selection.add_argument("--candidate", type=int, help="frozen zero-based 1M screening index")
    args = parser.parse_args()
    if args.ablation and args.method != "cb":
        parser.error("--ablation requires cb")
    if not isinstance(args.overrides, dict) or (
        not (args.curve or args.ablation) and (args.overrides or args.seed != 1)
    ):
        parser.error("seed changes and JSON profile overrides require --curve or --ablation")
    context = execution_context()
    profiles = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    if args.candidate is not None:
        candidates = screening_trials(args.method)
        if args.dataset != "ml1m" or args.seed != 1 or not args.curve or not 0 <= args.candidate < len(candidates):
            parser.error("--candidate requires ml1m, seed 1, --curve and a valid plan index")
        trial = candidates[args.candidate]
    elif args.method == "bayes":
        trial = BayesianTrial(**args.overrides)
    else:
        trial = Trial(**{**profiles[args.method], **args.overrides})
        if (trial.alpha == 0) != (args.method == "svd") or trial.epochs < 1:
            parser.error("inconsistent method, alpha or epoch count")
    split_seed = 1103 if args.dataset in ("ml100k", "ml1m") else 2909
    (manifest,) = Path("data/processed", args.dataset).glob("*_manifest.json")
    start = perf_counter()
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    loaded = perf_counter()
    if data.name != args.dataset:
        raise ValueError("dataset mismatch")
    split = random_split_with_train_coverage(data, seed=split_seed)
    partitioned = perf_counter()
    hashes = verify(data, split, split_seed, json.loads(REGISTRY.read_text()))
    verified = perf_counter()
    if args.ablation:
        from scripts.cluster_control import ablation

        result = ablation(split.train, split.validation, trial, args.seed)
        result.update(split_identity(split.train, split.validation))
    else:
        run = trajectory if args.curve else profile
        result = run(split.train, split.validation, trial, seed=args.seed)
    result.update(
        method=args.method,
        candidate=args.candidate,
        dataset=data.name,
        split_seed=split_seed,
        **context,
        myfm=version("myfm") if args.method == "bayes" else None,
        input_hashes=hashes,
        verify_s=verified - partitioned,
        load_s=loaded - start,
        split_s=partitioned - loaded,
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
