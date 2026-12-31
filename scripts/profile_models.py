"""One fresh-process, validation-only reference fit for the scaling study."""

import argparse
import json
import os
import resource
import subprocess
from dataclasses import asdict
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
        # Repeated ratings trigger separate steps but histories hold distinct items.
        ratings = np.bincount(train.user_ids, minlength=train.n_users)
        work = dict(
            epoch_s=model.epoch_durations_seconds,
            item_visits_per_pass=int(ratings @ np.diff(model.user_histories.indptr)),
            group_visits_per_pass=int(ratings @ np.diff(model.user_cluster_histories.indptr)),
        )
    return dict(
        trial=asdict(trial),
        seed=seed,
        train_rows=len(train),
        validation_rows=len(validation),
        train_hash=fingerprint(train.row_indices),
        validation_hash=fingerprint(validation.row_indices),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ml100k", "ml1m", "ml10m", "ml20m", "ml32m"])
    parser.add_argument("method", choices=["cb", "svd", "bayes"])
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin the reference process to one logical CPU")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error("use a clean checkout for measurements")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    profiles = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    trial = BayesianTrial() if args.method == "bayes" else Trial(**profiles[args.method])
    split_seed = 1103 if args.dataset in ("ml100k", "ml1m") else 2909
    (manifest,) = Path("data/processed", args.dataset).glob("*_manifest.json")
    start = perf_counter()
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    loaded = perf_counter()
    if data.name != args.dataset:
        raise ValueError("dataset mismatch")
    split = random_split_with_train_coverage(data, seed=split_seed)
    partitioned = perf_counter()
    result = profile(split.train, split.validation, trial, seed=1)
    result.update(
        method=args.method,
        dataset=data.name,
        split_seed=split_seed,
        cpu=next(iter(os.sched_getaffinity(0))),
        revision=revision,
        extension=fingerprint(np.fromfile(_native.__file__, dtype=np.uint8)),
        myfm=version("myfm") if args.method == "bayes" else None,
        input_hashes=[fingerprint(a) for a in (data.user_ids, data.item_ids, data.ratings)],
        load_s=loaded - start,
        split_s=partitioned - loaded,
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
