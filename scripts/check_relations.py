"""Compare complete Gibbs trajectories for CSR and two identity relations."""

import argparse
import json
import os
import resource
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab.metrics import rmse
from scripts.benchmark_blocks import fit_encoding, identity_relations, training_split
from scripts.classic_study import BayesianTrial, design, fingerprint
from scripts.stream_bayes import score_draw


def check(train, valid, trial):
    from scipy.sparse import hstack

    csr, target = design(train), design(valid)
    blocks = identity_relations(train)
    expanded = hstack([b.data[b.original_to_block] for b in blocks], format="csr")
    if expanded.shape != csr.shape or any(
        not np.array_equal(getattr(expanded, key), getattr(csr, key)) for key in ("indptr", "indices", "data")
    ):
        raise ValueError("different training designs")
    del expanded
    steps, burn = trial.iterations, trial.iterations - trial.retained
    shapes = dict(intercept=(), biases=(csr.shape[1],), factors=(csr.shape[1], trial.rank), raw=(len(valid),))
    trace = {key: np.empty((steps, *shape)) for key, shape in shapes.items()}
    maxima, errors = {}, {}
    intervals = {"csr": [], "blocks": []}
    total = np.zeros((2, len(valid)))

    def compare(key, x, y, limit=1e-10):
        delta = float(np.max(np.abs(x - y)))
        if not np.isfinite(delta) or delta > limit:
            raise ValueError(f"{key} discrepancy {delta} at step {seen}")
        if key not in maxima or delta > maxima[key]["error"]:
            maxima[key] = dict(error=delta, step=seen)

    def observe(index, draw, hyper, history):
        nonlocal seen, raw, start
        intervals[name].append(process_time_ns() - start)
        if index != seen:
            raise ValueError("unexpected draw order")
        seen += 1
        raw = draw.predict_score(target, [])
        compare(name, raw, score_draw(draw, valid.user_ids, valid.item_ids, train.n_users), 1e-12)
        for key, value in zip(trace, (draw.w0, draw.w, draw.V, raw), strict=True):
            if arm == 0:
                trace[key][index] = value
            else:
                compare(key, trace[key][index], value)
        if arm and seen > burn:
            total[0] += trace["raw"][index]
            total[1] += raw
            means = total / (seen - burn)
            compare("mean", *means)
            errors.update(
                {
                    k: rmse(valid.ratings, v.clip(train.rating_min, train.rating_max))
                    for k, v in zip(("csr", "blocks"), means, strict=True)
                }
            )
            compare("rmse", errors["csr"], errors["blocks"])
        if seen % 16 == 0:
            print(name, seen, file=sys.stderr, flush=True)
        start = process_time_ns()
        return False, None

    for arm, name in enumerate(("csr", "blocks")):
        seen, raw = 0, None
        model = trial.model(1)
        start = process_time_ns()
        model.fit(
            None if arm else csr,
            train.ratings,
            X_rel=blocks if arm else [],
            n_iter=steps,
            n_kept_samples=1,
            grouping=[0] * train.n_users + [1] * train.n_items,
            callback=observe,
        )
        if seen != steps:
            raise ValueError("incomplete chain")
        compare(name + "_last", model.predict(target), raw, 1e-12)
    result = dict(rank=trial.rank, maxima=maxima, final_rmse=errors, fit_intervals_ns=intervals)
    if steps >= 8:
        result["csr_5_to_8"] = fingerprint(trace["raw"][4:8])
    return result


def single_sweep(dataset, blocks):
    """Measure peak RSS before copying the retained draw for comparison."""
    with threadpool_limits(limits=1):
        split, seed = training_split(dataset)
        train, valid = split.train, split.validation
        trial = BayesianTrial(iterations=1, retained=1)
        model = fit_encoding(train, trial, blocks)
        fit_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        raw = model.predict(design(valid))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (draw,) = model.predictor_.samples
        native = score_draw(draw, valid.user_ids, valid.item_ids, train.n_users)
        if raw.shape != native.shape or raw.shape != (len(valid),):
            raise ValueError("one-sweep scorer shape mismatch")
        scorer_error = float(np.max(np.abs(raw - native)))
        if not scorer_error <= 1e-12:
            raise ValueError("one-sweep scorer mismatch")
        clipped = raw.clip(train.rating_min, train.rating_max)
        report = dict(
            split=seed,
            fit_peak_kib=fit_peak,
            validation_peak_kib=peak,
            scorer_error=scorer_error,
            prediction_hash=fingerprint(clipped),
            rmse=rmse(valid.ratings, clipped),
        )
        return report, dict(intercept=draw.w0, biases=draw.w, factors=draw.V, raw=raw)


def capacity(dataset):
    """Separate process high-water marks, with only one sampler resident at a time."""
    reports = {}
    for name in ("csr", "blocks"):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
            reports[name], values = worker.submit(single_sweep, dataset, name == "blocks").result()
        print(name, reports[name], file=sys.stderr, flush=True)
        if name == "csr":
            reference = values
    maxima = {}
    for key, x in reference.items():
        y = values[key]
        if np.shape(x) != np.shape(y):
            raise ValueError(f"one-sweep {key} shape mismatch")
        maxima[key] = float(np.max(np.abs(x - y)))
        if not maxima[key] <= 1e-10:
            raise ValueError(f"one-sweep {key} mismatch")
    a, b = reports.values()
    if a["split"] != b["split"] or not abs(a["rmse"] - b["rmse"]) <= 1e-10:
        raise ValueError("one-sweep validation mismatch")
    return dict(dataset=dataset, reports=reports, maxima=maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capacity", choices=["ml1m", "ml20m", "ml32m"], help="compare isolated one-sweep peaks")
    mode.add_argument("--screen-ranks", action="store_true", help="check three sweeps at each screening rank")
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or subprocess.check_output(["git", "status", "--porcelain"]):
        raise SystemExit("use one pinned CPU and a clean checkout")
    with threadpool_limits(limits=1):
        if args.capacity:
            print(json.dumps(capacity(args.capacity), allow_nan=False))
            sys.exit(0)
        split, _ = training_split("ml1m")
        trials = [BayesianTrial()]
        if args.screen_ranks:
            from scripts.profile_models import screening_trials

            ranks = sorted({t.rank for t in screening_trials("bayes")})
            trials = [BayesianTrial(rank=r, iterations=3, retained=2) for r in ranks]
        for trial in trials:
            print(json.dumps(check(split.train, split.validation, trial), allow_nan=False), flush=True)
