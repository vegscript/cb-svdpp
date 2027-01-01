"""Compare complete Gibbs trajectories for CSR and two identity relations."""

import argparse
import json
import os
import subprocess
import sys
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab.metrics import rmse
from scripts.benchmark_blocks import training_split
from scripts.classic_study import BayesianTrial, design, fingerprint
from scripts.stream_bayes import score_draw


def check(train, valid, trial):
    from myfm import RelationBlock
    from scipy.sparse import eye, hstack

    csr, target = design(train), design(valid)
    blocks = [
        RelationBlock(train.user_ids, eye(train.n_users, format="csr")),
        RelationBlock(train.item_ids, eye(train.n_items, format="csr")),
    ]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-ranks", action="store_true", help="check three sweeps at each screening rank")
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or subprocess.check_output(["git", "status", "--porcelain"]):
        raise SystemExit("use one pinned CPU and a clean checkout")
    with threadpool_limits(limits=1):
        split, _ = training_split("ml1m")
        trials = [BayesianTrial()]
        if args.screen_ranks:
            from scripts.profile_models import screening_trials

            ranks = sorted({t.rank for t in screening_trials("bayes")})
            trials = [BayesianTrial(rank=r, iterations=3, retained=2) for r in ranks]
        for trial in trials:
            print(json.dumps(check(split.train, split.validation, trial), allow_nan=False), flush=True)
