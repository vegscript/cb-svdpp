"""Compare complete Gibbs trajectories for CSR and two identity relations."""

import json
import os
import subprocess
import sys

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
    total = np.zeros((2, len(valid)))

    def compare(key, x, y, limit=1e-10):
        delta = float(np.max(np.abs(x - y)))
        if not np.isfinite(delta) or delta > limit:
            raise ValueError(f"{key} discrepancy {delta} at step {seen}")
        if key not in maxima or delta > maxima[key]["error"]:
            maxima[key] = dict(error=delta, step=seen)

    def observe(index, draw, hyper, history):
        nonlocal seen, raw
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
        return False, None

    for arm, name in enumerate(("csr", "blocks")):
        seen, raw = 0, None
        model = trial.model(1)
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
    return dict(maxima=maxima, final_rmse=errors, csr_5_to_8=fingerprint(trace["raw"][4:8]))


if __name__ == "__main__":
    if len(os.sched_getaffinity(0)) != 1 or subprocess.check_output(["git", "status", "--porcelain"]):
        raise SystemExit("use one pinned CPU and a clean checkout")
    with threadpool_limits(limits=1):
        split, _ = training_split("ml1m")
        print(json.dumps(check(split.train, split.validation, BayesianTrial()), allow_nan=False, indent=2))
