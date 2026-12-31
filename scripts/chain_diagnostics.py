"""Predictive diagnostics for independent, matched Gibbs chains."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from scripts.compare_curves import check_curve


def _moments(x):
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    if within <= 0:
        raise ValueError("constant split chains")
    pooled = (1 - 1 / n) * within + x.mean(axis=1).var(ddof=1)
    return within, pooled


def _ess(x):
    # Geyer's initial positive, monotone pairs. Give no bonus for anticorrelation.
    n = x.shape[1]
    within, pooled = _moments(x)
    centered = x - x.mean(axis=1, keepdims=True)
    freq = np.fft.rfft(centered, n=2 * n)
    cov = np.fft.irfft((abs(freq) ** 2).mean(axis=0), n=2 * n)[:n] / n
    rho = 1 - (within - cov) / pooled
    rho[0] = 1
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    positive = np.maximum(0, np.minimum.accumulate(pairs))
    return float(x.size / max(1, 2 * positive.sum() - 1))


def diagnostics(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or len(x) < 2 or x.shape[1] < 8 or x.shape[1] % 2 or not np.isfinite(x).all():
        raise ValueError("expected finite chains with equal even lengths of at least eight")
    halves = x.reshape(2 * len(x), -1)

    def normalize(arr):
        ranks = rankdata(arr).reshape(arr.shape)
        return ndtri((ranks - 3 / 8) / (arr.size + 1 / 4))

    def rhat(arr):
        within, pooled = _moments(arr)
        return float(np.sqrt(pooled / within))

    bulk = normalize(halves)
    folded = normalize(np.abs(halves - np.median(halves)))
    mean_ess = _ess(halves)
    return dict(
        rhat=max(rhat(bulk), rhat(folded)),
        bulk_ess=_ess(bulk),
        mean_ess=mean_ess,
        mcse=float(x.std(ddof=1) / np.sqrt(mean_ess)),
    )


def analyze(runs, prefixes):
    keys = ("dataset", "split_seed", "input_hashes", "train_hash", "validation_hash", "trial", "revision", "myfm")
    if len(runs) < 2 or len({r["seed"] for r in runs}) != len(runs):
        raise ValueError("need independent seeds")
    for run in runs:
        if run["method"] != "bayes" or any(run[key] != runs[0][key] for key in keys):
            raise ValueError("unmatched Gibbs chains")
        check_curve(run)
    if not prefixes or prefixes[0] < 8 or prefixes != sorted(set(prefixes)) or prefixes[-1] > len(runs[0]["curve"]):
        raise ValueError("invalid retained prefixes")

    def matrix(key):
        return np.array([[row[key] for row in r["curve"]] for r in runs])

    errors = matrix("rmse")
    results = []
    previous = None
    for k in prefixes:
        traces = {key: diagnostics(matrix(key)[:, :k]) for key in ("draw_mean", "draw_rmse")}
        scores = errors[:, k - 1]
        delta = (scores - previous).tolist() if previous is not None else None
        results.append(
            dict(
                retained=k,
                rmse=scores.tolist(),
                mean=float(scores.mean()),
                sd=float(scores.std(ddof=1)),
                paired_change=delta,
                **traces,
            )
        )
        previous = scores
    return dict(seeds=[r["seed"] for r in runs], trial=runs[0]["trial"], prefixes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chains", type=Path, nargs="+")
    parser.add_argument("--prefixes", type=int, nargs="+", default=[64, 128, 256])
    args = parser.parse_args()
    print(
        json.dumps(analyze([json.loads(p.read_text()) for p in args.chains], args.prefixes), allow_nan=False, indent=2)
    )
