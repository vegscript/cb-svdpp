"""User-level bootstrap for paired rating predictions."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def rmse_contrasts(users, errors, *, draws=30000, seed=619):
    """All paired contrasts, with Bonferroni intervals for the complete family."""
    if len(errors) < 2:
        raise ValueError("expected at least two models")
    shape = next(iter(errors.values())).shape
    if len(shape) != 2 or not shape[0] or shape[1:] != users.shape:
        raise ValueError("expected errors indexed by seed and rating")
    if any(array.shape != shape for array in errors.values()):
        raise ValueError("unpaired observations")
    return streamed_contrasts(
        users, list(errors), range(shape[0]), lambda name, i: errors[name][i], draws=draws, seed=seed
    )


def streamed_contrasts(users, names, seeds, load_errors, *, draws=30000, seed=619):
    """Load one aligned residual vector per (model, training seed) in fixed row order."""
    point, scores = bootstrap_scores(users, names, seeds, load_errors, draws=draws, seed=seed)
    return contrasts(names, point, scores)


def bootstrap_scores(users, names, seeds, load_errors, *, draws=30000, seed=619):
    """Reuse the same user multiplicities across all selected profiles."""
    if len(names) < 2 or draws < 1 or users.ndim != 1 or not users.size:
        raise ValueError("expected at least two models, positive draws and nonempty users")
    if len(seeds) == 0 or len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct model names and distinct training seeds")
    _, group, counts = np.unique(users, return_inverse=True, return_counts=True)
    sse = np.empty((len(names), len(seeds), len(counts)))
    for index, name in enumerate(names):
        for row, training_seed in zip(sse[index], seeds, strict=True):
            residuals = load_errors(name, training_seed)
            if residuals.shape != users.shape:
                raise ValueError("unpaired observations")
            row[:] = np.bincount(group, weights=np.square(residuals, dtype=np.float64))
            del residuals
            if not np.isfinite(row).all():
                raise ValueError("expected finite squared errors")
    del group

    rng = np.random.default_rng(seed)
    scores = np.empty((draws, len(names)))
    # Bound draw indices and weights even when the user population grows.
    block = min(64, max(1, (1 << 20) // len(counts)))
    for i in range(0, draws, block):
        size = min(block, draws - i)
        weights = np.empty((size, len(counts)))
        for row in weights:
            ids = rng.integers(len(counts), size=len(counts))
            row[:] = np.bincount(ids, minlength=len(counts))
        squared = weights @ sse.reshape(-1, len(counts)).T
        rmse = np.sqrt(squared / (weights @ counts)[:, None])
        scores[i : i + size] = rmse.reshape(size, len(names), len(seeds)).mean(axis=2)

    point = np.sqrt(sse.sum(axis=2) / users.size)
    return point, scores


def contrasts(names, point, scores):
    """Adjust for the pairs within one prespecified comparison family."""
    tail = 0.05 / (len(names) * (len(names) - 1))
    results = {}
    for a, b in combinations(range(len(names)), 2):
        per_seed = point[a] - point[b]
        interval = np.quantile(scores[:, a] - scores[:, b], [tail, 1 - tail])
        results[names[a], names[b]] = dict(
            per_seed=per_seed.tolist(), mean=float(per_seed.mean()), interval=interval.tolist()
        )
    return results


def paired_rmse(users, candidate, baseline, *, draws=10000, seed=619):
    """Original two-model analysis. Each bootstrap draw preserves all pairs."""
    return rmse_contrasts(users, {0: candidate, 1: baseline}, draws=draws, seed=seed)[0, 1]


def compare(left, right):
    seeds = [11, 23, 37, 53, 71]
    with np.load(left / str(seeds[0]) / "errors.npz", allow_pickle=False) as data:
        users = data["users"]
    context = None
    configs = {}

    def load(folder, seed):
        nonlocal context
        root = folder / str(seed)
        run = json.loads((root / "result.json").read_text())
        cohort = [run[key] for key in ("dataset", "split_seed", "rows", "data_hashes", "revision")]
        if context is None:
            context = cohort
        if (
            not run["confirm"]
            or run["model_seed"] != seed
            or cohort != context
            or configs.setdefault(folder, run["trial"]) != run["trial"]
        ):
            raise ValueError(f"inconsistent protocol at {root}")
        with np.load(root / "errors.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(users, data["users"])
            errors = data["errors"]
            np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), run["rmse"], rtol=1e-12)
            return errors

    return streamed_contrasts(users, [left, right], seeds, load, draws=10000)[left, right]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate, args.baseline), indent=2))
