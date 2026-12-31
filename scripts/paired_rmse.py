"""User-level bootstrap for paired rating predictions."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def rmse_contrasts(users, errors, *, draws=30000, seed=619):
    """All paired contrasts, with Bonferroni intervals for the complete family."""
    names = list(errors)
    if len(names) < 2 or draws < 1 or users.ndim != 1 or not users.size:
        raise ValueError("expected at least two models, positive draws and nonempty users")
    shape = errors[names[0]].shape
    if len(shape) != 2 or not shape[0] or shape[1:] != users.shape:
        raise ValueError("expected errors indexed by seed and rating")
    _, group, counts = np.unique(users, return_inverse=True, return_counts=True)
    sse = np.empty((len(names), shape[0], len(counts)))
    for index, name in enumerate(names):
        if errors[name].shape != shape:
            raise ValueError("unpaired observations")
        for row, residuals in zip(sse[index], errors[name], strict=True):
            row[:] = np.bincount(group, weights=np.square(residuals, dtype=np.float64))
            if not np.isfinite(row).all():
                raise ValueError("expected finite squared errors")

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
        scores[i : i + size] = rmse.reshape(size, len(names), shape[0]).mean(axis=2)

    point = np.sqrt(sse.sum(axis=2) / users.size)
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
    rows = []
    users = None
    context = None
    configs = {}
    for folder in (left, right):
        for seed in [11, 23, 37, 53, 71]:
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
                if users is None:
                    users = data["users"]
                np.testing.assert_array_equal(users, data["users"])
                errors = data["errors"]
                np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), run["rmse"], rtol=1e-12)
                rows.append(errors)
    return paired_rmse(users, *np.vsplit(np.stack(rows), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate, args.baseline), indent=2))
