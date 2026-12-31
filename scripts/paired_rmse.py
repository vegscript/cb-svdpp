"""User-cluster bootstrap for two sets of paired, frozen predictions."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired_rmse(users, candidate, baseline, *, draws=10000, seed=619):
    """Errors are [model seed, rating]. Each bootstrap draw preserves all pairs."""
    if candidate.shape != baseline.shape or candidate.ndim != 2 or candidate.shape[1:] != users.shape:
        raise ValueError("unpaired observations")
    if not users.size or not np.isfinite(candidate).all() or not np.isfinite(baseline).all():
        raise ValueError("expected finite errors on a nonempty sample")
    _, group, counts = np.unique(users, return_inverse=True, return_counts=True)
    sse = np.array([np.bincount(group, e**2) for e in np.vstack((candidate, baseline))])
    rng = np.random.default_rng(seed)
    delta = np.empty(draws)
    for i in range(0, draws, 64):
        size = min(64, draws - i)
        ids = rng.integers(len(counts), size=(size, len(counts)))
        weights = np.array([np.bincount(row, minlength=len(counts)) for row in ids], dtype=float)
        rmse = np.sqrt((weights @ sse.T) / (weights @ counts)[:, None])
        left, right = np.hsplit(rmse, 2)
        delta[i : i + size] = (left - right).mean(axis=1)
    per_seed = np.sqrt((candidate**2).mean(axis=1)) - np.sqrt((baseline**2).mean(axis=1))
    return dict(
        per_seed=per_seed.tolist(), mean=float(per_seed.mean()), interval=np.quantile(delta, [0.025, 0.975]).tolist()
    )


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
