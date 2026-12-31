"""Compare complete validation trajectories at fixed deadlines, including missed targets."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from scripts.classic_study import Trial

MATCH = ("dataset", "split_seed", "train_hash", "validation_hash", "input_hashes", "revision", "extension", "cpu")
BUDGETS = (60, 600, 3600, 21600, 86400)


def frontier(points):
    """Minimize time, peak RSS and error. Preserve ties between identical triples."""
    result = []
    for point in sorted(points, key=lambda p: (p["wall_s"], p["peak_rss_kib"], p["rmse"])):
        # Later points cannot dominate earlier ones under this lexicographic order.
        if not any(
            old["peak_rss_kib"] <= point["peak_rss_kib"]
            and old["rmse"] <= point["rmse"]
            and (
                old["wall_s"] < point["wall_s"]
                or old["peak_rss_kib"] < point["peak_rss_kib"]
                or old["rmse"] < point["rmse"]
            )
            for old in result
        ):
            result.append(point)
    return result


def check_curve(run):
    trial, rows = run["trial"], run["curve"]
    if run["method"] == "bayes":
        last = trial["iterations"]
        first = last - trial["retained"] + 1
    elif run["method"] in ("cb", "svd") and (trial["alpha"] == 0) == (run["method"] == "svd"):
        first, last = 1, trial["epochs"]
    else:
        raise ValueError("invalid method or alpha")
    if first < 1 or not rows or [p["step"] for p in rows] != list(range(first, last + 1)):
        raise ValueError("incomplete validation trajectory")
    for field in ("wall_s", "cpu_s", "peak_rss_kib"):
        values = [p[field] for p in rows] + [run[field]]
        if not all(isfinite(x) and x >= 0 for x in values) or values != sorted(values):
            raise ValueError(f"invalid cumulative {field}")
    if not all(isfinite(p["rmse"]) and p["rmse"] >= 0 for p in rows):
        raise ValueError("invalid validation RMSE")


def best_checkpoint(run):
    """Minimum validation error, breaking ties by CPU time then step."""
    return min(run["curve"], key=lambda p: (p["rmse"], p["cpu_s"], p["step"]))


def replay_profile(run, step):
    """Truncate a fit without shifting the first retained Gibbs draw."""
    replay = run["trial"].copy()
    if run["method"] == "bayes":
        burn = replay["iterations"] - replay["retained"]
        replay.update(iterations=step, retained=step - burn)
    else:
        replay.update(epochs=step)
    return replay


def finalist(runs):
    """Select on seed 1 alone and read the same step from both other curves."""
    if sorted(run["seed"] for run in runs) != [1, 3, 7]:
        raise ValueError("expected exactly one run each for seeds 1, 3 and 7")
    first, *others = sorted(runs, key=lambda run: run["seed"])
    for run in runs:
        if any(run[key] != first[key] for key in MATCH + ("method", "trial", "myfm")):
            raise ValueError("unmatched finalist profiles")
        check_curve(run)
    rows = first["curve"]
    best = best_checkpoint(first)
    t = best["step"]
    fixed = [run["curve"][t - rows[0]["step"]] for run in others]
    errors = [p["rmse"] for p in fixed]
    return dict(
        method=first["method"],
        step=t,
        boundary=t in (rows[0]["step"], rows[-1]["step"]),
        replay=replay_profile(first, t),
        selection_rmse=best["rmse"],
        validation_seeds=[3, 7],
        validation_rmse=errors,
        mean_rmse=mean(errors),
        seed_sd=stdev(errors),
        cpu_s=sum(p["cpu_s"] for p in fixed),
    )


def compare(runs, control):
    base = runs[control]
    profiles = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    if base["method"] != "svd" or base["seed"] != 1 or Trial(**base["trial"]) != Trial(**profiles["svd"]):
        raise ValueError("expected the frozen seed-1 SVD++ control")
    for run in runs.values():
        if any(run[key] != base[key] for key in MATCH) or run["seed"] != 1:
            raise ValueError("unmatched validation runs")
        check_curve(run)
    target = base["curve"][-1]["rmse"]
    times, points = {}, []
    for name, run in runs.items():
        hit = next((p for p in run["curve"] if p["rmse"] <= target), None)
        times[name] = dict(reached=hit is not None, seconds=hit["wall_s"] if hit else run["wall_s"])
        points.extend(dict(run=name, method=run["method"], **p) for p in run["curve"])
    budgets = {}
    for method in ("svd", "cb", "bayes"):
        candidates = [p for p in points if p["method"] == method]
        budgets[method] = {
            limit: min(
                (p for p in candidates if p["wall_s"] <= limit), key=lambda p: (p["rmse"], p["cpu_s"]), default=None
            )
            for limit in BUDGETS
        }
    return dict(target=target, times=times, budgets=budgets, frontier=frontier(points))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalist", action="store_true", help="evaluate matching curves for seeds 1, 3 and 7")
    parser.add_argument("control", type=Path)
    parser.add_argument("others", nargs="+", type=Path)
    args = parser.parse_args()
    files = [args.control, *args.others]
    if not args.finalist and len({file.stem for file in files}) != len(files):
        parser.error("use distinct filenames for each trajectory")
    reports = [json.loads(file.read_text()) for file in files]
    if args.finalist:
        result = finalist(reports)
    else:
        result = compare({p.stem: r for p, r in zip(files, reports, strict=True)}, args.control.stem)
    print(json.dumps(result, allow_nan=False, indent=2))
