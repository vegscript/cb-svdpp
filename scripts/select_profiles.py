"""Propose common replay profiles from ordered primary-split validation curves."""

import argparse
import hashlib
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from scripts.classic_study import BayesianTrial, Trial
from scripts.compare_curves import MATCH, compare, finalist, replay_profile
from scripts.study_inputs import REGISTRY


def digest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def primary_release(base, registry):
    dataset = base["dataset"]
    release = registry[dataset]
    primary = 1103 if dataset in ("ml100k", "ml1m") else 2909
    rows = release["splits"][str(primary)]
    if (
        base["split_seed"] != primary
        or base["input_hashes"] != release["arrays"]["input_hashes"]
        or any([base[k + "_rows"], base[k + "_hash"]] != rows[k] for k in ("train", "validation"))
    ):
        raise ValueError("expected the registered primary split")
    return release


def search_allowance(reports, registry):
    """Charge through the first validation score of each full reference fit."""
    controls = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    expected = {key: Trial(**controls[key]) for key in ("svd", "cb")}
    expected["bayes"] = BayesianTrial()
    runs = {run["method"]: run for run in reports}
    if len(reports) != 3 or runs.keys() != expected.keys():
        raise ValueError("expected one reference per method")
    base = runs["svd"]
    if base["dataset"] not in ("ml10m", "ml20m", "ml32m"):
        raise ValueError("expected a registered large release")
    release = primary_release(base, registry)
    times = {}
    for method, trial in expected.items():
        run = runs[method]
        if (
            any(run[k] != base[k] for k in MATCH + ("train_rows", "validation_rows"))
            or run["seed"] != 1
            or run["trial"] != asdict(trial)
            or run["myfm"] != ("0.4.0" if method == "bayes" else None)
            or run.get("candidate") is not None
            or "curve" in run
        ):
            raise ValueError(f"unmatched reference for {method}")
        if method == "bayes":
            if run["samples"] != trial.retained:
                raise ValueError("incomplete posterior")
        elif len(run["epoch_s"]) != trial.epochs or not all(isfinite(t) and t > 0 for t in run["epoch_s"]):
            raise ValueError("incomplete reference epochs")
        cpu = run["through_validation_cpu_s"]
        if not (
            isfinite(cpu)
            and 0 < run["fit_cpu_s"] <= cpu
            and isfinite(run["validation_rmse"])
            and run["validation_rmse"] >= 0
            and 0 < run["peak_rss_kib"] * 1024 <= 20_000_000_000
        ):
            raise ValueError(f"invalid reference measurement for {method}")
        times[method] = cpu
    return dict(
        context={key: base[key] for key in MATCH},
        release_sha256=digest(release),
        references_sha256=digest(runs),
        reference_cpu_s=times,
        per_family_cpu_s=min(96 * 3600, 8 * max(times.values())),
    )


def select(groups, registry):
    if not groups or not all(groups):
        raise ValueError("empty candidate list or group")
    groups = [sorted(group, key=lambda run: run["seed"]) for group in groups]
    runs = {i: group[0] for i, group in enumerate(groups)}
    base = runs[0]
    release = primary_release(base, registry)
    summary = compare(runs, 0)
    candidates = {method: [] for method in summary["budgets"]}
    seen = set()
    for i, group in enumerate(groups):
        run = runs[i]
        method = run["method"]
        bayes = method == "bayes"
        trial = (BayesianTrial if bayes else Trial)(**run["trial"])
        if asdict(trial) != run["trial"] or run["myfm"] != ("0.4.0" if bayes else None):
            raise ValueError("incomplete trial or mismatched sampler")
        if trial in seen:
            raise ValueError("duplicate candidate")
        seen.add(trial)
        if len(group) > 1:
            candidates[method].append(dict(candidate=i, **finalist(group)))

    profiles = []

    def store(method, trial):
        entry = dict(method=method, trial=trial)
        if entry not in profiles:
            profiles.append(entry)
        return profiles.index(entry)

    quality, deadlines = {}, {}
    for method, choices in candidates.items():
        if not choices:
            raise ValueError(f"no complete finalist for {method}")
        winner = min(choices, key=lambda c: (c["mean_rmse"], c["cpu_s"], c["candidate"]))
        winner["profile"] = store(method, winner.pop("replay"))
        quality[method] = winner
        deadlines[method] = {}
        for seconds, point in summary["budgets"][method].items():
            if point is None:
                deadlines[method][str(seconds)] = None
                continue
            group = groups[point["run"]]
            trial = replay_profile(group[0], point["step"])
            # check_curve and finalist verified a contiguous, common step grid.
            offset = point["step"] - group[0]["curve"][0]["step"]
            repeats = []
            for run in group[1:]:
                wall = run["curve"][offset]["wall_s"]
                repeats.append(dict(seed=run["seed"], wall_s=wall, on_time=wall <= seconds))
            deadlines[method][str(seconds)] = dict(
                profile=store(method, trial),
                candidate=point["run"],
                step=point["step"],
                wall_s=point["wall_s"],
                rmse=point["rmse"],
                repeats=repeats or None,
            )
    from scripts.chain_diagnostics import stability

    checks = set()
    for choice in candidates["bayes"]:
        i = choice["candidate"]
        checks.add((i, choice["step"]))
        checks.add((i, runs[i]["trial"]["iterations"]))
    checks.update((row["candidate"], row["step"]) for row in deadlines["bayes"].values() if row is not None)
    return dict(
        gibbs_checks=[dict(candidate=i, step=t, **stability(groups[i], t)) for i, t in sorted(checks)],
        context={key: base[key] for key in MATCH},
        myfm="0.4.0",
        release_sha256=digest(release),
        curves_sha256=digest(groups),
        time_to_target=dict(
            rmse=summary["target"],
            candidates=[dict(candidate=i, method=run["method"], **summary["times"][i]) for i, run in runs.items()],
        ),
        profiles=profiles,
        quality=quality,
        deadlines=deadlines,
    )


def from_index(index):
    groups = [
        [json.loads((index.parent / file).read_text()) for file in group] for group in json.loads(index.read_text())
    ]
    return select(groups, json.loads(REGISTRY.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--allowance", type=Path, nargs=3, help="three full reference profiles")
    mode.add_argument("index", type=Path, nargs="?", help="ordered JSON list of groups of validation filenames")
    args = parser.parse_args()
    if args.allowance:
        result = search_allowance([json.loads(p.read_text()) for p in args.allowance], json.loads(REGISTRY.read_text()))
    else:
        result = from_index(args.index)
    print(json.dumps(result, indent=2, allow_nan=False))
