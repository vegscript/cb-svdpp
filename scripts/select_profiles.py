"""Propose common replay profiles from ordered primary-split validation curves."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from scripts.classic_study import BayesianTrial, Trial
from scripts.compare_curves import MATCH, compare, finalist, replay_profile
from scripts.study_inputs import REGISTRY


def digest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def select(groups, registry):
    if not groups or not all(groups):
        raise ValueError("empty candidate list or group")
    groups = [sorted(group, key=lambda run: run["seed"]) for group in groups]
    runs = {i: group[0] for i, group in enumerate(groups)}
    base = runs[0]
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
            trial = replay_profile(runs[point["run"]], point["step"])
            deadlines[method][str(seconds)] = dict(
                profile=store(method, trial),
                candidate=point["run"],
                step=point["step"],
                wall_s=point["wall_s"],
                rmse=point["rmse"],
            )
    return dict(
        context={key: base[key] for key in MATCH},
        myfm="0.4.0",
        release_sha256=digest(release),
        curves_sha256=digest(groups),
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
    parser.add_argument("index", type=Path, help="ordered JSON list of groups of validation filenames")
    args = parser.parse_args()
    print(json.dumps(from_index(args.index), indent=2, allow_nan=False))
