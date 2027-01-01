"""Summarize paired, locked predictions separately for each study split."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.classic_study import fingerprint
from scripts.compare_curves import BUDGETS, frontier
from scripts.confirm import SEEDS, SPLITS, committed_selection, error_metrics, load_split
from scripts.paired_rmse import bootstrap_scores, contrasts
from scripts.select_profiles import digest


def winner(pairs):
    """For a reversed contrast the upper bound is the negative lower bound."""
    wins = dict.fromkeys(("svd", "cb", "bayes"), 0)
    for (a, b), row in pairs.items():
        low, high = row["interval"]
        wins[a] += int(high < -0.001)
        wins[b] += int(low > 0.001)
    return next((name for name, count in wins.items() if count == 2), None)


def validation_search(frozen):
    """Keep per-fit elapsed times distinct from the total CPU charge for finding the fits."""
    selection = frozen["selection"]
    target = selection["time_to_target"]
    methods = {}
    for method, charge in frozen["charged_us"].items():
        rows = [r for r in target["candidates"] if r["method"] == method]
        methods[method] = dict(
            fastest_hit_s=min((r["seconds"] for r in rows if r["reached"]), default=None),
            candidates=rows,
            completed_fits=frozen["completed"][method],
            charged_cpu_us=charge,
        )
    return dict(
        dataset=selection["context"]["dataset"],
        split=selection["context"]["split_seed"],
        target_rmse=target["rmse"],
        per_family_cpu_s=frozen["allowance"]["per_family_cpu_s"],
        methods=methods,
    )


def summarize(root, frozen, split_seed, test, *, draws=30000):
    selection = frozen["selection"]
    profiles = selection["profiles"]
    expected = [len(test), fingerprint(test.row_indices)]
    freeze = digest(frozen)
    records = [[] for _ in profiles]

    def load(index, seed):
        path = root / "confirmation" / str(split_seed) / str(index) / str(seed)
        run = json.loads((path / "result.json").read_text())
        errors = np.load(path / "errors.npy", mmap_mode="r", allow_pickle=False)
        if (
            run["freeze_sha256"] != freeze
            or (run["profile"], run["split"], run["seed"]) != (index, split_seed, seed)
            or run["test"] != expected
            or not all(isfinite(run[k]) and run[k] > 0 for k in ("wall_s", "cpu_s"))
            or not 0 < run["peak_rss_kib"] * 1024 <= 20_000_000_000
            or errors.shape != (len(test),)
            or errors.dtype != np.float64
            or fingerprint(errors) != run["errors_sha256"]
            or error_metrics(errors) != run["metrics"]
        ):
            raise ValueError(f"inconsistent replay at {path}")
        records[index].append(run)
        return errors

    point, scores = bootstrap_scores(test.user_ids, range(len(profiles)), SEEDS, load, draws=draws)
    results = []
    for index, group in enumerate(records):
        values = {k: [r["metrics"][k] for r in group] for k in group[0]["metrics"]}
        means = {k: mean(v) for k, v in values.items()}
        cost = dict(
            profile=index,
            method=profiles[index]["method"],
            rmse=means["rmse"],
            wall_s=median(r["wall_s"] for r in group),
            cpu_s=median(r["cpu_s"] for r in group),
            peak_rss_kib=max(r["peak_rss_kib"] for r in group),
        )
        results.append(dict(means=means, seed_sd=stdev(values["rmse"]), cost=cost, runs=group))

    def compare(choices, primary=False):
        selected = {name: row["profile"] if row is not None else None for name, row in choices.items()}
        names = [name for name, index in selected.items() if index is not None]
        indices = [selected[name] for name in names]
        pairs = contrasts(names, point[indices], scores[:, indices]) if len(names) >= 2 else {}
        report = dict(profiles=selected, contrasts=[dict(first=a, second=b, **row) for (a, b), row in pairs.items()])
        if primary:
            report["winner"] = winner(pairs)
        return report

    primary = selection["context"]["dataset"] == "ml32m" and split_seed == SPLITS[0]
    deadlines = {}
    for limit in map(str, BUDGETS):
        choices = {m: rows[limit] for m, rows in selection["deadlines"].items()}
        deadlines[limit] = dict(validation=choices, **compare(choices))
    return dict(
        split=split_seed,
        freeze_sha256=freeze,
        draws=draws,
        profiles=results,
        frontier=frontier([result["cost"] for result in results]),
        quality=dict(validation=selection["quality"], **compare(selection["quality"], primary)),
        validation_search=validation_search(frozen),
        validation_gibbs_checks=selection["gibbs_checks"],
        deadlines=deadlines,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ml20m", "ml32m"])
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=int, choices=SPLITS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        frozen = committed_selection(args.dataset, args.root)
        test = load_split(args.dataset, args.split, frozen).test
        print(json.dumps(summarize(args.root, frozen, args.split, test), indent=2, allow_nan=False))
