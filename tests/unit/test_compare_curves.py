import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from scripts.classic_study import Trial
from scripts.compare_curves import compare, frontier


def test_frontier_matches_exhaustive_dominance_with_ties():
    costs = np.random.default_rng(42).integers(1, 8, size=(100, 3))
    costs[0] = costs[1] = (1, 1, 2)
    costs[costs[:, 2] == 1, 0] += 1
    points = [dict(index=i, wall_s=t, peak_rss_kib=m, rmse=e) for i, (t, m, e) in enumerate(costs)]
    expected = {i for i, p in enumerate(costs) if not np.any(np.all(costs <= p, axis=1) & np.any(costs < p, axis=1))}
    assert {p["index"] for p in frontier(points)} == expected
    assert {0, 1} <= expected


def fixture():
    trial = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())["svd"]
    context = dict(
        dataset="fixture",
        seed=1,
        split_seed=1103,
        train_hash="a",
        validation_hash="b",
        input_hashes=["x", "y", "z"],
        revision="rev",
        extension="bin",
        cpu=1,
    )

    def run(method, spec, first, errors):
        curve = [
            dict(step=i + first, wall_s=(i + 1) * 30, cpu_s=(i + 1) * 20, peak_rss_kib=100, rmse=e)
            for i, e in enumerate(errors)
        ]
        return dict(
            **context,
            method=method,
            trial=spec,
            curve=curve,
            wall_s=curve[-1]["wall_s"] + 1,
            cpu_s=curve[-1]["cpu_s"] + 1,
            peak_rss_kib=100,
        )

    return dict(
        control=run("svd", asdict(Trial(**trial)), 1, [1.1, 1.0, 0.85] + [0.9] * 11),
        sampler=run("bayes", dict(iterations=12, retained=3), 10, [1.2, 1.3, 0.95]),
    )


def test_deadlines_include_exact_boundary_and_keep_the_best_prefix():
    result = compare(fixture(), "control")
    assert result["target"] == 0.9
    assert result["times"]["control"] == dict(reached=True, seconds=90)
    assert result["times"]["sampler"] == dict(reached=False, seconds=91)
    assert result["budgets"]["svd"][60]["step"] == 2
    assert result["budgets"]["bayes"][60]["step"] == 10
    assert result["budgets"]["cb"][60] is None
    assert result["budgets"]["svd"][600]["step"] == 3


@pytest.mark.parametrize("change", ["hash", "step", "clock", "score", "control"])
def test_mismatched_trials_are_rejected(change):
    runs = fixture()
    run = runs["sampler"]
    if change == "hash":
        run["validation_hash"] = "other"
    elif change == "step":
        run["curve"].pop(0)
    elif change == "clock":
        run["curve"][1]["wall_s"] = 1
    elif change == "score":
        run["curve"][1]["rmse"] = float("nan")
    else:
        runs["control"]["trial"]["sgd_order"] = "user"
    with pytest.raises(ValueError):
        compare(runs, "control")
