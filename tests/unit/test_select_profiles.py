from copy import deepcopy
from dataclasses import asdict

import pytest

from scripts.classic_study import BayesianTrial
from scripts.select_profiles import select
from tests.unit.test_compare_curves import fixture


def panel():
    control = dict(fixture()["control"], train_rows=80, validation_rows=10, myfm=None)
    grouped = deepcopy(control)
    grouped["trial"]["sgd_order"] = "user"
    cb = deepcopy(grouped)
    cb["method"] = "cb"
    cb["trial"]["alpha"] = 0.08
    sampler = dict(fixture()["sampler"], train_rows=80, validation_rows=10, myfm="0.4.0")
    sampler["trial"] = asdict(BayesianTrial(iterations=12, retained=3))
    groups = [[control]]
    for run in (grouped, cb, sampler):
        groups.append([dict(deepcopy(run), seed=seed) for seed in (1, 3, 7)])
    registry = {
        "fixture": dict(
            arrays=dict(input_hashes=["x", "y", "z"]),
            splits={"2909": dict(train=[80, "a"], validation=[10, "b"]), "4153": {}},
        )
    }
    for group in groups:
        for run in group:
            run["split_seed"] = 2909
    return groups, registry


def test_select_once_and_share_identical_replays_across_deadlines():
    groups, registry = panel()
    for row in groups[-1][0]["curve"]:
        row["wall_s"] += 31
    groups[-1][0]["wall_s"] += 31
    result = select(groups, registry)
    assert select([group[::-1] for group in groups], registry) == result
    assert result["quality"]["svd"]["candidate"] == 1
    assert result["deadlines"]["svd"]["60"]["candidate"] == 0
    assert result["deadlines"]["svd"]["60"]["step"] == 2
    assert result["deadlines"]["bayes"]["60"] is None
    target = result["quality"]["bayes"]["profile"]
    assert result["deadlines"]["bayes"]["600"]["profile"] == target
    assert result["deadlines"]["bayes"]["86400"]["profile"] == target
    assert result["profiles"][target]["trial"]["retained"] == 3
    assert len({str(p) for p in result["profiles"]}) == len(result["profiles"])


def test_select_breaks_quality_ties_by_cpu_then_frozen_order():
    groups, registry = panel()
    other = deepcopy(groups[1])
    for run in other:
        run["trial"]["rate_decay"] = 0.96
    groups.append(other)
    assert select(groups, registry)["quality"]["svd"]["candidate"] == 1
    for run in other[1:]:
        run["curve"][2]["cpu_s"] -= 1
    assert select(groups, registry)["quality"]["svd"]["candidate"] == 4
    other[1]["curve"][2]["rmse"] += 0.01
    assert select(groups, registry)["quality"]["svd"]["candidate"] == 1


@pytest.mark.parametrize("change", ["replication", "partial", "missing", "hash", "duplicate", "version", "defaults"])
def test_selection_rejects_mismatched_or_incomplete_panels(change):
    groups, registry = panel()
    if change == "replication":
        for group in groups:
            for run in group:
                run["split_seed"] = 4153
    elif change == "partial":
        groups[-1].pop()
    elif change == "missing":
        groups.pop()
    elif change == "hash":
        registry["fixture"]["splits"]["2909"]["train"][1] = "other"
    elif change == "duplicate":
        groups.append(groups[1])
    elif change == "version":
        for run in groups[-1]:
            run["myfm"] = "unmatched"
    else:
        for run in groups[1]:
            del run["trial"]["init"]
    with pytest.raises(ValueError):
        select(groups, registry)
