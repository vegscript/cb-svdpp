from copy import deepcopy
from dataclasses import asdict

import pytest

from scripts.classic_study import BayesianTrial
from scripts.select_profiles import search_allowance, select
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


def test_deadline_repeats_keep_seed_one_step_and_distinguish_misses_from_unknowns():
    groups, registry = panel()
    sampler = groups[-1]
    # The first eligible Gibbs draw is step 10. Only the second draw meets
    # the target on seed 1. Later seeds have their own, earlier minima.
    sampler[0]["curve"][1]["rmse"] = 0.9
    for run in sampler[1:]:
        run["curve"][0]["rmse"] = 0.1
    sampler[2]["curve"][1]["wall_s"] = 60.001
    result = select(groups, registry)
    assert result["deadlines"]["svd"]["60"]["repeats"] is None
    choice = result["deadlines"]["bayes"]["60"]
    assert choice["step"] == 11
    assert choice["repeats"] == [
        dict(seed=3, wall_s=60, on_time=True),
        dict(seed=7, wall_s=60.001, on_time=False),
    ]
    assert result["deadlines"]["bayes"]["600"]["repeats"][1]["on_time"]
    assert result["time_to_target"]["rmse"] == 0.9
    assert result["time_to_target"]["candidates"][-1] == dict(candidate=3, method="bayes", reached=True, seconds=60)
    sampler[0]["curve"][1]["rmse"] = 0.91
    miss = select(groups, registry)["time_to_target"]["candidates"][-1]
    assert miss == dict(candidate=3, method="bayes", reached=False, seconds=91)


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


def references():
    from scripts.profile_models import screening_trials

    groups, registry = panel()
    reports = []
    for i, method in enumerate(("svd", "cb", "bayes")):
        trial = screening_trials(method)[0]
        run = dict(
            groups[0][0],
            dataset="ml32m",
            method=method,
            trial=asdict(trial),
            myfm="0.4.0" if method == "bayes" else None,
            fit_cpu_s=10,
            through_validation_cpu_s=10.125 + i,
            validation_rmse=0.8,
        )
        del run["curve"]
        if method == "bayes":
            run["samples"] = trial.retained
        else:
            run["epoch_s"] = [0.25] * trial.epochs
        reports.append(run)
    return reports, {"ml32m": registry["fixture"]}


def test_allowance_includes_validation_and_caps_each_family():
    reports, registry = references()
    result = search_allowance(reports, registry)
    assert result == search_allowance(reports[::-1], registry)
    assert result["per_family_cpu_s"] == 97
    reports[1]["through_validation_cpu_s"] = 43201
    capped = search_allowance(reports, registry)
    assert capped["per_family_cpu_s"] == 345600
    assert capped["references_sha256"] != result["references_sha256"]


def test_allowance_requires_three_complete_matching_reference_measurements():
    reports, registry = references()
    for bad in [reports[:2], reports + reports[:1], [reports[1], *reports[1:]]]:
        with pytest.raises(ValueError):
            search_allowance(bad, registry)
    for change in (
        dict(seed=3),
        dict(revision="other"),
        dict(split_seed=4153),
        dict(train_rows=79),
        dict(trial={**reports[0]["trial"], "epochs": 1}),
        dict(epoch_s=[1]),
        dict(curve=[]),
        dict(through_validation_cpu_s=9),
        dict(through_validation_cpu_s=float("inf")),
        dict(validation_rmse=float("nan")),
        dict(peak_rss_kib=20_000_000),
    ):
        with pytest.raises(ValueError):
            search_allowance([reports[0] | change, *reports[1:]], registry)
    reports[-1]["samples"] -= 1
    with pytest.raises(ValueError):
        search_allowance(reports, registry)


def test_freeze_checks_bayesian_minimum_full_chain_and_distinct_deadline_steps():
    import numpy as np

    groups, registry = panel()
    rng = np.random.default_rng(42)
    for run in groups[-1]:
        run["trial"] = asdict(BayesianTrial(iterations=2064, retained=2048))
        run.update(cpu_s=2064, wall_s=2064)
        run["curve"] = [
            dict(
                step=i + 16,
                rmse=0.9 + abs(i - 2001) * 1e-7,
                draw_mean=rng.normal(3, 0.001),
                draw_rmse=rng.normal(1, 0.001),
                cpu_s=i + 16,
                wall_s=i + 16,
                peak_rss_kib=100,
            )
            for i in range(1, 2049)
        ]
    report = select(groups, registry)
    checks = report["gibbs_checks"]
    assert [(r["candidate"], r["step"]) for r in checks] == [(3, t) for t in (60, 600, 2017, 2064)]
    assert not checks[0]["stable"]
    assert checks[2]["stable"] and checks[2]["retained"] == 2001
    assert report["quality"]["bayes"]["step"] == 2017
    screened = deepcopy(groups[-1][0])
    screened["trial"]["rank"] = 64
    screened["curve"][44 - 1]["rmse"] = 0.8
    groups.append([screened])
    check = select(groups, registry)["gibbs_checks"][-1]
    assert check == dict(candidate=4, step=60, retained=44, stable=None, reason="single chain")
