import json
import subprocess
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from recsys_lab.data.splitters import random_split_with_train_coverage
from scripts import confirm
from scripts.classic_study import BayesianTrial, Trial, design, fingerprint
from scripts.study_inputs import inputs, partitions
from tests.unit.test_study_inputs import fixture


@pytest.mark.parametrize("method", ["svd", "cb", "bayes"])
def test_locked_fit_matches_fresh_prediction_and_metrics(method):
    _, split = fixture(2909)
    train, target = split.train, split.test
    if method == "bayes":
        pytest.importorskip("myfm")
        trial = BayesianTrial(rank=3, iterations=10, retained=6)
        model = trial.model(101)
        trial.fit(model, train, design(train))
        expected = model.predict(design(target))
    else:
        trial = Trial(
            rank=3,
            epochs=3,
            users=2,
            items=2,
            induction_epochs=2,
            restarts=1,
            alpha=0 if method == "svd" else 0.08,
            sgd_order="user",
            rate_decay=0.96,
        )
        expected = trial.model(train, 101).fit(train).predict_dataset(target, clip=False)
    metrics, errors = confirm.evaluate(dict(method=method, trial=asdict(trial)), train, target, 101)
    residual = np.clip(expected, 1, 5) - target.ratings
    np.testing.assert_allclose(errors, residual, rtol=0, atol=1e-12)
    assert metrics == pytest.approx(
        dict(
            rmse=np.mean(residual**2) ** 0.5,
            mae=np.mean(abs(residual)),
            residual_mean=residual.mean(),
            abs_error_p95=np.quantile(abs(residual), 0.95),
            over_two=np.mean(abs(residual) > 2),
        )
    )


def test_git_freeze_blocks_drift_before_loading_and_replays_both_splits(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            text=True,
        ).strip()

    work = tmp_path / "checkout"
    work.mkdir()
    monkeypatch.chdir(work)
    git("init", "-q")
    data, _ = fixture(2909)
    data.name = "ml20m"
    registry = confirm.REGISTRY
    registry.parent.mkdir(parents=True)
    release = dict(
        arrays=inputs(data),
        splits={str(s): partitions(random_split_with_train_coverage(data, seed=s)) for s in confirm.SPLITS},
    )
    registry.write_text(json.dumps({data.name: release}))
    manifest = Path("data/processed/ml20m/inputs_manifest.json")
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    git("add", ".")
    git("commit", "-qm", "fixture")
    root = tmp_path / "local"
    root.mkdir()
    ledger = root / "ledger.jsonl"
    ledger.write_text('{"attempt":1}\n')
    trial = Trial(rank=4, epochs=2, alpha=0)
    selection = dict(
        context=dict(
            dataset=data.name,
            split_seed=2909,
            cpu=2,
            revision=git("rev-parse", "HEAD"),
            extension=fingerprint(np.fromfile(confirm._native.__file__, dtype=np.uint8)),
        ),
        myfm="0.4.0",
        release_sha256=confirm.digest(release),
        profiles=[dict(method="svd", trial=asdict(trial))],
    )
    monkeypatch.setattr(confirm, "audit_search", lambda *_: dict(selection=selection))
    monkeypatch.setattr(confirm, "version", lambda _: "0.4.0")
    monkeypatch.setattr(confirm.os, "sched_getaffinity", lambda _: {2})
    reads = []

    def load(*args, **kwargs):
        reads.append(1)
        return data

    monkeypatch.setattr(confirm, "load_ratings_data_from_manifest", load)
    args = SimpleNamespace(dataset=data.name, root=root, seed=101, split=2909, profile=0)
    with pytest.raises(subprocess.CalledProcessError):
        confirm.run(args)
    plan = registry.parent / "scale-ml20m-confirmation.json"
    plan.write_text(json.dumps(confirm.proposal(root)))
    with pytest.raises(ValueError, match="clean"):
        confirm.run(args)
    git("add", ".")
    git("commit", "-qm", "freeze")
    ledger.write_text("changed")
    with pytest.raises(ValueError, match="evidence"):
        confirm.run(args)
    ledger.write_text('{"attempt":1}\n')
    selection["profiles"][0]["trial"]["rank"] += 1
    with pytest.raises(ValueError, match="evidence"):
        confirm.run(args)
    selection["profiles"][0]["trial"]["rank"] -= 1
    assert not reads
    for args.split in confirm.SPLITS:
        confirm.run(args)
        out = root / "confirmation" / str(args.split) / "0" / "101"
        run = json.loads((out / "result.json").read_text())
        assert run["test"] == release["splits"][str(args.split)]["test"]
        assert run["errors_sha256"] == fingerprint(np.load(out / "errors.npy"))
        with pytest.raises(FileExistsError):
            confirm.run(args)
    Path("scripts").mkdir()
    Path("scripts/model.py").touch()
    git("add", ".")
    git("commit", "-qm", "different code")
    reads.clear()
    with pytest.raises(subprocess.CalledProcessError):
        confirm.run(args)
    assert not reads


def test_common_draws_match_separate_families_and_reject_swapped_outputs(tmp_path):
    from scripts.compare_curves import BUDGETS
    from scripts.paired_rmse import rmse_contrasts
    from scripts.report_confirmation import summarize

    _, split = fixture(2909)
    target = split.test
    methods = ["svd", "cb", "bayes", "svd"]
    quality = {m: dict(profile=i) for i, m in enumerate(methods[:3])}
    budgets = {m: {str(t): dict(profile=i) for t in BUDGETS} for i, m in enumerate(methods[:3])}
    budgets["svd"]["60"] = dict(profile=3)
    budgets["bayes"]["60"] = None
    times = [
        dict(candidate=i, method=m, reached=hit, seconds=t)
        for i, (m, hit, t) in enumerate(
            [("svd", True, 26), ("cb", True, 27), ("bayes", False, 8), ("svd", False, 3), ("svd", True, 18)]
        )
    ]
    frozen = dict(
        allowance=dict(per_family_cpu_s=100),
        completed=dict(svd=5, cb=3, bayes=3),
        charged_us=dict(svd=83_000_001, cb=79_000_000, bayes=26_000_000),
        selection=dict(
            context=dict(dataset="ml32m", split_seed=2909),
            time_to_target=dict(rmse=0.9, candidates=times),
            profiles=[dict(method=m) for m in methods],
            quality=quality,
            gibbs_checks=[dict(candidate=2, step=64, stable=False)],
            deadlines=budgets,
        ),
    )
    rng = np.random.default_rng(42)
    matrices = (
        rng.uniform(-0.02, 0.02, (4, len(confirm.SEEDS), len(target))) + np.array([0.3, 0.1, 0.4, 0.7])[:, None, None]
    )
    for i, arr in enumerate(matrices):
        for seed, values in zip(confirm.SEEDS, arr, strict=True):
            path = tmp_path / "confirmation" / "2909" / str(i) / str(seed)
            path.mkdir(parents=True)
            record = dict(
                freeze_sha256=confirm.digest(frozen),
                profile=i,
                seed=seed,
                split=2909,
                test=[len(target), fingerprint(target.row_indices)],
                errors_sha256=fingerprint(values),
                metrics=confirm.error_metrics(values),
                wall_s=[10, 5, 15, 2][i] + (50 if seed == 101 else 0),
                cpu_s=seed / 10,
                peak_rss_kib=100 + (20 if seed == 127 and i == 1 else 0),
            )
            np.save(path / "errors.npy", values)
            (path / "result.json").write_text(json.dumps(record))
    report = summarize(tmp_path, frozen, 2909, target, draws=131)
    search = report["validation_search"]
    assert search["split"] == 2909 and search["target_rmse"] == 0.9 and search["per_family_cpu_s"] == 100
    assert search["methods"]["svd"] == dict(
        fastest_hit_s=18, candidates=[times[0], times[3], times[4]], completed_fits=5, charged_cpu_us=83_000_001
    )
    assert search["methods"]["bayes"]["fastest_hit_s"] is None
    assert search["methods"]["bayes"]["candidates"] == [times[2]]
    assert report["quality"]["winner"] == "cb"
    assert report["quality"]["validation"] == quality
    assert report["validation_gibbs_checks"] == frozen["selection"]["gibbs_checks"]
    assert report["deadlines"]["60"]["validation"] == {m: rows["60"] for m, rows in budgets.items()}
    # CB is fastest among the quality choices but has the highest one-run peak.
    # SVD profile 0 dominates Bayesian MF.
    assert [row["profile"] for row in report["frontier"]] == [3, 1, 0]
    cost = report["profiles"][1]["cost"]
    assert cost["wall_s"] == 5 and cost["cpu_s"] == 14.9 and cost["peak_rss_kib"] == 120
    assert cost["rmse"] == report["profiles"][1]["means"]["rmse"]
    assert report["deadlines"]["60"]["profiles"]["bayes"] is None
    assert "winner" not in report["deadlines"]["600"]
    for row in [report["quality"], report["deadlines"]["60"]]:
        subset = {m: matrices[i] for m, i in row["profiles"].items() if i is not None}
        expected = rmse_contrasts(target.user_ids, subset, draws=131)
        for actual in row["contrasts"]:
            pair = actual["first"], actual["second"]
            np.testing.assert_allclose(actual["interval"], expected[pair]["interval"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(actual["per_seed"], expected[pair]["per_seed"], rtol=0, atol=1e-12)
    for change in (dict(wall_s=-1), dict(cpu_s=float("nan")), dict(peak_rss_kib=20_000_000)):
        (path / "result.json").write_text(json.dumps({**record, **change}))
        with pytest.raises(ValueError, match="inconsistent replay"):
            summarize(tmp_path, frozen, 2909, target, draws=4)
    (path / "result.json").write_text(json.dumps(record))
    np.save(path / "errors.npy", values[::-1])
    with pytest.raises(ValueError, match="inconsistent replay"):
        summarize(tmp_path, frozen, 2909, target, draws=4)


def test_one_win_or_exact_margin_is_unresolved():
    from scripts.report_confirmation import winner

    pairs = {
        ("svd", "cb"): dict(interval=[0.001, 0.003]),
        ("svd", "bayes"): dict(interval=[-0.003, 0.001]),
        ("cb", "bayes"): dict(interval=[-0.005, -0.003]),
    }
    assert winner(pairs) is None
    pairs["svd", "cb"]["interval"][0] = 0.001001
    assert winner(pairs) == "cb"


def test_search_replays_every_attempt_and_binds_the_original_plan(tmp_path, monkeypatch):
    from scripts import screen, study_inputs
    from scripts.select_profiles import search_allowance
    from tests.unit.test_select_profiles import panel, references

    refs, registry = references()
    root = tmp_path
    registry_path = root / "registry.json"
    registry_path.write_text(json.dumps(registry))
    for module in (study_inputs, confirm):
        monkeypatch.setattr(module, "REGISTRY", registry_path)
    (root / "references").mkdir()
    for ref in refs:
        (root / "references" / (ref["method"] + ".json")).write_text(json.dumps(ref))
    allowance = search_allowance(refs, registry)
    (root / "allowance.json").write_text(json.dumps(allowance))
    groups, _ = panel()
    curves = [dict(run, dataset="ml32m") for group in groups for run in group]
    plan = [{k: run[k] for k in ("method", "trial", "seed")} for run in curves]
    path = root / "plan.json"
    path.write_text(json.dumps(plan[:2]))
    monkeypatch.setattr(
        "scripts.profile_models.execution_context", lambda: dict(cpu=1, revision="rev", extension="bin")
    )
    monkeypatch.setattr(screen, "version", lambda _: "0.4.0")
    ticks = iter(i * 6_000_000 for i in range(2 * (len(plan) + 1)))
    monkeypatch.setattr(screen, "child_cpu_us", lambda: next(ticks))
    calls = iter([None, *curves])

    def fit(cmd, stdout, stderr):
        run = next(calls)
        if run is None:
            return 1, None
        assert cmd[cmd.index("ml32m") + 1] == run["method"]
        assert int(cmd[cmd.index("--seed") + 1]) == run["seed"]
        assert json.loads(cmd[-1]) == run["trial"]
        stdout.write(
            json.dumps({**run, "cpu_s": 5, "curve": [dict(p, cpu_s=p["step"] / 10) for p in run["curve"]]}).encode()
        )
        return 0, None

    monkeypatch.setattr(screen, "_stop_guard", lambda: nullcontext(fit))
    assert screen.attempt(root)["returncode"] == 1
    assert screen.attempt(root)["limit_s"] == 90
    for invalid in ([plan[1]], [plan[0], plan[0]], [plan[0], plan[2]]):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="plan"):
            screen.attempt(root)
    path.write_text(json.dumps([plan[0], plan[4]]))
    with pytest.raises(ValueError, match="changed search plan"):
        screen.attempt(root)
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="incomplete"):
        confirm.proposal(root)
    for _ in plan[1:]:
        screen.attempt(root)
    result = confirm.proposal(root)
    assert result["completed"] == {"svd": 4, "cb": 3, "bayes": 3}
    assert result["charged_us"] == {"svd": 30_000_000, "cb": 18_000_000, "bayes": 18_000_000}
    assert result["selection"]["quality"]["svd"]["candidate"] == 1
    with pytest.raises(ValueError, match="no further"):
        screen.attempt(root)
    ledger = root / "ledger.jsonl"
    original = ledger.read_text()
    rows = [json.loads(line) for line in original.splitlines()]
    for update in (dict(cpu_us=1), dict(cpu_us=100_000_000), dict(sha256="wrong")):
        ledger.write_text("\n".join(json.dumps(r if i != len(rows) - 1 else r | update) for i, r in enumerate(rows)))
        with pytest.raises(ValueError):
            confirm.proposal(root)
    ledger.write_text(original)
    (root / "pending.json").touch()
    with pytest.raises(ValueError, match="unreconciled"):
        confirm.proposal(root)
