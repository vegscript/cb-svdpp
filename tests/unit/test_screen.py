import json
import sys

import pytest

if sys.platform != "linux":
    pytest.skip("Linux screening driver", allow_module_level=True)

import fcntl

from scripts import screen


def test_charges_failures_and_only_advances_completed_trials(tmp_path):
    def run(method, index, code):
        return screen.attempt(tmp_path, method, index, [sys.executable, "-c", code])

    fail = run("cb", 0, "raise SystemExit(4)")
    assert fail["returncode"] == 4 and fail["cpu_us"] > 0
    with pytest.raises(ValueError, match="expected candidate 0"):
        run("cb", 1, "pass")
    ok = run("cb", 0, "print(42)")
    assert ok["limit_s"] < fail["limit_s"] and ok["cpu_us"] > 0
    assert (tmp_path / (ok["stem"] + ".json")).read_text().strip() == "42"
    with pytest.raises(ValueError, match="expected candidate 1"):
        run("cb", 0, "pass")
    other = run("svd", 0, "pass")
    assert other["limit_s"] == fail["limit_s"]
    assert [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()] == [fail, ok, other]


def test_lock_and_unreconciled_shutdown_prevent_new_work(tmp_path):
    with (tmp_path / "ledger.jsonl").open("a") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            screen.attempt(tmp_path, "svd", 0, [])
    (tmp_path / "pending.json").touch()
    with pytest.raises(ValueError, match="unreconciled"):
        screen.attempt(tmp_path, "bayes", 0, [])


def test_hard_cpu_stop_is_charged_and_exhausts_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "ALLOWANCE", 2)
    killed = screen.attempt(
        tmp_path,
        "svd",
        0,
        [sys.executable, "-c", "import time; end = time.process_time() + 3\nwhile time.process_time() < end: pass"],
    )
    assert killed["returncode"] == -9 and killed["limit_s"] == 1
    assert 500_000 < killed["cpu_us"] < 2_000_000
    with pytest.raises(ValueError, match="exhausted"):
        screen.attempt(tmp_path, "svd", 0, [])


def fake_attempt(root, method, index, error=0.9, **changes):
    from dataclasses import asdict

    from scripts.profile_models import screening_trials

    trial = asdict(screening_trials(method)[index])
    last = trial.get("epochs", trial.get("iterations"))
    first = last - trial.get("retained", last) + 1
    curve = [
        dict(step=i, rmse=error if i == first + 1 else 1.0, cpu_s=i / 1e6, wall_s=i / 1e5, peak_rss_kib=100)
        for i in range(first, last + 1)
    ]
    run = dict(
        dataset="ml1m",
        split_seed=1103,
        seed=1,
        revision="rev",
        cpu=7,
        extension="bin",
        input_hashes=["x", "y", "z"],
        train_hash="a",
        validation_hash="b",
        method=method,
        candidate=index,
        trial=trial,
        curve=curve,
        myfm="0.4.0" if method == "bayes" else None,
        cpu_s=0.0005,
        wall_s=1,
        peak_rss_kib=100,
    )
    return screen.attempt(root, method, index, [sys.executable, "-c", f"print({json.dumps(run | changes)!r})"])


def test_audit_ranks_paired_curves_and_debits_every_attempt(tmp_path):
    failure = screen.attempt(tmp_path, "svd", 0, [sys.executable, "-c", "raise SystemExit(4)"])
    records = [failure, fake_attempt(tmp_path, "svd", 0)]
    fake_attempt(tmp_path, "bayes", 0)
    records += [fake_attempt(tmp_path, "svd", i, 0.8) for i in (1, 2)]
    report = screen.audit(tmp_path)["families"]
    svd = report["svd"]
    assert [row["candidate"] for row in svd["ranked"]] == [1, 2, 0]
    assert not svd["complete"] and svd["attempts"] == 4
    assert svd["charged_us"] == sum(record["cpu_us"] for record in records)
    assert svd["remaining_search_us"] + svd["charged_us"] == 43_200_000_000
    assert report["cb"]["ranked"] == [] and report["cb"]["charged_us"] == 0
    (bayes,) = report["bayes"]["ranked"]
    assert bayes["step"] == 66 and not bayes["boundary"]
    assert bayes["replay"]["iterations"] == 66 and bayes["replay"]["retained"] == 2


@pytest.mark.parametrize("changes", [dict(seed=3), dict(revision="other"), dict(trial={}), dict(cpu_s=1000)])
def test_audit_rejects_mismatched_results(tmp_path, changes):
    fake_attempt(tmp_path, "svd", 0)
    fake_attempt(tmp_path, "cb", 0, **changes)
    with pytest.raises(ValueError, match="inconsistent"):
        screen.audit(tmp_path)


def test_audit_rejects_changed_files_and_unreconciled_charges(tmp_path):
    record = fake_attempt(tmp_path, "svd", 0)
    (tmp_path / (record["stem"] + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        screen.audit(tmp_path)
    (tmp_path / "ledger.jsonl").write_text(json.dumps(dict(record, limit_s=1)) + "\n")
    with pytest.raises(ValueError, match="accounting"):
        screen.audit(tmp_path)
    (tmp_path / "pending.json").touch()
    with pytest.raises(ValueError, match="unreconciled"):
        screen.audit(tmp_path)
