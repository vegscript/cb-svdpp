import json
import os
import signal
import subprocess
import sys
from pathlib import Path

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
    if method == "bayes":
        for point in curve:
            point.update(draw_mean=point["step"] / 10, draw_rmse=point["step"] / 100)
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


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_stop_driver_charges_child_and_retries_same_candidate(tmp_path, sig):
    child = """
import os, sys, time
print(os.getpid(), flush=True)
os.kill(int(sys.argv[1]), int(sys.argv[2]))
time.sleep(3)
print("escaped")
"""
    driver = """
import os, sys
from pathlib import Path
from scripts import screen
screen.attempt(Path(sys.argv[1]), "cb", 0, [sys.executable, "-c", sys.argv[2], str(os.getpid()), sys.argv[3]])
"""
    subprocess.run([sys.executable, "-c", driver, str(tmp_path), child, str(int(sig))], check=True, timeout=15)
    failed = json.loads((tmp_path / "ledger.jsonl").read_text())
    pid = int((tmp_path / "000-cb-0.json").read_text())
    assert not Path("/proc", str(pid)).exists()
    assert failed["returncode"] == -signal.SIGKILL and failed["stop_signal"] == sig
    assert failed["cpu_us"] > 0 and "sha256" not in failed
    assert not (tmp_path / "pending.json").exists()
    for change in (dict(returncode=0), dict(stop_signal=0), dict(sha256="invalid")):
        with pytest.raises(ValueError, match="accounting"):
            screen.balances([failed | change])
    retry = fake_attempt(tmp_path, "cb", 0)
    assert retry["stem"] == "001-cb-0" and retry["limit_s"] < failed["limit_s"]
    report = screen.audit(tmp_path)["families"]["cb"]
    assert report["charged_us"] == failed["cpu_us"] + retry["cpu_us"]
    assert [row["candidate"] for row in report["ranked"]] == [0]


def test_stop_before_child_handle_is_ready(tmp_path, monkeypatch):
    original = os.pidfd_open
    handlers = {sig: signal.getsignal(sig) for sig in screen.STOP_SIGNALS}

    def interrupt(pid):
        fd = original(pid)
        signal.raise_signal(signal.SIGTERM)
        return fd

    monkeypatch.setattr(os, "pidfd_open", interrupt)
    record = screen.attempt(tmp_path, "svd", 0, [sys.executable, "-c", "import time; time.sleep(3)"])
    assert record["returncode"] == -signal.SIGKILL and record["stop_signal"] == signal.SIGTERM
    assert all(signal.getsignal(sig) == handler for sig, handler in handlers.items())


def test_unavailable_process_handle_blocks_retry(tmp_path, monkeypatch):
    def unavailable(pid):
        nonlocal child
        child = pid
        raise OSError("pidfd unavailable")

    child = None
    monkeypatch.setattr(os, "pidfd_open", unavailable)
    with pytest.raises(OSError, match="pidfd unavailable"):
        screen.attempt(tmp_path, "svd", 0, [sys.executable, "-c", "import time; time.sleep(3)"])
    assert child is not None and not Path("/proc", str(child)).exists()
    assert not (tmp_path / "ledger.jsonl").read_text()
    with pytest.raises(ValueError, match="unreconciled"):
        screen.attempt(tmp_path, "svd", 0, [])


def test_refinement_reuses_screen_and_charges_both_stages(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from scripts import study_inputs
    from scripts.select_profiles import select

    registry = {
        "ml1m": dict(
            arrays=dict(input_hashes=["x", "y", "z"]),
            splits={"1103": dict(train=[80, "a"], validation=[10, "b"])},
        )
    }
    file = tmp_path / "registry.json"
    file.write_text(json.dumps(registry))
    monkeypatch.setattr(study_inputs, "REGISTRY", file)
    failure = screen.attempt(tmp_path, "cb", 0, [sys.executable, "-c", "raise SystemExit(4)"])
    starts = {}
    for method in ("bayes", "svd", "cb"):
        row = fake_attempt(tmp_path, method, 0, train_rows=80, validation_rows=10)
        starts[method] = json.loads((tmp_path / (row["stem"] + ".json")).read_text())
    report = screen.audit(tmp_path)
    budget = report["refinement"]
    assert budget["screen_attempts"] == 4 and not any(budget["screen_complete"].values())
    assert budget["screen_charged_us"]["cb"] == failure["cpu_us"] + row["cpu_us"]
    (tmp_path / "allowance.json").write_text(json.dumps(budget))
    plan = [dict(method=m, trial=starts[m]["trial"], seed=s) for s in (3, 7) for m in ("cb", "svd", "bayes")]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([plan[0] | dict(seed=1)]))
    with pytest.raises(ValueError, match="invalid planned"):
        screen.attempt(tmp_path)
    path.write_text(json.dumps(plan[:3]))
    monkeypatch.setattr(
        "scripts.profile_models.execution_context", lambda: dict(cpu=7, revision="rev", extension="bin")
    )
    monkeypatch.setattr(screen, "version", lambda _: "0.4.0")
    ticks = iter(i * 2_500_000 for i in range(14))
    monkeypatch.setattr(screen, "child_cpu_us", lambda: next(ticks))
    calls = iter([None, *plan])

    def fit(cmd, stdout, stderr):
        spec = next(calls)
        if spec is None:
            return 4, None
        assert cmd[cmd.index("ml1m") + 1] == spec["method"]
        assert int(cmd[cmd.index("--seed") + 1]) == spec["seed"]
        stdout.write(json.dumps(starts[spec["method"]] | spec | dict(candidate=None)).encode())
        return 0, None

    monkeypatch.setattr(screen, "_stop_guard", lambda: nullcontext(fit))
    fail = screen.attempt(tmp_path)
    assert fail["returncode"] == 4
    partial = screen.audit(tmp_path)
    assert partial["selection"] is None
    assert partial["charged_us"]["cb"] == budget["screen_charged_us"]["cb"] + fail["cpu_us"]
    with pytest.raises(ValueError, match="closed"):
        screen.attempt(tmp_path, "cb", 1, [])
    path.write_text(json.dumps(plan[::-1]))
    with pytest.raises(ValueError, match="changed search plan"):
        screen.attempt(tmp_path)
    path.write_text(json.dumps(plan[:3]))
    for _ in plan[:3]:
        screen.attempt(tmp_path)
    assert screen.audit(tmp_path)["selection"] is None
    path.write_text(json.dumps(plan))
    for _ in plan[3:]:
        screen.attempt(tmp_path)
    result = screen.audit(tmp_path)
    records = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    spent = dict.fromkeys(screen.METHODS, 0)
    for i, record in enumerate(records):
        method = record["method"]
        assert record["limit_s"] == ((21600 if i < 4 else 43200) * 1_000_000 - spent[method]) // 1_000_000 - 1
        spent[method] += record["cpu_us"]
    assert result["charged_us"] == spent
    assert result["completed"] == dict.fromkeys(screen.METHODS, 3)
    groups = [[starts[m], *(dict(starts[m], seed=s, candidate=None) for s in (3, 7))] for m in screen.METHODS]
    assert result["selection"] == select(groups, registry)
    records[0]["cpu_us"] += 1
    (tmp_path / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="allowance|accounting"):
        screen.audit(tmp_path)


def test_screen_checks_environment_before_spending_or_advancing(tmp_path, monkeypatch):
    prior = fake_attempt(tmp_path, "svd", 0)
    ledger = tmp_path / "ledger.jsonl"
    before = ledger.read_bytes()
    context = dict(cpu=7, revision="rev", extension="bin")
    for changes in (dict(cpu=6), dict(revision="next"), dict(extension="rebuilt")):
        monkeypatch.setattr("scripts.profile_models.execution_context", lambda c=changes: context | c)
        with pytest.raises(ValueError, match="environment"):
            screen.attempt(tmp_path, "cb", 0)
    monkeypatch.setattr("scripts.profile_models.execution_context", lambda: context)
    monkeypatch.setattr(screen, "version", lambda _: "other")
    with pytest.raises(ValueError, match="myfm"):
        screen.attempt(tmp_path, "bayes", 0)
    with pytest.raises(ValueError, match="unknown screening candidate"):
        screen.attempt(tmp_path, "svd", 20)
    (tmp_path / (prior["stem"] + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="changed screening result"):
        screen.attempt(tmp_path, "svd", 1)
    assert ledger.read_bytes() == before
    assert not list(tmp_path.glob("001-*"))
    assert not (tmp_path / "pending.json").exists()


def test_screen_accepts_initial_and_matching_restart(tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(
        "scripts.profile_models.execution_context", lambda: dict(cpu=7, revision="rev", extension="bin")
    )
    audits = tmp_path / "source"
    ticks = iter(i * 5000 for i in range(4))

    def launch(cmd, stdout, stderr):
        index = int(cmd[-1])
        assert cmd[-5:-1] == ["ml1m", "svd", "--curve", "--candidate"]
        stdout.write((audits / f"{index:03d}-svd-{index}.json").read_bytes())
        return 0, None

    for index in (0, 1):
        fake_attempt(audits, "svd", index)
    monkeypatch.setattr(screen, "child_cpu_us", lambda: next(ticks))
    monkeypatch.setattr(screen, "_stop_guard", lambda: nullcontext(launch))
    for index in (0, 1):
        assert screen.attempt(tmp_path, "svd", index)["candidate"] == index
    assert screen.audit(tmp_path)["families"]["svd"]["charged_us"] == 10_000
