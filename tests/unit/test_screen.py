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
