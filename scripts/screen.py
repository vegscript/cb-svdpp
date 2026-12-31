"""Charge one 1M screening attempt within a single-core Linux allocation."""

import argparse
import fcntl
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

ALLOWANCE = 21600


def remaining(records):
    spent = index = 0
    for attempt in records:
        if attempt["candidate"] != index or "cpu_us" not in attempt:
            raise ValueError("unreconciled screening attempt")
        charge = attempt["cpu_us"]
        if not isinstance(charge, int) or charge < 0:
            raise ValueError("invalid CPU charge")
        spent += charge
        index += int(attempt["returncode"] == 0)
    # Whole seconds for RLIMIT_CPU, with a second reserved for launch and accounting.
    limit = (ALLOWANCE * 1_000_000 - spent) // 1_000_000 - 1
    if limit < 1:
        raise ValueError("screening CPU budget exhausted")
    return index, limit


def child_cpu_us():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((usage.ru_utime + usage.ru_stime) * 1_000_000)


def attempt(root, method, index, command):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "ledger.jsonl").open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.seek(0)
        history = [json.loads(line) for line in ledger]
        if (root / "pending.json").exists():
            raise ValueError("unreconciled screening attempt")
        expected, limit = remaining([row for row in history if row["method"] == method])
        if index != expected:
            raise ValueError(f"expected candidate {expected}")
        stem = f"{len(history):03d}-{method}-{index}"
        record = dict(method=method, candidate=index, limit_s=limit, stem=stem)
        pending = root / "pending.json"
        with pending.open("x") as stream:
            json.dump(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        with (root / f"{stem}.json").open("xb") as out, (root / f"{stem}.log").open("xb") as err:
            before = child_cpu_us()
            run = subprocess.run(["prlimit", f"--cpu={limit}:{limit}", "--", *command], stdout=out, stderr=err)
            record.update(cpu_us=child_cpu_us() - before, returncode=run.returncode)
        ledger.write(json.dumps(record) + "\n")
        ledger.flush()
        os.fsync(ledger.fileno())
        pending.unlink()
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("svd", "cb", "bayes"))
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin the allocation to one CPU")
    command = [
        sys.executable,
        "-m",
        "scripts.profile_models",
        "ml1m",
        args.method,
        "--curve",
        "--candidate",
        str(args.index),
    ]
    record = attempt(Path("artifacts/benchmarks/scale-1m-screen"), args.method, args.index, command)
    print(json.dumps(record))
    sys.exit(int(record["returncode"] != 0))
