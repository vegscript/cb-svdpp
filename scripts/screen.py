"""Charge one 1M screening attempt or audit the completed validation curves."""

import argparse
import fcntl
import hashlib
import json
import os
import resource
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

SEARCH_SECONDS = 12 * 3600
ALLOWANCE = SEARCH_SECONDS // 2
METHODS = ("svd", "cb", "bayes")


def balances(records):
    """Derive each start limit and candidate from the preceding attempts."""
    charged = dict.fromkeys(METHODS, 0)
    completed = dict.fromkeys(METHODS, 0)
    for position, row in enumerate(records):
        name = row["method"]
        if name not in charged:
            raise ValueError("unknown screening method")
        index = completed[name]
        stem = f"{position:03d}-{name}-{index}"
        if (
            row["candidate"] != index
            or row["stem"] != stem
            or row["limit_s"] != cpu_limit(charged[name])
            or type(row["returncode"]) is not int
            or type(row["cpu_us"]) is not int
            or row["cpu_us"] <= 0
        ):
            raise ValueError(f"invalid accounting at {stem}")
        charged[name] += row["cpu_us"]
        completed[name] += int(row["returncode"] == 0)
        if charged[name] > ALLOWANCE * 1_000_000:
            raise ValueError(f"screening budget exceeded for {name}")
    return charged, completed


def cpu_limit(spent):
    # Whole seconds for RLIMIT_CPU, with a second reserved for launch and accounting.
    limit = (ALLOWANCE * 1_000_000 - spent) // 1_000_000 - 1
    if limit < 1:
        raise ValueError("screening CPU budget exhausted")
    return limit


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
        charged, completed = balances(history)
        limit = cpu_limit(charged[method])
        if index != completed[method]:
            raise ValueError(f"expected candidate {completed[method]}")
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
        if run.returncode == 0:
            record["sha256"] = hashlib.sha256((root / f"{stem}.json").read_bytes()).hexdigest()
        ledger.write(json.dumps(record) + "\n")
        ledger.flush()
        os.fsync(ledger.fileno())
        pending.unlink()
        return record


def audit(root):
    """Replay charges and rank only verified, complete seed-one curves."""
    from scripts.compare_curves import MATCH, best_checkpoint, check_curve, replay_profile
    from scripts.profile_models import screening_trials

    plans = {name: screening_trials(name) for name in METHODS}
    ranked = {name: [] for name in METHODS}
    context = None
    with (root / "ledger.jsonl").open("rb") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if (root / "pending.json").exists():
            raise ValueError("unreconciled screening attempt")
        raw = ledger.read()
        records = [json.loads(line) for line in raw.splitlines()]
        charged, completed = balances(records)
        for record in records:
            name, index, stem = record["method"], record["candidate"], record["stem"]
            if index >= len(plans[name]):
                raise ValueError(f"unknown candidate at {stem}")
            if record["returncode"]:
                continue
            payload = (root / f"{stem}.json").read_bytes()
            if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError(f"changed screening result at {stem}")
            run = json.loads(payload)
            cohort = {key: run[key] for key in MATCH}
            if context is None:
                context = cohort
            if (
                cohort != context
                or run["dataset"] != "ml1m"
                or run["split_seed"] != 1103
                or run["seed"] != 1
                or run["candidate"] != index
                or run["method"] != name
                or run["trial"] != asdict(plans[name][index])
                or run["myfm"] != ("0.4.0" if name == "bayes" else None)
                or round(run["cpu_s"] * 1_000_000) > record["cpu_us"] + 1
            ):
                raise ValueError(f"inconsistent screening result at {stem}")
            check_curve(run)
            best = best_checkpoint(run)
            step = best["step"]
            ranked[name].append(
                dict(
                    candidate=index,
                    step=step,
                    rmse=best["rmse"],
                    cpu_s=best["cpu_s"],
                    boundary=step in (run["curve"][0]["step"], run["curve"][-1]["step"]),
                    replay=replay_profile(run, step),
                )
            )

    families = {}
    for name, rows in ranked.items():
        spent = charged[name]
        families[name] = dict(
            attempts=sum(row["method"] == name for row in records),
            planned=len(plans[name]),
            complete=completed[name] == len(plans[name]),
            charged_us=spent,
            remaining_search_us=SEARCH_SECONDS * 1_000_000 - spent,
            ranked=sorted(rows, key=lambda row: (row["rmse"], row["cpu_s"], row["candidate"])),
        )
    return dict(ledger_sha256=hashlib.sha256(raw).hexdigest(), context=context, families=families)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHODS, "report"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    root = Path("artifacts/benchmarks/scale-1m-screen")
    if args.method == "report":
        if args.index is not None:
            parser.error("report takes no index")
        print(json.dumps(audit(root), allow_nan=False, indent=2))
        sys.exit(0)
    if args.index is None:
        parser.error("specify a candidate index")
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
    record = attempt(root, args.method, args.index, command)
    print(json.dumps(record))
    sys.exit(int(record["returncode"] != 0))
