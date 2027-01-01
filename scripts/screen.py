"""Charge one planned fit, including failed attempts, or audit the 1M screen."""

import argparse
import fcntl
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

SEARCH_SECONDS = 12 * 3600
ALLOWANCE = SEARCH_SECONDS // 2
METHODS = ("svd", "cb", "bayes")
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def balances(records, allowance_us=None, screen_attempts=0):
    """Derive each start limit and candidate from the preceding attempts."""
    if allowance_us is None:
        allowance_us = ALLOWANCE * 1_000_000
    charged = dict.fromkeys(METHODS, 0)
    completed = dict.fromkeys(METHODS, 0)
    for position, row in enumerate(records):
        name = row["method"]
        if name not in charged:
            raise ValueError("unknown screening method")
        ceiling = ALLOWANCE * 1_000_000 if position < screen_attempts else allowance_us
        index = completed[name]
        stem = f"{position:03d}-{name}-{index}"
        if (
            row["candidate"] != index
            or row["stem"] != stem
            or row["limit_s"] != cpu_limit(charged[name], ceiling)
            or type(row["returncode"]) is not int
            or type(row["cpu_us"]) is not int
            or row["cpu_us"] <= 0
            or (
                "stop_signal" in row
                and (
                    type(row["stop_signal"]) is not int
                    or row["stop_signal"] not in STOP_SIGNALS
                    or row["returncode"] == 0
                    or "sha256" in row
                )
            )
        ):
            raise ValueError(f"invalid accounting at {stem}")
        charged[name] += row["cpu_us"]
        completed[name] += int(row["returncode"] == 0)
        if charged[name] > ceiling:
            raise ValueError(f"screening budget exceeded for {name}")
    return charged, completed


def cpu_limit(spent, allowance_us):
    # Whole seconds for RLIMIT_CPU, with a second reserved for launch and accounting.
    limit = (allowance_us - spent) // 1_000_000 - 1
    if limit < 1:
        raise ValueError("screening CPU budget exhausted")
    return limit


def child_cpu_us():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((usage.ru_utime + usage.ru_stime) * 1_000_000)


def search_inputs(root, records):
    from scripts.classic_study import BayesianTrial, Trial
    from scripts.select_profiles import digest, primary_release, search_allowance
    from scripts.study_inputs import REGISTRY

    initial = []
    count = next((i for i, row in enumerate(records) if "planned" in row), len(records))
    if count:
        report, initial = screen_results(root, records[:count])
        allowance = report["refinement"]
        if allowance is None:
            raise ValueError("need a 1M reference for each family")
        primary_release(initial[0], json.loads(REGISTRY.read_text()))
    else:
        refs = [json.loads((root / "references" / f"{name}.json").read_text()) for name in METHODS]
        allowance = search_allowance(refs, json.loads(REGISTRY.read_text()))
    if allowance != json.loads((root / "allowance.json").read_text()):
        raise ValueError("search allowance differs from the reference fits")
    plan = json.loads((root / "plan.json").read_text())
    if not plan or (not initial and plan[0] != dict(method="svd", seed=1, trial=refs[0]["trial"])):
        raise ValueError("start the plan with the SVD++ reference")
    seen = {(r["method"], digest(r["trial"])): {1} for r in initial}
    for spec in plan:
        name, trial = spec["method"], spec["trial"]
        seeds = seen.setdefault((name, digest(trial)), set())
        cls = BayesianTrial if name == "bayes" else Trial
        if (
            set(spec) != {"method", "trial", "seed"}
            or name not in METHODS
            or spec["seed"] not in (1, 3, 7)
            or spec["seed"] in seeds
            or (not seeds and spec["seed"] != 1)
            or asdict(cls(**trial)) != trial
            or (name == "svd" and trial["alpha"] != 0)
            or (name == "cb" and not 0 < trial["alpha"] <= 1)
        ):
            raise ValueError("invalid planned fit")
        seeds.add(spec["seed"])
    return allowance, plan, initial


def planned_runs(records, allowance, plan):
    """Check all announced prefixes, including the ones used by failed attempts."""
    from scripts.select_profiles import digest

    position = announced = 0
    checksums = {}
    for row in records[allowance.get("screen_attempts", 0) :]:
        size = row["planned"]
        if size not in checksums:
            checksums[size] = digest([allowance, plan[:size]])
        if not (announced <= size <= len(plan) and position < size and checksums[size] == row["plan_sha256"]):
            raise ValueError("changed search plan")
        spec = plan[position]
        if spec["method"] != row["method"]:
            raise ValueError("unexpected method in search plan")
        announced = size
        if row["returncode"] == 0:
            position += 1
            yield row, spec


@contextmanager
def _stop_guard():
    """Keep the driver alive through accounting, even on a group-wide stop."""
    stopped = None
    target = None

    def stop(signum, frame):
        nonlocal stopped
        stopped = stopped or signum
        if target is not None:
            # A pidfd cannot be redirected to a later process by PID reuse.
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(target, signal.SIGKILL)

    def launch(command, stdout, stderr):
        nonlocal target
        with subprocess.Popen(command, stdout=stdout, stderr=stderr) as child:
            try:
                fd = os.pidfd_open(child.pid)
            except OSError:
                child.kill()
                raise
            try:
                target = fd
                if stopped is not None:  # Signal during spawn, before the handle was ready.
                    stop(stopped, None)
                code = child.wait()
            finally:
                target = None
                os.close(fd)
        return code, stopped

    with ExitStack() as stack:
        for sig in STOP_SIGNALS:
            stack.callback(signal.signal, sig, signal.signal(sig, stop))
        yield launch


def attempt(root, method=None, index=None, command=None):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "ledger.jsonl").open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.seek(0)
        history = [json.loads(line) for line in ledger]
        if (root / "pending.json").exists():
            raise ValueError("unreconciled screening attempt")
        extra = {}
        allowance_us = ALLOWANCE * 1_000_000
        screen_attempts = 0
        if method is None:
            from scripts.select_profiles import digest

            allowance, plan, _ = search_inputs(root, history)
            screen_attempts = allowance.get("screen_attempts", 0)
            position = sum(1 for _ in planned_runs(history, allowance, plan))
            if position >= len(plan):
                raise ValueError("no further trial planned")
            spec = plan[position]
            method = spec["method"]
            extra = dict(planned=len(plan), plan_sha256=digest([allowance, plan]))
            allowance_us = int(allowance["per_family_cpu_s"] * 1_000_000)
            context = allowance["context"]
            dataset = context["dataset"]
            options = ["--seed", str(spec["seed"]), "--overrides", json.dumps(spec["trial"])]
        elif any("planned" in row for row in history):
            raise ValueError("initial screen already closed")
        elif command is None:
            report, _ = screen_results(root, history)
            if not 0 <= index < report["families"][method]["planned"]:
                raise ValueError("unknown screening candidate")
            context = report["context"]
            dataset = "ml1m"
            options = ["--candidate", str(index)]
        if command is None:
            from scripts.profile_models import execution_context

            current = execution_context()
            if context and any(context[k] != value for k, value in current.items()):
                raise ValueError("search environment differs from earlier fits")
            if method == "bayes" and version("myfm") != "0.4.0":
                raise ValueError("search requires myfm 0.4.0")
            command = [sys.executable, "-m", "scripts.profile_models", dataset, method, "--curve", *options]
        charged, completed = balances(history, allowance_us, screen_attempts)
        limit = cpu_limit(charged[method], allowance_us)
        if extra:
            index = completed[method]
        if index != completed[method]:
            raise ValueError(f"expected candidate {completed[method]}")
        stem = f"{len(history):03d}-{method}-{index}"
        record = dict(method=method, candidate=index, limit_s=limit, stem=stem, **extra)
        with _stop_guard() as launch:
            pending = root / "pending.json"
            with pending.open("x") as stream:
                json.dump(record, stream)
                stream.flush()
                os.fsync(stream.fileno())
            with (root / f"{stem}.json").open("xb") as out, (root / f"{stem}.log").open("xb") as err:
                before = child_cpu_us()
                code, stopped = launch(["prlimit", f"--cpu={limit}:{limit}", "--", *command], stdout=out, stderr=err)
                record.update(cpu_us=child_cpu_us() - before, returncode=code)
                if record["cpu_us"] <= 0:
                    raise ValueError(f"missing CPU charge at {stem}")
                if stopped is not None:
                    record["stop_signal"] = stopped
                    record["returncode"] = code or -stopped
            if record["returncode"] == 0:
                record["sha256"] = hashlib.sha256((root / f"{stem}.json").read_bytes()).hexdigest()
            ledger.write(json.dumps(record) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
            pending.unlink()
            return record


def verified_result(root, record):
    stem = record["stem"]
    payload = (root / f"{stem}.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"changed screening result at {stem}")
    run = json.loads(payload)
    if run["method"] != record["method"] or not 0 < round(run["cpu_s"] * 1_000_000) <= record["cpu_us"] + 1:
        raise ValueError(f"inconsistent screening result at {stem}")
    return run


def audit_search(root, ledger, *, require_complete=True):
    """Verify planned curves and reconcile all charges before selection."""
    from scripts.select_profiles import digest, select
    from scripts.study_inputs import REGISTRY

    records = [json.loads(line) for line in ledger.splitlines()]
    allowance, plan, initial = search_inputs(root, records)
    charged, completed = balances(
        records, int(allowance["per_family_cpu_s"] * 1_000_000), allowance.get("screen_attempts", 0)
    )
    groups = {(r["method"], digest(r["trial"])): [r] for r in initial}
    for record, spec in planned_runs(records, allowance, plan):
        run = verified_result(root, record)
        if spec != {key: run[key] for key in ("method", "trial", "seed")}:
            raise ValueError("result differs from planned fit")
        if any(run[key] != value for key, value in allowance["context"].items()):
            raise ValueError("search and reference contexts differ")
        groups.setdefault((run["method"], digest(run["trial"])), []).append(run)
    selection = None
    finished = sum(completed.values()) == len(initial) + len(plan)
    if require_complete and not finished:
        raise ValueError("incomplete search plan")
    # A development stage can end before any repeats have been announced.
    finalists = {name for (name, _), runs in groups.items() if len(runs) == 3}
    ready = finalists == set(METHODS) and all(len(runs) in (1, 3) for runs in groups.values())
    if finished and (require_complete or ready):
        selection = select(list(groups.values()), json.loads(REGISTRY.read_text()))
    return dict(selection=selection, allowance=allowance, charged_us=charged, completed=completed)


def audit(root):
    """Report the original 1M screen or the completed refinement."""
    with (root / "ledger.jsonl").open("rb") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if (root / "pending.json").exists():
            raise ValueError("unreconciled screening attempt")
        raw = ledger.read()
        records = [json.loads(line) for line in raw.splitlines()]
        if any("planned" in row for row in records):
            report = audit_search(root, raw, require_complete=False)
        else:
            report, _ = screen_results(root, records)
        return dict(ledger_sha256=hashlib.sha256(raw).hexdigest(), **report)


def screen_results(root, records):
    from scripts.compare_curves import MATCH, best_checkpoint, check_curve, replay_profile
    from scripts.profile_models import screening_trials
    from scripts.select_profiles import digest

    plans = {name: screening_trials(name) for name in METHODS}
    ranked = {name: [] for name in METHODS}
    context = None
    curves = {name: [] for name in METHODS}
    charged, completed = balances(records)
    for record in records:
        name, index, stem = record["method"], record["candidate"], record["stem"]
        if index >= len(plans[name]):
            raise ValueError(f"unknown candidate at {stem}")
        if record["returncode"]:
            continue
        run = verified_result(root, record)
        cohort = {key: run[key] for key in MATCH}
        if context is None:
            context = cohort
        if (
            cohort != context
            or run["dataset"] != "ml1m"
            or run["split_seed"] != 1103
            or run["seed"] != 1
            or run["candidate"] != index
            or run["trial"] != asdict(plans[name][index])
            or run["myfm"] != ("0.4.0" if name == "bayes" else None)
        ):
            raise ValueError(f"inconsistent screening result at {stem}")
        check_curve(run)
        curves[name].append(run)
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
    refinement = None
    if all(completed.values()):
        refinement = dict(
            context=context,
            screen_attempts=len(records),
            screen_sha256=digest(records),
            screen_complete={m: families[m]["complete"] for m in METHODS},
            screen_charged_us=charged,
            per_family_cpu_s=SEARCH_SECONDS,
        )
    return dict(context=context, families=families, refinement=refinement), [run for m in METHODS for run in curves[m]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHODS, "report", "next"))
    parser.add_argument("--root", type=Path, help="evidence directory for a planned fit")
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    if args.method == "next":
        if args.index is not None or not args.root:
            parser.error("next requires --root and no index")
        record = attempt(args.root)
        print(json.dumps(record))
        sys.exit(int(record["returncode"] != 0))
    if args.root:
        parser.error("--root requires next")
    root = Path("artifacts/benchmarks/scale-1m-screen")
    if args.method == "report":
        if args.index is not None:
            parser.error("report takes no index")
        print(json.dumps(audit(root), allow_nan=False, indent=2))
        sys.exit(0)
    if args.index is None:
        parser.error("specify a candidate index")
    record = attempt(root, args.method, args.index)
    print(json.dumps(record))
    sys.exit(int(record["returncode"] != 0))
