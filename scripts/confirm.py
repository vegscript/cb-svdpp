"""Replay a committed selection on one registered split and fresh training seed."""

import argparse
import fcntl
import hashlib
import json
import os
import resource
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from scripts.classic_study import BayesianTrial, Trial, fingerprint
from scripts.screen import balances, planned_runs, search_inputs, verified_result
from scripts.select_profiles import digest, select
from scripts.stream_bayes import posterior_mean
from scripts.study_inputs import REGISTRY, verify

SEEDS = (101, 127, 149, 173, 197)
SPLITS = (2909, 4153)


def audit_search(root, ledger):
    """Build the candidate list in first-success order, charging every attempt."""
    allowance, plan = search_inputs(root)
    records = [json.loads(line) for line in ledger.splitlines()]
    charged, completed = balances(records, int(allowance["per_family_cpu_s"] * 1_000_000))
    groups = {}
    for record, spec in planned_runs(records, allowance, plan):
        run = verified_result(root, record)
        if spec != {key: run[key] for key in ("method", "trial", "seed")}:
            raise ValueError("result differs from planned fit")
        if any(run[key] != value for key, value in allowance["context"].items()):
            raise ValueError("search and reference contexts differ")
        groups.setdefault((run["method"], digest(run["trial"])), []).append(run)
    if sum(completed.values()) != len(plan):
        raise ValueError("incomplete search plan")
    selection = select(list(groups.values()), json.loads(REGISTRY.read_text()))
    return dict(selection=selection, allowance=allowance, charged_us=charged, completed=completed)


def proposal(root):
    with (root / "ledger.jsonl").open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        ledger = stream.read()
        if not ledger.strip() or (root / "pending.json").exists():
            raise ValueError("missing or unreconciled search ledger")
        search = audit_search(root, ledger)
    return dict(**search, ledger_sha256=hashlib.sha256(ledger).hexdigest(), seeds=list(SEEDS), splits=list(SPLITS))


def committed_selection(dataset, root):
    """Check Git and validation evidence before opening the rating files."""
    path = f"configs/experiments/scale-{dataset}-confirmation.json"
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("confirmation requires a clean checkout")
    frozen = json.loads(subprocess.check_output(["git", "show", f"HEAD:{path}"]))
    if frozen != proposal(root):
        raise ValueError("confirmation differs from committed evidence")
    if frozen["selection"]["context"]["dataset"] != dataset:
        raise ValueError("confirmation dataset mismatch")
    revision = frozen["selection"]["context"]["revision"]
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], check=True)
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            revision,
            "HEAD",
            "--",
            "src",
            "native",
            "scripts",
            "pyproject.toml",
            "uv.lock",
            "CMakeLists.txt",
        ],
        check=True,
    )
    return frozen


def load_split(dataset, split_seed, frozen):
    registry = json.loads(REGISTRY.read_text())
    if digest(registry[dataset]) != frozen["selection"]["release_sha256"]:
        raise ValueError("confirmation release mismatch")
    (manifest,) = Path("data/processed", dataset).glob("*_manifest.json")
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    if data.name != dataset:
        raise ValueError("dataset mismatch")
    split = random_split_with_train_coverage(data, seed=split_seed)
    verify(data, split, split_seed, registry)
    return split


def check_environment(frozen):
    selection = frozen["selection"]
    context = selection["context"]
    if (
        context["split_seed"] != SPLITS[0]
        or os.sched_getaffinity(0) != {context["cpu"]}
        or context["extension"] != fingerprint(np.fromfile(_native.__file__, dtype=np.uint8))
        or selection["myfm"] != version("myfm")
    ):
        raise ValueError("confirmation environment mismatch")


def evaluate(profile, train, target, seed):
    """Train without validation and clip only the final raw predictor."""
    spec = profile["trial"]
    if profile["method"] == "bayes":
        raw = posterior_mean(BayesianTrial(**spec), train, target, seed)
    else:
        model = Trial(**spec).model(train, seed).fit(train)
        raw = model.predict_dataset(target, clip=False)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite confirmation prediction")
    pred = np.clip(raw, train.rating_min, train.rating_max)
    errors = pred.astype(np.float64, copy=False) - target.ratings
    return error_metrics(errors), errors


def error_metrics(errors):
    absolute = np.abs(errors)
    return dict(
        rmse=float(np.sqrt(np.mean(errors**2))),
        mae=float(absolute.mean()),
        residual_mean=float(errors.mean()),
        abs_error_p95=float(np.percentile(absolute, 95)),
        over_two=float(np.mean(absolute > 2)),
    )


def run(args):
    if args.seed not in SEEDS or args.split not in SPLITS:
        raise ValueError("unexpected confirmation seed or split")
    frozen = committed_selection(args.dataset, args.root)
    profiles = frozen["selection"]["profiles"]
    if not 0 <= args.profile < len(profiles):
        raise ValueError("unknown replay profile")
    profile = profiles[args.profile]
    check_environment(frozen)
    split = load_split(args.dataset, args.split, frozen)
    out = args.root / "confirmation" / str(args.split) / str(args.profile) / str(args.seed)
    out.mkdir(parents=True, exist_ok=False)
    start, cpu = perf_counter(), process_time()
    metrics, errors = evaluate(profile, split.train, split.test, args.seed)
    report = dict(
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        freeze_sha256=digest(frozen),
        profile=args.profile,
        seed=args.seed,
        split=args.split,
        test=[len(split.test), fingerprint(split.test.row_indices)],
        errors_sha256=fingerprint(errors),
        metrics=metrics,
    )
    np.save(out / "errors.npy", errors, allow_pickle=False)
    tmp = out / "result.tmp"
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2))
    tmp.replace(out / "result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ml20m", "ml32m"])
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=int, choices=SPLITS)
    parser.add_argument("profile", type=int)
    parser.add_argument("seed", type=int, choices=SEEDS)
    with threadpool_limits(limits=1):
        run(parser.parse_args())
