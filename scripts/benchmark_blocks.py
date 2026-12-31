"""Measure only one fixed-order native epoch. Exclude preparation and validation."""

import hashlib
import json
import os
import resource
import subprocess
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from scripts.check_blocks import fixed_order
from scripts.classic_study import fingerprint


def summarize(pairs):
    if len(pairs) != 12 or sum(pair["first"] == "direct" for pair in pairs[2:]) != 5:
        raise ValueError("expected two warmups and ten balanced pairs")
    ratios = np.array([p["blocked"]["wall_ns"] / p["direct"]["wall_ns"] for p in pairs[2:]])
    if not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError("invalid paired times")
    resamples = np.random.default_rng(619).choice(ratios, size=(30000, len(ratios)))
    bounds = np.quantile(np.median(resamples, axis=1), [0.025, 0.975])
    return dict(median=float(np.median(ratios)), interval=bounds.tolist())


def measure(initial, args):
    kernels = {"direct": _native.epoch, "blocked": _native.block_epoch}
    first = list(kernels)
    schedule = first + np.random.default_rng(619).permutation(first * 5).tolist()
    reference = {}
    pairs = []
    for start in schedule:
        pair = dict(first=start, load1=os.getloadavg()[0])
        for name in first if start == first[0] else reversed(first):
            model = deepcopy(initial)
            kernel = kernels[name]
            cpu = process_time_ns()
            wall = perf_counter_ns()
            kernel(model, *args)
            pair[name] = dict(wall_ns=perf_counter_ns() - wall, cpu_ns=process_time_ns() - cpu)
            model._check_parameters()
            digest = hashlib.sha256()
            for key in model._shapes():
                digest.update(getattr(model, key))
            if reference.setdefault(name, digest.hexdigest()) != digest.hexdigest():
                raise ValueError("nondeterministic epoch")
            del model
        pairs.append(pair)
    return dict(order=fingerprint(args[0]), hashes=reference, pairs=pairs, ratio=summarize(pairs))


def main():
    if len(os.sched_getaffinity(0)) != 1 or subprocess.check_output(["git", "status", "--porcelain"]):
        raise SystemExit("use one pinned CPU and a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for method, model, args, _ in fixed_order():
        result = measure(model, args)
        result.update(
            method=method,
            revision=revision,
            cpu=next(iter(os.sched_getaffinity(0))),
            extension=hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
            process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
