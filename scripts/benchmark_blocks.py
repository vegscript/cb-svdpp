"""Measure one fixed-order native epoch or the stable grouping step in isolation."""

import argparse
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
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from scripts.check_blocks import fixed_order
from scripts.classic_study import fingerprint


def summarize(pairs, baseline="direct", candidate="blocked"):
    if len(pairs) != 12 or sum(pair["first"] == baseline for pair in pairs[2:]) != 5:
        raise ValueError("expected two warmups and ten balanced pairs")
    ratios = np.array([p[candidate]["wall_ns"] / p[baseline]["wall_ns"] for p in pairs[2:]])
    if not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError("invalid paired times")
    resamples = np.random.default_rng(619).choice(ratios, size=(30000, len(ratios)))
    bounds = np.quantile(np.median(resamples, axis=1), [0.025, 0.975])
    return dict(median=float(np.median(ratios)), interval=bounds.tolist())


def paired(kernels, prepare, checksum):
    first = list(kernels)
    schedule = first + np.random.default_rng(619).permutation(first * 5).tolist()
    reference = {}
    pairs = []
    for start in schedule:
        pair = dict(first=start, load1=os.getloadavg()[0])
        for name in first if start == first[0] else reversed(first):
            inputs = prepare()
            kernel = kernels[name]
            cpu = process_time_ns()
            wall = perf_counter_ns()
            output = kernel(*inputs)
            pair[name] = dict(wall_ns=perf_counter_ns() - wall, cpu_ns=process_time_ns() - cpu)
            digest = checksum(inputs, output)
            if reference.setdefault(name, digest) != digest:
                raise ValueError("nondeterministic output")
            del inputs, output
        pairs.append(pair)
    return dict(hashes=reference, pairs=pairs, ratio=summarize(pairs, *first))


def measure(initial, args):
    def checksum(inputs, output):
        model = inputs[0]
        model._check_parameters()
        digest = hashlib.sha256()
        for key in model._shapes():
            digest.update(getattr(model, key))
        return digest.hexdigest()

    kernels = {"direct": _native.epoch, "blocked": _native.block_epoch}
    return dict(order=fingerprint(args[0]), **paired(kernels, lambda: (deepcopy(initial), *args), checksum))


def grouping(dataset):
    (manifest,) = Path("data/processed", dataset).glob("*_manifest.json")
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    if data.name != dataset:
        raise ValueError("dataset mismatch")
    seed = 1103 if dataset == "ml1m" else 2909
    train = random_split_with_train_coverage(data, seed=seed).train
    order = train.training_row_indices()
    np.random.default_rng([1, 2]).shuffle(order)
    priority = np.random.default_rng([1, 3, 0]).permutation(train.n_users)
    args = order, train.base_user_ids, priority

    def stable(rows, users, keys):
        return rows[np.argsort(keys[users[rows]], kind="stable")]

    result = paired({"numpy": stable, "native": _native.group_order}, lambda: args, lambda _, rows: fingerprint(rows))
    if result["hashes"]["numpy"] != result["hashes"]["native"]:
        raise ValueError("grouped row mismatch")
    return dict(dataset=dataset, split_seed=seed, rows=len(order), order=fingerprint(order), **result)


def main():
    if len(os.sched_getaffinity(0)) != 1 or subprocess.check_output(["git", "status", "--porcelain"]):
        raise SystemExit("use one pinned CPU and a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouping", choices=["ml1m", "ml20m", "ml32m"])
    dataset = parser.parse_args().grouping
    results = (
        [("grouping", grouping(dataset))]
        if dataset
        else ((method, measure(model, args)) for method, model, args, _ in fixed_order())
    )
    for method, result in results:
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
