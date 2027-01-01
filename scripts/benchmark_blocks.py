"""Run paired kernel measurements for SVD++, CB-SVD++ and Bayesian MF."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
from copy import copy, deepcopy
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from recsys_lab.metrics import rmse
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender
from recsys_lab.models.inference import build_user_context_cache, score_pairs
from scripts.check_blocks import fixed_order
from scripts.classic_study import BayesianTrial, design, fingerprint
from scripts.stream_bayes import score_draw
from scripts.study_inputs import REGISTRY, verify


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


def training_split(dataset):
    (manifest,) = Path("data/processed", dataset).glob("*_manifest.json")
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    if data.name != dataset:
        raise ValueError("dataset mismatch")
    seed = 1103 if dataset in ("ml100k", "ml1m") else 2909
    split = random_split_with_train_coverage(data, seed=seed)
    verify(data, split, seed, json.loads(REGISTRY.read_text()))
    return split, seed


def grouping(dataset):
    split, seed = training_split(dataset)
    train = split.train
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


def validation_kernel(dataset, *, scoring=False, workers=1):
    split, seed = training_split(dataset)
    train = split.train
    model = CBSVDppRecommender(
        CBSVDppConfig(latent_dim=96, seed=1, epochs=0, alpha=0.08, init_std=0.018),
        user_clusters=np.arange(train.n_users, dtype=np.int32) % 64,
        item_clusters=np.arange(train.n_items, dtype=np.int32) % 128,
        n_user_clusters=64,
        n_item_clusters=128,
    ).fit(train)

    if workers > 1:
        valid = split.validation
        users, items = valid.user_ids, valid.item_ids

        def cold(count):
            model.inference_threads = count
            return model.predict_many(users, items, clip=False)

        def prepare():
            model._user_context_cache = model._mixed_item_factors_cache = None
            return ()

        def hashes(_, scores):
            return [fingerprint(a) for a in (model._user_context_cache, model._mixed_item_factors_cache, scores)]

        result = paired({"serial": lambda: cold(1), "parallel": lambda: cold(workers)}, prepare, hashes)
        if result["hashes"]["serial"] != result["hashes"]["parallel"]:
            raise ValueError("parallel prediction mismatch")
        return dict(dataset=dataset, split_seed=seed, rows=len(valid), workers=workers, **result)

    if scoring:
        valid = split.validation
        args = (
            np.ascontiguousarray(valid.user_ids, dtype=np.int32),
            np.ascontiguousarray(valid.item_ids, dtype=np.int32),
            model.global_mean,
            model.user_bias,
            model.item_bias,
            model._ensure_user_context_cache(),
            model._ensure_mixed_item_factors_cache(),
        )
        kernels = {"numpy": score_pairs, "native": _native.score_pairs}
        result = paired(kernels, lambda: args, lambda _, scores: fingerprint(scores))
        if result["hashes"]["numpy"] != result["hashes"]["native"]:
            raise ValueError("prediction mismatch")
        return dict(dataset=dataset, split_seed=seed, rows=len(valid), **result)

    def reference():
        return build_user_context_cache(
            n_users=train.n_users, context_dim=96, build_user_context=model._compute_user_context
        )

    kernels = {"numpy": reference, "native": lambda: _native.contexts(model, model.user_factors)}
    result = paired(kernels, lambda: (), lambda _, rows: fingerprint(rows))
    if result["hashes"]["numpy"] != result["hashes"]["native"]:
        raise ValueError("context mismatch")
    predictions = model.predict_dataset(split.validation, clip=False)
    return dict(
        dataset=dataset, split_seed=seed, rows=len(split.validation), predictions=fingerprint(predictions), **result
    )


def sparse_design(dataset):
    from scipy.sparse import csr_matrix

    split, seed = training_split(dataset)

    def reference(data):
        idx = np.column_stack((data.user_ids, data.n_users + data.item_ids)).ravel()
        return csr_matrix(
            (np.ones(idx.size), idx, np.arange(0, idx.size + 1, 2)), shape=(len(data), data.n_users + data.n_items)
        )

    def checksum(_, matrix):
        return [fingerprint(a) for a in (matrix.data, matrix.indices, matrix.indptr)]

    kernels = {"numpy": reference, "native": design}
    # Each shallow copy starts without materialized ID selections and shares the same base arrays.
    result = paired(kernels, lambda: (copy(split.train),), checksum)
    if result["hashes"]["numpy"] != result["hashes"]["native"]:
        raise ValueError("training design mismatch")
    return dict(dataset=dataset, split_seed=seed, rows=len(split.train), **result)


def paired_scores(kernels, prepare, tolerance):
    reference = None
    max_error = 0.0

    def checksum(_, scores):
        nonlocal reference, max_error
        if reference is None:
            reference = scores.copy()
        if scores.shape != reference.shape or not np.isfinite(scores).all():
            raise ValueError("invalid raw scores")
        max_error = max(max_error, float(np.max(np.abs(scores - reference))))
        if max_error > tolerance:
            raise ValueError("raw score mismatch")
        return fingerprint(scores)

    result = paired(kernels, prepare, checksum)
    return dict(max_error=max_error, **result)


def draw_scoring(dataset):
    split, seed = training_split(dataset)
    train, valid = split.train, split.validation
    trial = BayesianTrial(iterations=1, retained=1)
    model = trial.model(1)
    start = process_time_ns()
    matrix = design(train)
    ready = process_time_ns()
    trial.fit(model, train, matrix)
    fitted = process_time_ns()
    del matrix
    (draw,) = model.predictor_.samples
    features = design(valid)
    users, items = valid.user_ids, valid.item_ids
    kernels = {
        "myfm": lambda: draw.predict_score(features, []),
        "native": lambda: score_draw(draw, users, items, train.n_users),
    }
    sparse, native = kernels["myfm"](), kernels["native"]()
    if sparse.shape != native.shape or sparse.shape != (len(valid),):
        raise ValueError("invalid draw length")
    raw_error = np.max(np.abs(sparse - native))
    for scores in (sparse, native):
        np.clip(scores, train.rating_min, train.rating_max, out=scores)
    clipped_error = np.max(np.abs(sparse - native))
    errors = [rmse(valid.ratings, x) for x in (sparse, native)]
    if not (raw_error <= 1e-12 and clipped_error <= 1e-12 and abs(errors[0] - errors[1]) <= 1e-12):
        raise ValueError("draw comparison failed")
    clipped = dict(myfm=fingerprint(sparse), native=fingerprint(native))
    del sparse, native
    result = paired_scores(kernels, tuple, 1e-12)
    return dict(
        dataset=dataset,
        split_seed=seed,
        rows=len(valid),
        rank=trial.rank,
        design_cpu_ns=ready - start,
        fit_cpu_ns=fitted - ready,
        clipped_hashes=clipped,
        clipped_error=float(clipped_error),
        validation_rmse=errors,
        **result,
    )


def identity_relations(train):
    from myfm import RelationBlock
    from scipy.sparse import eye

    return [
        RelationBlock(train.user_ids, eye(train.n_users, format="csr")),
        RelationBlock(train.item_ids, eye(train.n_items, format="csr")),
    ]


def fit_encoding(train, trial, blocks):
    model = trial.model(1)
    model.fit(
        None if blocks else design(train),
        train.ratings,
        X_rel=identity_relations(train) if blocks else [],
        n_iter=trial.iterations,
        n_kept_samples=1,
        grouping=[0] * train.n_users + [1] * train.n_items,
        callback=lambda *_: (False, None),
    )
    return model


def relation_blocks(dataset, *, sweeps=None):
    split, seed = training_split(dataset)
    valid = design(split.validation)
    if sweeps is None:
        sweeps = {"ml100k": 8, "ml1m": 1}[dataset]
    trial = BayesianTrial(iterations=sweeps, retained=1)

    def fit(train, blocks):
        return fit_encoding(train, trial, blocks).predict(valid)

    kernels = {"csr": lambda train: fit(train, False), "blocks": lambda train: fit(train, True)}
    result = paired_scores(kernels, lambda: (copy(split.train),), 1e-10)
    return dict(dataset=dataset, split_seed=seed, sweeps=sweeps, **result)


def retention(dataset):
    """Use only the registered dimensions. No MovieLens rows or quality estimates."""
    from importlib.metadata import version

    from recsys_lab.data.processed import RatingsData

    _, users, items = json.loads(REGISTRY.read_text())[dataset]["arrays"]["counts"]

    def synthetic(u, i):
        return RatingsData(
            user_ids=u,
            item_ids=i,
            ratings=(1 + np.arange(len(u)) % 5).astype(np.float32),
            n_users=users,
            n_items=items,
            name="synthetic",
            rating_min=1,
            rating_max=5,
            source_manifest_path=REGISTRY,
        )

    rows = np.arange(max(users, items), dtype=np.int32)
    train = synthetic(rows % users, rows % items)
    features = design(train)
    rng = np.random.default_rng(619)
    queries = design(synthetic(*(rng.integers(n, size=4096, dtype=np.int32) for n in (users, items))))
    trial = BayesianTrial()
    model = trial.model(1)
    burn = trial.iterations - trial.retained
    total = np.zeros(queries.shape[0])
    peaks = {}
    seen = 0

    def peak(label):
        peaks[label] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    def observe(index, draw, hyper, history):
        nonlocal seen
        if index != seen:
            raise ValueError("unexpected draw order")
        seen += 1
        if seen == burn:
            peak("burn")
        if seen > burn:
            total[:] += draw.predict_score(queries, [])
        if seen == trial.iterations:
            peak("last")
        return False, None

    trial.fit(model, train, features, callback=observe)
    peak("fit")
    if seen != trial.iterations:
        raise ValueError("incomplete chain")
    raw = model.predict(queries)
    repeat = model.predict(queries)
    peak("predict")
    error = float(np.max(np.abs(raw - total / trial.retained)))
    if not np.isfinite(error) or error > 1e-12 or not np.array_equal(raw, repeat):
        raise ValueError("inconsistent stored prediction")
    return dict(
        synthetic_width=dataset,
        users=users,
        items=items,
        train_rows=len(rows),
        queries=len(raw),
        myfm=version("myfm"),
        sweeps=seen,
        retained=trial.retained,
        rank=trial.rank,
        payload_bytes=8 * trial.retained * (1 + (users + items) * (1 + trial.rank)),
        peak_kib=peaks,
        max_error=error,
        prediction_hash=fingerprint(raw),
    )


def main():
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise SystemExit("use a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("--grouping", "--contexts", "--scoring", "--design", "--parallel"):
        modes.add_argument(flag, choices=["ml1m", "ml20m", "ml32m"])
    modes.add_argument("--draw", choices=["ml100k", "ml1m", "ml20m", "ml32m"])
    modes.add_argument("--retention", choices=["ml20m", "ml32m"], help="synthetic stored-draw capacity check")
    modes.add_argument("--relations", choices=["ml100k", "ml1m"])
    parser.add_argument("--sweeps", type=int, choices=[1, 8], help="override sweep count for --relations")
    options = parser.parse_args()
    if options.sweeps is not None and not options.relations:
        parser.error("--sweeps requires --relations")
    cpus = sorted(os.sched_getaffinity(0))
    if options.parallel:
        if not 2 <= len(cpus) <= 20:
            parser.error("pin two to twenty CPUs for the parallel comparison")
        results = [("parallel", validation_kernel(options.parallel, workers=len(cpus)))]
    elif len(cpus) != 1:
        parser.error("pin one CPU for serial measurements")
    elif options.retention:
        results = [("retention", retention(options.retention))]
    elif options.draw:
        results = [("draw", draw_scoring(options.draw))]
    elif options.relations:
        results = [("relations", relation_blocks(options.relations, sweeps=options.sweeps))]
    elif options.grouping:
        results = [("grouping", grouping(options.grouping))]
    elif options.design:
        results = [("design", sparse_design(options.design))]
    elif options.contexts or options.scoring:
        mode = "scoring" if options.scoring else "contexts"
        results = [(mode, validation_kernel(options.scoring or options.contexts, scoring=bool(options.scoring)))]
    else:
        results = ((method, measure(model, args)) for method, model, args, _ in fixed_order())
    for method, result in results:
        result.update(
            method=method,
            revision=revision,
            cpu=cpus[0] if len(cpus) == 1 else cpus,
            extension=hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
            process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
