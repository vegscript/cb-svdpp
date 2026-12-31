"""One Linux CPU benchmark observation, with no test-set scoring."""

import argparse
import hashlib
import json
import resource
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from classic_study import Trial
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from recsys_lab.metrics import rmse
from recsys_lab.models import cb_svdpp


def benchmark(dataset, epochs):
    root = Path(cb_svdpp.__file__).resolve().parents[3]
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    profile = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())["cb"]
    trial = replace(Trial(**profile), epochs=epochs)
    manifest = next(Path("data/processed", dataset).glob("*_manifest.json"))
    start = perf_counter()
    cpu = process_time()
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    loaded = perf_counter()
    split = random_split_with_train_coverage(data, seed=1103)
    partitioned = perf_counter()
    model = trial.model(split.train, seed=1)
    induced = perf_counter()
    model.fit(split.train)
    fitted = perf_counter()
    train_scores = model.predict_dataset(split.train)
    valid_scores = model.predict_dataset(split.validation)
    valid_rmse = rmse(split.validation.ratings, valid_scores)
    finished = perf_counter()
    elapsed_cpu = process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    h = model.user_histories
    counts = h.counts.astype(np.int64)
    group_counts = np.diff(model.user_cluster_histories.indptr)
    digest = hashlib.sha256()
    for a in (
        split.train.row_indices,
        split.validation.row_indices,
        model.user_clusters,
        model.item_clusters,
        h.indptr,
        h.item_indices,
        h.norms,
        *(getattr(model, key) for key in model._shapes()),
        train_scores,
        valid_scores,
    ):
        digest.update(a)
    return dict(
        revision=revision,
        extension=hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest(),
        dataset=dataset,
        rows=len(split.train),
        items=int(counts @ counts),
        groups=int(counts @ group_counts),
        load=loaded - start,
        split=partitioned - loaded,
        induction=induced - partitioned,
        fit=fitted - induced,
        epochs=model.epoch_durations_seconds,
        inference=finished - fitted,
        wall=finished - start,
        cpu=elapsed_cpu,
        rss_kib=peak,
        validation_rmse=valid_rmse,
        digest=digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ml100k", "ml1m", "ml10m", "ml20m"])
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps(benchmark(args.dataset, args.epochs), allow_nan=False))
