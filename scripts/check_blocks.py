"""Check fixed-order SGD on a 100K epoch or the longest 32M training block."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from recsys_lab.metrics import rmse
from scripts.classic_study import Trial, fingerprint


def fixed_order():
    (manifest,) = Path("data/processed/ml100k").glob("*_manifest.json")
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    split = random_split_with_train_coverage(data, seed=1103)
    train, valid = split.train, split.validation
    order = train.training_row_indices()
    np.random.default_rng([1, 2]).shuffle(order)
    order = order[np.argsort(train.base_user_ids[order], kind="stable")]
    args = order, train.base_user_ids, train.base_item_ids, train.base_ratings
    profiles = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    for method in ("svd", "cb"):
        model = Trial(**{**profiles[method], "epochs": 0}).model(train, seed=1).fit(train)
        yield method, model, args, valid


def longest_block():
    """Isolate a single long user run with deterministic cluster assignments."""
    from dataclasses import replace

    from recsys_lab.models.cb_svdpp import CBSVDppRecommender
    from scripts.study_inputs import REGISTRY, verify

    (manifest,) = Path("data/processed/ml32m").glob("*_manifest.json")
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    split = random_split_with_train_coverage(data, seed=2909)
    verify(data, split, 2909, json.loads(REGISTRY.read_text()))
    train, valid = split.train, split.validation
    u = np.bincount(train.user_ids).argmax()
    order = train.training_row_indices()
    np.random.default_rng([1, 2]).shuffle(order)
    order = order[data.user_ids[order] == u]
    valid = valid.subset(np.flatnonzero(valid.user_ids == u), name="validation")
    if len(order) != 26925 or not len(valid):
        raise ValueError("unexpected stress block")
    block = data.subset(order, name="training")
    args = order, data.user_ids, data.item_ids, data.ratings
    profiles = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    for method in ("svd", "cb"):
        trial = Trial(**{**profiles[method], "epochs": 0})
        base = replace(trial, alpha=0).model(block, seed=1)
        if trial.alpha:
            base = CBSVDppRecommender(
                replace(base.config, alpha=trial.alpha),
                user_clusters=np.arange(data.n_users) % trial.users,
                item_clusters=np.arange(data.n_items) % trial.items,
                n_user_clusters=trial.users,
                n_item_clusters=trial.items,
            )
        yield method, base.fit(block), args, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longest", action="store_true", help="use the longest 32M training block")
    cases = longest_block() if parser.parse_args().longest else fixed_order()
    for method, direct, args, valid in cases:
        blocked = deepcopy(direct)
        _native.epoch(direct, *args)
        _native.block_epoch(blocked, *args)
        direct._check_parameters()
        blocked._check_parameters()
        errors = {key: float(np.max(np.abs(getattr(direct, key) - getattr(blocked, key)))) for key in direct._shapes()}
        raw = [m.predict_dataset(valid, clip=False) for m in (direct, blocked)]
        max_error = float(np.max(np.abs(raw[0] - raw[1])))
        scores = [rmse(valid.ratings, np.clip(s, direct.rating_min, direct.rating_max)) for s in raw]
        delta = abs(scores[0] - scores[1])
        print(
            json.dumps(
                dict(
                    method=method,
                    order=fingerprint(args[0]),
                    rows=len(args[0]),
                    validation_rows=len(valid),
                    parameters=errors,
                    max_raw=max_error,
                    rmse=scores,
                    delta=delta,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        if not (max_error < 0.001 and delta < 0.00001):
            raise ValueError(f"{method} failed the fixed-order acceptance criteria")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
