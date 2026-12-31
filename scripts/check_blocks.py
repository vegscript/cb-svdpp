"""One fixed-order MovieLens 100K epoch, without test scoring or model selection."""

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


def main():
    for method, direct, args, valid in fixed_order():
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
                    parameters=errors,
                    max_raw=max_error,
                    rmse=scores,
                    delta=delta,
                ),
                allow_nan=False,
            )
        )
        if not (max_error < 0.001 and delta < 0.00001):
            raise ValueError(f"{method} failed the fixed-order acceptance criteria")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
