"""Validation-only control for parameter sharing at a common initial prediction."""

import argparse
import csv
import json
import sys
from copy import deepcopy
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.data.histories import UserClusterCountIndex
from recsys_lab.metrics import rmse
from recsys_lab.models.cb_svdpp import CBSVDppRecommender
from scripts.benchmark_blocks import training_split
from scripts.classic_study import Trial
from scripts.cluster_control import permute


def effects(r00, r01, r10, r11):
    """Average the two possible orders of enabling the shared updates."""
    user = ((r10 - r00) + (r11 - r01)) / 2
    item = ((r01 - r00) + (r11 - r10)) / 2
    interaction = (r11 - r01) - (r10 - r00)
    if abs(r11 - r00 - user - item) > 1e-14:
        raise ValueError("inconsistent sharing contrast")
    return user, item, interaction


def split_effects(*scores):
    """Split the original item effect without changing the user contribution."""
    off, on = scores[:4], scores[4:]
    user, joint, _ = effects(off[0], off[-1], on[0], on[-1])
    q, y, _ = np.mean([effects(*off), effects(*on)], axis=0)
    if abs(q + y - joint) > 1e-14:
        raise ValueError("inconsistent item contrast")
    return user, q, y


def copies(initial, share_users, share_items, share_implicit):
    model = deepcopy(initial)
    if not share_users:
        model.user_cluster_factors = model.user_cluster_factors[model.user_clusters]
        model.n_user_clusters = len(model.user_clusters)
        model.user_clusters = np.arange(model.n_user_clusters, dtype=np.int32)
    if not (share_items and share_implicit):
        labels = model.item_clusters

        # The two maps are consumed independently by the diagnostic kernel.
        # Keep equal table heights without adding any reachable shared rows.
        def rows(table, shared):
            if shared:
                return np.pad(table, ((0, len(labels) - len(table)), (0, 0)))
            return table[labels]

        model.n_item_clusters = len(labels)
        model.item_cluster_factors = rows(model.item_cluster_factors, share_items)
        model.implicit_cluster_factors = rows(model.implicit_cluster_factors, share_implicit)
        if not share_items:
            model.item_clusters = np.arange(len(labels), dtype=np.int32)
        if not share_implicit:
            h = model.user_histories
            model.user_cluster_histories = UserClusterCountIndex(h.indptr, h.item_indices, np.ones_like(h.item_indices))
    model._user_context_cache = model._mixed_item_factors_cache = None
    return model


def replay(initial, train, valid, epochs, *, separate=False):
    models = [copies(initial, u, q, y) for u, q, y in product((False, True), repeat=3) if separate or q == y]
    raw = np.array([m.predict_dataset(valid, clip=False) for m in models])
    if not np.isfinite(raw).all() or np.max(np.abs(raw - raw[-1])) > 1e-12:
        raise ValueError("unmatched initial predictions")
    order = train.training_row_indices()
    seed = initial.config.seed
    shuffle = np.random.default_rng([seed, 2])
    for epoch in range(epochs):
        shuffle.shuffle(order)
        priority = np.random.default_rng([seed, 3, epoch]).permutation(train.n_users)
        grouped = order[np.argsort(priority[train.base_user_ids[order]], kind="stable")]
        scores = []
        for model in models:
            _native.block_epoch(model, grouped, train.base_user_ids, train.base_item_ids, train.base_ratings, epoch)
            model._check_parameters()
            model._user_context_cache = model._mixed_item_factors_cache = None
            scores.append(rmse(valid.ratings, model.predict_dataset(valid)))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite validation error")
        yield scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate-items", action="store_true", help="split explicit and implicit item updates")
    separate = parser.parse_args().separate_items
    split, _ = training_split("ml100k")
    config = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())["cb"]
    trial = Trial(**config, sgd_order="user")
    with Path("docs/cluster-control-100k.csv").open() as f:
        expected = {(int(r["seed"]), int(r["epoch"])): r for r in csv.DictReader(f)}
    output = csv.writer(sys.stdout, lineterminator="\n")
    width = 3 if separate else 2
    cells = [f"r{i:0{width}b}" for i in range(2**width)]
    output.writerow(["seed", "assignment", "epoch", *cells, "user", "item", "implicit" if separate else "interaction"])
    decompose = split_effects if separate else effects
    for seed in (1, 3, 7):
        template = replace(trial, epochs=0).model(split.train, seed)
        labels = template.user_clusters, template.item_clusters
        for rep in range(-1, 3):
            name = "learned" if rep == -1 else f"permutation_{rep}"
            users, items = labels if rep == -1 else permute(labels, seed, rep)
            initial = CBSVDppRecommender(
                template.config,
                user_clusters=users,
                item_clusters=items,
                n_user_clusters=trial.users,
                n_item_clusters=trial.items,
            ).fit(split.train)
            for epoch, scores in enumerate(
                replay(initial, split.train, split.validation, trial.epochs, separate=separate), 1
            ):
                if scores[-1] != float(expected[seed, epoch][name]):
                    raise ValueError("shared replay differs from the original trajectory")
                output.writerow([seed, name, epoch, *scores, *decompose(*scores)])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
