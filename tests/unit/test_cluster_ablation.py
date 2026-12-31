"""Separate the effect of cluster assignments from the order of SGD updates."""

from pathlib import Path

import numpy as np
from pytest import MonkeyPatch

from recsys_lab.data.processed import RatingsData
from recsys_lab.models import cb_svdpp
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender


def test_cluster_count_with_matched_training_order(monkeypatch: MonkeyPatch) -> None:
    data = RatingsData(
        user_ids=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int32),
        item_ids=np.array([0, 1, 2, 0, 1, 3, 1, 2, 3], dtype=np.int32),
        ratings=np.array([5, 4, 1, 4, 5, 2, 1, 2, 5], dtype=np.float32),
        n_users=3,
        n_items=4,
        name="toy",
        rating_min=1,
        rating_max=5,
        source_manifest_path=Path("toy_manifest.json"),
    )
    kernel = cb_svdpp.train_cb_svdpp_epoch_numba
    orders: list[np.ndarray] = []

    def fit(k: int, alpha: float, *, replay: bool = False) -> np.ndarray:
        # Keep initialization and updates intact. Only substitute the row order
        # at the kernel boundary when replaying the two-cluster run.
        seen: list[np.ndarray] = []

        def train(order: np.ndarray, *args: object) -> None:
            rows = orders[len(seen)] if replay else order
            seen.append(rows.copy())
            kernel(rows.copy(), *args)

        monkeypatch.setattr(cb_svdpp, "train_cb_svdpp_epoch_numba", train)
        model = CBSVDppRecommender(
            CBSVDppConfig(latent_dim=32, epochs=2, seed=1, alpha=alpha),
            user_clusters=np.arange(data.n_users) % k,
            item_clusters=np.arange(data.n_items) % k,
            n_user_clusters=k,
            n_item_clusters=k,
        )
        model.fit(data)
        assert len(seen) == model.config.epochs
        if not orders:
            orders.extend(seen)
        return model.predict_dataset(data, clip=False)

    reference = fit(2, 0.0)
    independent = fit(3, 0.0)
    matched = fit(3, 0.0, replay=True)
    np.testing.assert_array_equal(reference, matched)

    # Positive control: the same assignments matter when clusters have weight.
    active = fit(2, 0.05, replay=True)
    active_other = fit(3, 0.05, replay=True)
    assert not np.allclose(active, active_other)
    for label, delta in (
        ("alpha=0, default order", independent - reference),
        ("alpha=0, matched order", matched - reference),
        ("alpha=0.05, matched order", active_other - active),
    ):
        print(f"{label}: max absolute prediction difference = {np.max(np.abs(delta)):.8f}")
