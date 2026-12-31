"""Separate the effect of cluster assignments from the order of SGD updates."""

from pathlib import Path

import numpy as np

from recsys_lab.data.processed import RatingsData
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender


def test_cluster_count_with_matched_training_order() -> None:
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
    def fit(k: int, alpha: float, *, legacy: bool = False) -> np.ndarray:
        model = CBSVDppRecommender(
            CBSVDppConfig(latent_dim=32, epochs=2, seed=1, alpha=alpha, legacy_rng=legacy),
            user_clusters=np.arange(data.n_users) % k,
            item_clusters=np.arange(data.n_items) % k,
            n_user_clusters=k,
            n_item_clusters=k,
        )
        return model.fit(data).predict_dataset(data, clip=False)

    # Reproduce the old coupling without patching the training kernel.
    independent = fit(3, 0, legacy=True) - fit(2, 0, legacy=True)
    matched = fit(3, 0) - fit(2, 0)
    active = fit(3, 0.05) - fit(2, 0.05)
    assert np.max(np.abs(independent)) > 1e-4
    np.testing.assert_array_equal(matched, 0)
    assert np.max(np.abs(active)) > 1e-4
    for label, delta in (
        ("alpha=0, legacy order", independent),
        ("alpha=0, matched order", matched),
        ("alpha=0.05, matched order", active),
    ):
        print(f"{label}: max absolute prediction difference = {np.max(np.abs(delta)):.8f}")
