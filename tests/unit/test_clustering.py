from pathlib import Path

import numpy as np
import pytest

from recsys_lab.clustering import induce_train_only_clusters
from recsys_lab.data.histories import build_user_cluster_count_index, build_user_history_index
from recsys_lab.data.processed import RatingsData
from recsys_lab.models.biased_mf import BiasedMFConfig


def _toy_data() -> RatingsData:
    return RatingsData(
        user_ids=np.asarray([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32),
        item_ids=np.asarray([0, 1, 1, 2, 2, 3, 0, 3], dtype=np.int32),
        ratings=np.asarray([5.0, 4.5, 4.0, 3.5, 2.5, 2.0, 1.5, 1.0], dtype=np.float32),
        n_users=4,
        n_items=4,
        name="toy",
        rating_min=1.0,
        rating_max=5.0,
        source_manifest_path=Path("toy_manifest.json"),
    )


def test_build_user_cluster_count_index_aggregates_duplicate_clusters() -> None:
    data = _toy_data()
    history_index = build_user_history_index(data, dtype="float32")
    item_clusters = np.asarray([0, 0, 1, 1], dtype=np.int32)

    cluster_history = build_user_cluster_count_index(
        history_index,
        item_clusters,
        n_clusters=2,
    )

    assert cluster_history.clusters_for_user(0).tolist() == [0]
    assert cluster_history.counts_for_user(0).tolist() == [2]
    assert cluster_history.clusters_for_user(1).tolist() == [0, 1]
    assert cluster_history.counts_for_user(1).tolist() == [1, 1]


def test_induce_train_only_clusters_builds_dense_r_star() -> None:
    data = _toy_data()
    artifacts = induce_train_only_clusters(
        data,
        induction_config=BiasedMFConfig(
            latent_dim=4,
            epochs=8,
            learning_rate=0.02,
            lambda_b=0.01,
            lambda_p=0.01,
            lambda_q=0.01,
            seed=7,
            init_std=0.05,
            dtype="float32",
        ),
        n_user_clusters=2,
        n_item_clusters=2,
        algorithm="kmeans",
        kmeans_n_init=5,
    )

    assert artifacts.user_clusters.shape == (data.n_users,)
    assert artifacts.item_clusters.shape == (data.n_items,)
    assert artifacts.r_star_means.shape == (2, 2)
    assert artifacts.r_star_counts.shape == (2, 2)
    assert int(artifacts.r_star_counts.sum()) == len(data)


def test_native_cluster_histories_match_distinct_item_counts():
    from collections import Counter

    from recsys_lab import _native

    rng = np.random.default_rng(413)
    for n_users, n_items, n_clusters in [(8, 33, 1), (21, 503, 128), (12, 55, 2**31)]:
        users = rng.integers(0, n_users - 1, 2000, dtype=np.int32)
        items = rng.integers(0, n_items, len(users), dtype=np.int32)
        labels = rng.integers(0, n_clusters, n_items, dtype=np.int64)
        labels[-1] = n_clusters - 1
        data = RatingsData(
            user_ids=users,
            item_ids=items,
            ratings=np.ones(len(users)),
            n_users=n_users,
            n_items=n_items,
            name="repeats",
            rating_min=1,
            rating_max=5,
            source_manifest_path=Path("fixture.json"),
        )
        history = build_user_history_index(data)
        result = build_user_cluster_count_index(history, labels, n_clusters=n_clusters)
        assert result.indptr.dtype == np.int64
        assert result.cluster_ids.dtype == result.counts.dtype == np.int32
        assert result.indptr[0] == 0 and result.indptr[-1] == len(result.counts)
        for u in range(n_users):
            expected = Counter(labels[i] for i in set(items[users == u]))
            assert result.clusters_for_user(u).tolist() == sorted(expected)
            assert result.counts_for_user(u).tolist() == [expected[c] for c in sorted(expected)]
            assert result.counts_for_user(u).sum() == history.counts[u]

    empty = np.array([], np.int32)
    ptr, ids, counts = _native.cluster_counts(np.zeros(4, np.int64), empty, empty, 0)
    np.testing.assert_array_equal(ptr, np.zeros(4, np.int64))
    assert ids.size == counts.size == 0


def test_reject_invalid_cluster_histories_before_indexing():
    from dataclasses import replace

    from recsys_lab import _native

    history = build_user_history_index(_toy_data())
    with pytest.raises(ValueError, match="offsets"):
        build_user_cluster_count_index(
            replace(history, indptr=history.indptr.astype(float)), np.array([0, 0, 1, 1]), n_clusters=2
        )
    for bad in (-1, 2, 2**32):
        with pytest.raises(ValueError, match="ID outside"):
            build_user_cluster_count_index(history, np.array([0, 0, 1, bad]), n_clusters=2)
    for ptr, item, label in [([0, 2, 1], 0, 0), ([0, 1], -1, 0), ([0, 1], 1, 0), ([0, 1], 0, 1)]:
        with pytest.raises(ValueError):
            _native.cluster_counts(np.array(ptr, np.int64), np.array([item], np.int32), np.array([label], np.int32), 1)


@pytest.mark.parametrize("seed", [3, 7])
def test_study_skips_induction_diagnostics_without_changing_training(monkeypatch, seed):
    from recsys_lab.clustering import latent_kmeans
    from recsys_lab.models.cb_svdpp import CBSVDppRecommender
    from scripts.classic_study import Trial

    data = _toy_data()
    rows = np.array([4, 3, 0, 2, 4, 1, 5])  # Repeated pair, cold user.
    validation = data.subset(np.array([6, 7]), name="validation")
    full = induce_train_only_clusters(
        data.subset(rows, name="full"),
        induction_config=BiasedMFConfig(
            latent_dim=4,
            epochs=2,
            seed=seed,
            learning_rate=0.0075,
            lambda_b=0.025,
            lambda_p=0.025,
            lambda_q=0.025,
            training_backend="numba",
        ),
        n_user_clusters=2,
        n_item_clusters=3,
        algorithm="kmeans",
        kmeans_n_init=1,
    )

    def unexpected(*args, **kwargs):
        pytest.fail("unnecessary per-rating diagnostics")

    monkeypatch.setattr(latent_kmeans.BiasedMFRecommender, "predict_dataset", unexpected)
    monkeypatch.setattr(latent_kmeans, "_compute_r_star", unexpected)
    train = data.subset(rows, name="train")
    trial = Trial(
        users=2,
        items=3,
        induction_rank=4,
        induction_epochs=2,
        restarts=1,
        epochs=2,
        sgd_order="user",
        rank=8,
        alpha=0.08,
    )
    model = trial.model(train, seed)
    assert train._materialized_user_ids is train._materialized_item_ids is train._materialized_ratings is None
    reference = CBSVDppRecommender(
        model.config,
        user_clusters=full.user_clusters,
        item_clusters=full.item_clusters,
        n_user_clusters=2,
        n_item_clusters=3,
    )
    for fit in (model, reference):
        fit.fit(train, validation=validation)
    for name in ("user_clusters", "item_clusters", *model._shapes()):
        assert getattr(model, name).tobytes() == getattr(reference, name).tobytes()
    assert (
        model.predict_dataset(validation, clip=False).tobytes()
        == reference.predict_dataset(validation, clip=False).tobytes()
    )
