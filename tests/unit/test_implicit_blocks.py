"""Fixed-order checks against direct SGD and a separate per-rating gradient."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from recsys_lab import _native
from recsys_lab.data.processed import RatingsData
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender
from tests.support.cb_reference import reference_epoch


def fixture_model(alpha, dtype, rank, penalty):
    # User 0 has multiplicities 3 and 1, despite rating item 0 twice.
    # User 1 modifies shared rows before user 0 returns. User 2 is cold.
    data = RatingsData(
        user_ids=np.array([0, 0, 0, 0, 1, 1, 1, 0], np.int32),
        item_ids=np.array([0, 1, 2, 3, 0, 4, 3, 0], np.int32),
        ratings=np.array([2, 5, 1, 3, 2, 5, 1, 4], dtype=dtype),
        n_users=3,
        n_items=6,
        name="shared",
        rating_min=1,
        rating_max=5,
        source_manifest_path=Path("fixture.json"),
    )
    model = CBSVDppRecommender(
        CBSVDppConfig(
            latent_dim=rank,
            epochs=0,
            seed=3,
            alpha=alpha,
            dtype=dtype,
            learning_rate=0.01,
            lambda_y=0.0005,
            lambda_yC=penalty,
        ),
        user_clusters=np.array([0, 0, 1]),
        item_clusters=np.array([0, 0, 0, 1, 1, 2]),
        n_user_clusters=2,
        n_item_clusters=3,
    )
    return model.fit(data), data


@pytest.mark.parametrize("alpha", [0.0, 0.08, 1.0])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("rank, penalty", [(7, 0.03), (96, 100.0)])  # Includes zero shrinkage factor.
def test_block_epoch(alpha, dtype, rank, penalty):
    initial, data = fixture_model(alpha, dtype, rank, penalty)
    args = data.training_row_indices(), data.user_ids, data.item_ids, data.ratings
    actual = deepcopy(initial)
    _native.block_epoch(actual, *args)
    actual._check_parameters()
    atol, rtol = (2e-6, 2e-5) if dtype == "float32" else (2e-12, 2e-12)
    for kernel in [_native.epoch, reference_epoch] if dtype == "float64" else [_native.epoch]:
        expected = deepcopy(initial)
        kernel(expected, *args)
        for name in actual._shapes():
            np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), atol=atol, rtol=rtol)
        np.testing.assert_allclose(
            actual.predict_dataset(data, clip=False), expected.predict_dataset(data, clip=False), atol=atol, rtol=rtol
        )


def test_block_lookahead_checks_bounds():
    model, data = fixture_model(0.08, "float64", 7, 0.03)
    args = data.user_ids, data.item_ids, data.ratings
    initial = deepcopy(model)
    _native.block_epoch(model, np.empty(0, np.int64), *args)
    for name in model._shapes():
        np.testing.assert_array_equal(getattr(model, name), getattr(initial, name))
    for bad in (-1, len(data)):
        with pytest.raises(ValueError, match="rating index"):
            _native.block_epoch(model, np.array([0, bad], np.int64), *args)


def test_grouped_order_preserves_shared_rating_shuffle_and_replays(tmp_path, monkeypatch):
    from dataclasses import replace

    from recsys_lab.models import cb_svdpp

    model, data = fixture_model(0.08, "float64", 7, 0.03)
    train = data.subset(np.array([1, 3, 5, 0, 7, 4, 6]), name="train")
    model.config = replace(model.config, epochs=4, sgd_order="user")
    seen = []

    def record(model, order, *args):
        seen.append(order.copy())
        _native.block_epoch(model, order, *args)

    monkeypatch.setattr(cb_svdpp, "_block_epoch", record)
    model.fit(train, validation=data)
    rows = train.training_row_indices()
    shuffle = np.random.default_rng([model.config.seed, 2])
    for epoch, grouped in enumerate(seen):
        shuffle.shuffle(rows)
        priority = np.random.default_rng([model.config.seed, 3, epoch]).permutation(data.n_users)
        expected = [r for u in priority.argsort() for r in rows if data.base_user_ids[r] == u]
        np.testing.assert_array_equal(grouped, expected)
    assert len(seen) == 4
    expected_model = deepcopy(model)
    checkpoint = tmp_path / "resume.npz"

    def interrupt(model, order, *args):
        if len(model.validation_rmse) == 2:
            raise RuntimeError("interrupted")
        _native.block_epoch(model, order, *args)

    monkeypatch.setattr(cb_svdpp, "_block_epoch", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        model.fit(train, validation=data, checkpoint=checkpoint)
    monkeypatch.setattr(cb_svdpp, "_block_epoch", record)
    model.config = replace(model.config, sgd_order="rating")
    with pytest.raises(ValueError, match="different training"):
        model.fit(train, validation=data, checkpoint=checkpoint)
    model.config = expected_model.config
    model.fit(train, validation=data, checkpoint=checkpoint)
    assert model.validation_rmse == expected_model.validation_rmse
    for name in model._shapes():
        np.testing.assert_array_equal(getattr(model, name), getattr(expected_model, name))
    model.config = replace(model.config, sgd_order="unknown")
    with pytest.raises(ValueError, match="sgd_order"):
        model.fit(train)


def test_native_priority_sort_matches_stable_argsort():
    rng = np.random.default_rng(42)
    for users, size in [(1, 0), (1, 51), (10, 4), (37, 1357), (15000, 64000)]:
        ids = rng.integers(0, users, size=size, dtype=np.int32)
        order = rng.integers(0, max(1, size), size=size, dtype=np.int64)
        priority = rng.permutation(users)
        original = order.copy()
        expected = order[np.argsort(priority[ids[order]], kind="stable")]
        grouped = _native.group_order(order, ids, priority)
        np.testing.assert_array_equal(grouped, expected)
        np.testing.assert_array_equal(order, original)
        assert not np.shares_memory(order, grouped)
        assert grouped.dtype == np.int64 and grouped.flags.c_contiguous


@pytest.mark.parametrize("bad", [-1, 2])
def test_native_priority_sort_rejects_bad_indices(bad):
    order = np.arange(2, dtype=np.int64)
    users = np.arange(2, dtype=np.int32)
    broken = np.array([0, bad], np.int64)
    with pytest.raises(ValueError, match="priority"):
        _native.group_order(order, users, broken)
    with pytest.raises(ValueError, match="rating index"):
        _native.group_order(broken, users, order)
    with pytest.raises(ValueError, match="rating ID"):
        _native.group_order(order, broken.astype(np.int32), order)


@pytest.mark.parametrize("alpha", [0.0, 0.08])
def test_native_priority_sort_reproduces_fit(alpha, monkeypatch):
    from dataclasses import replace

    from recsys_lab.models import cb_svdpp

    model, data = fixture_model(alpha, "float32", 7, 0.03)
    model.config = replace(model.config, epochs=5, sgd_order="user")
    model.fit(data, validation=data)
    reference = deepcopy(model)
    monkeypatch.setattr(
        cb_svdpp,
        "_group_order",
        lambda order, users, priority: order[np.argsort(priority[users[order]], kind="stable")],
    )
    model.fit(data, validation=data)
    for name in model._shapes():
        np.testing.assert_array_equal(getattr(model, name), getattr(reference, name))
    np.testing.assert_array_equal(model.predict_dataset(data, clip=False), reference.predict_dataset(data, clip=False))
    assert model.validation_rmse == reference.validation_rmse


@pytest.mark.parametrize("order", ["rating", "user"])
def test_decaying_step_matches_per_observation_gradients_and_resume(order, monkeypatch, tmp_path):
    from dataclasses import replace

    from recsys_lab.models import cb_svdpp

    model, data = fixture_model(0.08, "float64", 7, 0.03)
    model.config = replace(model.config, epochs=5, sgd_order=order, rate_decay=0.85)
    expected = deepcopy(model)
    with monkeypatch.context() as patch:
        patch.setattr(cb_svdpp, "_epoch" if order == "rating" else "_block_epoch", reference_epoch)
        expected.fit(data, validation=data)
    model.fit(data, validation=data)
    for name in model._shapes():
        np.testing.assert_allclose(getattr(model, name), getattr(expected, name), atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(model.validation_rmse, expected.validation_rmse, atol=2e-12, rtol=2e-12)
    full = deepcopy(model)
    checkpoint = tmp_path / "restart.npz"

    def stop_after_two(step, error):
        if step == 3:
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        model.fit(data, validation=data, on_validation=stop_after_two, checkpoint=checkpoint)
    model.config = replace(model.config, rate_decay=1.0)
    with pytest.raises(ValueError, match="different training"):
        model.fit(data, validation=data, checkpoint=checkpoint)
    model.config = full.config
    model.fit(data, validation=data, checkpoint=checkpoint)
    assert model.validation_rmse == full.validation_rmse
    for name in model._shapes():
        np.testing.assert_array_equal(getattr(model, name), getattr(full, name))
    for bad in (0, -0.5, 1.1, np.inf, np.nan):
        model.config = replace(full.config, rate_decay=bad)
        with pytest.raises(ValueError, match="rate_decay"):
            model.fit(data)
