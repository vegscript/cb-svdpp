"""Differentiate the actual per-observation objective independently of the native code."""

from pathlib import Path

import numpy as np
import pytest

from recsys_lab.data.processed import RatingsData
from recsys_lab.models import cb_svdpp
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender
from recsys_lab.models.svdpp import SVDppConfig, SVDppRecommender
from tests.support.cb_reference import loss_and_gradient


def toy(alpha=0.2, dtype="float64", repeats=2):
    # All of user 0's distinct movies belong to group 0. User 1 has no history.
    dataset = RatingsData(
        user_ids=np.zeros(repeats, dtype=np.int32),
        item_ids=np.arange(repeats, dtype=np.int32),
        ratings=np.linspace(1, 5, repeats, dtype=dtype),
        n_users=2,
        n_items=repeats,
        name="repeated",
        rating_min=1,
        rating_max=5,
        source_manifest_path=Path("toy.json"),
    )
    model = CBSVDppRecommender(
        CBSVDppConfig(latent_dim=3, epochs=2, seed=3, alpha=alpha, dtype=dtype),
        user_clusters=np.array([0, 1]),
        item_clusters=np.zeros(repeats, dtype=np.int32),
        n_user_clusters=2,
        n_item_clusters=1,
    )
    return model.fit(dataset), dataset


@pytest.mark.parametrize("repeats", [1, 2, 5])
@pytest.mark.parametrize("alpha", [0.0, 0.2, 1.0])
def test_gradient_and_native_step(alpha, repeats):
    model, data = toy(alpha, repeats=repeats)
    u, i, rating = 0, 0, 4.25
    _, grad = loss_and_gradient(model, u, i, rating)
    expected = {}
    for (name, row), derivative in grad.items():
        values = getattr(model, name)
        expected[name, row] = values[row] - model.config.learning_rate * derivative
        for index in np.ndindex(np.shape(derivative)):
            key = (row, *index)
            old = values[key]
            h = 1e-6
            values[key] = old + h
            plus, _ = loss_and_gradient(model, u, i, rating)
            values[key] = old - h
            minus, _ = loss_and_gradient(model, u, i, rating)
            values[key] = old
            assert (plus - minus) / (2 * h) == pytest.approx(np.asarray(derivative)[index], rel=1e-5, abs=1e-8)

    cb_svdpp._epoch(model, np.array([0], np.int64), data.user_ids, data.item_ids, np.full(repeats, rating))
    for (name, row), value in expected.items():
        np.testing.assert_allclose(getattr(model, name)[row], value, atol=1e-13, rtol=1e-13)


def test_zero_weight_reduces_to_svdpp():
    model, data = toy(0, repeats=5)
    baseline = SVDppRecommender(
        SVDppConfig(latent_dim=3, epochs=2, seed=3, dtype="float64", legacy_rng=False, training_backend="numba")
    ).fit(data)
    for name in ("user_bias", "item_bias", "user_factors", "item_factors", "implicit_factors"):
        np.testing.assert_allclose(getattr(model, name), getattr(baseline, name), atol=1e-13, rtol=1e-13)
    for u in (0, 1):
        assert model.predict(u, 1, clip=False) == pytest.approx(baseline.predict(u, 1, clip=False), abs=1e-13)


def test_reject_invalid_native_indices():
    model, data = toy()
    with pytest.raises(ValueError, match="rating index"):
        cb_svdpp._epoch(model, np.array([-1], np.int64), data.user_ids, data.item_ids, data.ratings)
    model.user_histories.indptr[1] = -1
    with pytest.raises(ValueError, match="decreasing history"):
        cb_svdpp._epoch(model, np.array([0], np.int64), data.user_ids, data.item_ids, data.ratings)


def test_failed_fit_cannot_replay_or_predict(monkeypatch):
    model, data = toy()

    def fail(*args):
        raise RuntimeError("interrupted epoch")

    monkeypatch.setattr(cb_svdpp, "_epoch", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        model.fit(data)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(0, 0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_round_trip_and_corrupt_snapshot(tmp_path, dtype):
    model, data = toy(dtype=dtype, repeats=5)
    path = tmp_path / "predictor.npz"
    model.save(path)
    restored = CBSVDppRecommender.load(path)
    assert restored.config == model.config
    np.testing.assert_array_equal(restored.predict_dataset(data, clip=False), model.predict_dataset(data, clip=False))
    assert restored.predict(1, 0) == model.predict(1, 0)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    for name, value in (("indptr", -1), ("user_bias", float("nan")), ("items", 4), ("item_clusters", -1)):
        broken = fields[name].copy()
        broken[0] = value
        np.savez(path, **{**fields, name: broken})
        with pytest.raises(ValueError):
            CBSVDppRecommender.load(path)


def test_reject_unsafe_ids_and_invalid_hyperparameters():
    from dataclasses import replace

    model, data = toy()
    for bad in (-1, 2**32, 0.1):
        with pytest.raises(ValueError):
            model.predict(bad, 0)
    with pytest.raises(ValueError, match="paired"):
        model.predict_many(np.array([0]), np.array([0, 1]))
    data.base_item_ids[0] = -1
    with pytest.raises(ValueError, match="outside"):
        model.fit(data)
    for value in (float("nan"), -1, float("inf")):
        model.config = replace(model.config, lambda_qC=value)
        with pytest.raises(ValueError, match="lambda_qC"):
            model.fit(data)


def test_validation_curve_reproduces_each_training_prefix():
    from dataclasses import replace

    from recsys_lab.metrics import rmse

    model, data = toy(repeats=5)
    train = data.subset(np.array([1, 3, 0]), name="train")
    valid = data.subset(np.array([2, 4]), name="valid")
    model.fit(train, validation=valid)
    curve = model.validation_rmse.copy()
    expected = model.predict_dataset(valid)
    assert len(curve) == 2
    for epoch, value in enumerate(curve, 1):
        model.config = replace(model.config, epochs=epoch)
        model.fit(train)
        assert not model.validation_rmse
        assert rmse(valid.ratings, model.predict_dataset(valid)) == value
    np.testing.assert_array_equal(expected, model.predict_dataset(valid))
    np.testing.assert_array_equal(model.user_histories.item_indices, [0, 1, 3])


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_replays_exact_order_and_rejects_other_data(tmp_path, monkeypatch, legacy):
    from dataclasses import replace

    model, data = toy(repeats=5)
    model.config = replace(model.config, epochs=4, legacy_rng=legacy)
    model.fit(data, validation=data)
    expected = {key: getattr(model, key).copy() for key in model._shapes()}
    curve = model.validation_rmse.copy()
    checkpoint = tmp_path / "progress.npz"
    native = cb_svdpp._epoch

    def interrupt(*args):
        native(*args)
        if len(model.epoch_durations_seconds) == 2:
            raise RuntimeError("interrupted during third epoch")

    with monkeypatch.context() as patch:
        patch.setattr(cb_svdpp, "_epoch", interrupt)
        with pytest.raises(RuntimeError, match="third epoch"):
            model.fit(data, validation=data, checkpoint=checkpoint)
    assert not model.is_fitted
    with np.load(checkpoint) as state:
        assert len(state["seconds"]) == 2
    with pytest.raises(ValueError, match="different training"):
        model.fit(data.subset(np.arange(4), name="other"), validation=data, checkpoint=checkpoint)
    model.fit(data, validation=data, checkpoint=checkpoint)
    assert model.validation_rmse == curve
    for name in expected:
        np.testing.assert_array_equal(getattr(model, name), expected[name])


@pytest.mark.parametrize("rank", [4, 7, 32, 96, 97])
def test_float32_matches_reference_through_vector_boundaries(rank, monkeypatch):
    from dataclasses import replace

    from tests.support.cb_reference import reference_epoch

    model, data = toy(dtype="float32", repeats=5)
    model.config = replace(model.config, latent_dim=rank)
    model.fit(data)
    params = {name: getattr(model, name).copy() for name in model._shapes()}
    monkeypatch.setattr(cb_svdpp, "_epoch", reference_epoch)
    model.fit(data)
    for name in params:
        np.testing.assert_allclose(getattr(model, name), params[name], atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_chunked_epoch_after_reload_is_bitwise_identical(tmp_path, dtype):
    from dataclasses import replace

    model, data = toy(dtype=dtype, repeats=7)
    model.config = replace(model.config, epochs=1, latent_dim=13)
    model.fit(data)
    expected = {name: getattr(model, name).copy() for name in model._shapes()}
    model.config = replace(model.config, epochs=0)
    model.fit(data)
    order = data.training_row_indices()
    np.random.default_rng([model.config.seed, 2]).shuffle(order)
    for block in np.array_split(order, 3):
        cb_svdpp._epoch(model, block, data.user_ids, data.item_ids, data.ratings)
        model.save(tmp_path / "part.npz")
        model = CBSVDppRecommender.load(tmp_path / "part.npz")
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(model, name), value)


def test_history_order_matches_each_row_for_all_short_partitions():
    from itertools import combinations_with_replacement, product

    for size in range(5):
        for sequence in product(range(3), repeat=size):
            items = np.array(sequence, dtype=np.int32)
            for cuts in combinations_with_replacement(range(size + 1), 3):
                ptr = np.array([0, *cuts, size], dtype=np.int64)
                rows = (sequence[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True))
                if all(list(row) == sorted(set(row)) for row in rows):
                    cb_svdpp._check_history_order(ptr, items)
                else:
                    with pytest.raises(ValueError, match="sorted unique"):
                        cb_svdpp._check_history_order(ptr, items)


@pytest.mark.parametrize("items", [[0, 0, 2], [0, 2, 1]])
def test_reload_rejects_noncanonical_history(tmp_path, items):
    model, _ = toy(repeats=3)
    path = tmp_path / "model.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        fields = dict(archive)
    fields["items"][:] = items
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="sorted unique"):
        CBSVDppRecommender.load(path)
