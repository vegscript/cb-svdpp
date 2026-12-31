"""Preserve the exact NumPy validation trajectory when building contexts in C++."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from recsys_lab import _native
from recsys_lab.data.processed import RatingsData
from recsys_lab.models import cb_svdpp
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender
from tests.unit.test_implicit_blocks import fixture_model


def reference(model, factors, threads=1):
    return np.stack([model._compute_user_context(u) for u in range(len(factors))])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("rank", [1, 2, 7, 96, 129])
@pytest.mark.parametrize("alpha", [0.0, 0.08, 1.0])
def test_context_bytes_match_long_history_and_empty_user(dtype, rank, alpha):
    size = 1031
    data = RatingsData(
        user_ids=np.zeros(size, np.int32),
        item_ids=np.arange(size, dtype=np.int32),
        ratings=np.linspace(1, 5, size, dtype=dtype),
        n_users=2,
        n_items=size,
        name="long",
        rating_min=1,
        rating_max=5,
        source_manifest_path=Path("fixture.json"),
    )
    model = CBSVDppRecommender(
        CBSVDppConfig(epochs=0, seed=3, latent_dim=rank, dtype=dtype, alpha=alpha),
        user_clusters=np.array([0, 1]),
        item_clusters=data.item_ids % 131,
        n_user_clusters=2,
        n_item_clusters=131,
    ).fit(data)
    assert model._ensure_user_context_cache().tobytes() == reference(model, model.user_factors).tobytes()


@pytest.mark.parametrize("order", ["rating", "user"])
@pytest.mark.parametrize("rank", [7, 96, 192, 264])
def test_scored_fit_and_reload_follow_reference(order, rank, monkeypatch, tmp_path):
    model, data = fixture_model(0.08, "float32", rank, 0.03)
    model.config = replace(model.config, epochs=5, sgd_order=order)
    model.inference_threads = 2
    model.fit(data, validation=data)
    actual = deepcopy(model)
    path = tmp_path / "model.npz"
    actual.save(path)
    restored = CBSVDppRecommender.load(path)
    assert restored.inference_threads == 1
    loaded = restored.predict_dataset(data, clip=False)
    monkeypatch.setattr(cb_svdpp, "_contexts", reference)
    monkeypatch.setattr(cb_svdpp, "_score_pairs", lambda *args: cb_svdpp.score_pairs(*args[:-1]))
    model.fit(data, validation=data)
    assert actual.validation_rmse == model.validation_rmse
    for name in model._shapes():
        assert getattr(actual, name).tobytes() == getattr(model, name).tobytes()
    expected = model.predict_dataset(data, clip=False)
    assert actual.predict_dataset(data, clip=False).tobytes() == expected.tobytes() == loaded.tobytes()


def test_invalid_context_history():
    model, _ = fixture_model(0.08, "float32", 7, 0.03)
    model.user_histories.item_indices[0] = -1
    with pytest.raises(ValueError, match="index outside"):
        _native.contexts(model, model.user_factors)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_pair_scores_preserve_numpy_reductions(dtype):
    from recsys_lab.models.inference import score_pairs

    rng = np.random.default_rng(128)
    u = rng.integers(0, 29, 1031, dtype=np.int32)
    i = rng.integers(0, 17, 1031, dtype=np.int32)
    bu, bi = rng.normal(size=29).astype(dtype), rng.normal(size=17).astype(dtype)
    for k in range(8, 257, 8):
        z, v = rng.normal(size=(29, k)), rng.normal(size=(17, k))
        z[0, :4] = (1e20, 1, -1e20, 1)
        v[0] = 1
        u[0] = i[0] = 0
        args = (3.125, bu, bi, z, v)
        assert _native.score_pairs(u, i, *args).tobytes() == score_pairs(u, i, *args).tobytes()
        assert _native.score_pairs(u[:0], i[:0], *args).shape == (0,)


def test_native_pair_bounds_and_shapes():
    ids = np.array([0], np.int32)
    bias = np.zeros(1)
    table = np.zeros((1, 8))
    for u, i in ((ids - 1, ids), (ids, ids + 1), (ids, ids[:0])):
        with pytest.raises(ValueError, match="pair"):
            _native.score_pairs(u, i, 0.0, bias, bias, table, table)
    for wrong in (table[:0], np.zeros((1, 16)), np.zeros((1, 7)), np.zeros((1, 0)), np.zeros((1, 264))):
        with pytest.raises(ValueError, match="pair"):
            _native.score_pairs(ids, ids, 0.0, bias, bias, table, wrong)
    with pytest.raises(TypeError):
        _native.score_pairs(ids.astype(np.int64), ids, 0.0, bias, bias, table, table)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_parallel_validation_uneven_repeated_and_empty_rows(dtype):
    model, data = fixture_model(0.08, dtype, 192, 0.03)
    expected = model.predict_dataset(data, clip=False)
    initial = model._user_context_cache.copy()
    model.inference_threads = 2
    model._user_context_cache = None
    ids = np.array([4, 0, 5, 1, 7, 7, 1])
    for n in (0, 1, 7, 7):
        rows = ids[:n]
        scores = model.predict_many(data.user_ids[rows], data.item_ids[rows], clip=False)
        assert scores.tobytes() == expected[rows].tobytes()
        assert initial.tobytes() == model._user_context_cache.tobytes()


def test_parallel_errors_reach_caller_and_leave_next_call_usable():
    model, _ = fixture_model(0.08, "float32", 8, 0.03)
    for count in (False, 0, -1, 21, 1.5):
        with pytest.raises(ValueError, match="inference_threads"):
            model.inference_threads = count
    for count in (0, 21):
        with pytest.raises(ValueError, match="inference threads"):
            _native.contexts(model, model.user_factors, count)
    bias = np.zeros(1)
    table = np.ones((1, 8))
    ids = np.zeros(7, np.int32)
    bad = ids.copy()
    bad[-1] = -1
    with pytest.raises(ValueError, match="pair index"):
        _native.score_pairs(ids, bad, 0, bias, bias, table, table, 2)
    np.testing.assert_array_equal(_native.score_pairs(ids, ids, 0, bias, bias, table, table, 2), np.full(7, 8.0))
