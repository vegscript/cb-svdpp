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


def reference(model, factors):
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
def test_scored_fit_and_reload_follow_reference(order, monkeypatch, tmp_path):
    model, data = fixture_model(0.08, "float32", 7, 0.03)
    model.config = replace(model.config, epochs=5, sgd_order=order)
    model.fit(data, validation=data)
    actual = deepcopy(model)
    path = tmp_path / "model.npz"
    actual.save(path)
    restored = CBSVDppRecommender.load(path)
    loaded = restored.predict_dataset(data, clip=False)
    monkeypatch.setattr(cb_svdpp, "_contexts", reference)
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
