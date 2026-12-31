from dataclasses import replace

import numpy as np
import pytest

from recsys_lab.metrics import rmse
from scripts.classic_study import BayesianTrial, design
from scripts.stream_bayes import posterior_mean
from tests.unit.test_implicit_blocks import fixture_model


@pytest.mark.parametrize("iterations, retained", [(1, 1), (6, 1), (6, 6), (9, 4)])
def test_stream_matches_stored_draws_and_refitted_prefixes(iterations, retained):
    pytest.importorskip("myfm")
    _, data = fixture_model(0.08, "float64", 7, 0.03)
    train = data.subset(np.array([1, 3, 5, 0, 7, 4]), name="train")
    valid = data.subset(np.array([6, 2]), name="validation")
    trial = BayesianTrial(rank=3, iterations=iterations, retained=retained, alpha_0=1.5, gamma_0=0.8)
    full = trial.model(3)
    trial.fit(full, train, design(train))
    expected = []
    for draw in full.predictor_.samples:
        u, i = valid.user_ids, train.n_users + valid.item_ids
        score = draw.w0 + draw.w[u] + draw.w[i] + (draw.V[u] * draw.V[i]).sum(axis=1)
        expected.append(score)
    assert len(expected) == retained
    seen = []

    def observe(step, draw, mean):
        k = len(seen) + 1
        assert step == iterations - retained + k
        np.testing.assert_allclose(draw, expected[k - 1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(mean, np.mean(expected[:k], axis=0), atol=1e-12, rtol=0)
        prefix = replace(trial, iterations=step, retained=k)
        fitted = prefix.model(3)
        prefix.fit(fitted, train, design(train))
        reference = fitted.predict(design(valid))
        np.testing.assert_allclose(mean, reference, atol=1e-12, rtol=0)
        assert abs(rmse(valid.ratings, mean.clip(1, 5)) - rmse(valid.ratings, reference.clip(1, 5))) <= 1e-12
        seen.append(step)

    result = posterior_mean(trial, train, valid, 3, observe=observe)
    assert len(seen) == retained
    np.testing.assert_allclose(result, full.predict(design(valid)), atol=1e-12, rtol=0)


def test_clip_only_after_averaging(monkeypatch):
    _, data = fixture_model(0.08, "float64", 7, 0.03)

    class Draw:
        def predict_score(self, features, relations):
            return np.full(features.shape[0], self.score, dtype=float)

    def fake_fit(self, model, train, features, *, callback):
        assert self.retained == 1
        draw = Draw()
        for index, draw.score in enumerate((99, -2, 6)):
            callback(index, draw, None, None)

    monkeypatch.setattr(BayesianTrial, "model", lambda self, seed: None)
    monkeypatch.setattr(BayesianTrial, "fit", fake_fit)
    actual = posterior_mean(BayesianTrial(iterations=3, retained=2), data, data, 1)
    np.testing.assert_array_equal(actual, np.full(len(data), 2.0))


def test_design_preserves_sparse_order_and_avoids_selected_id_caches():
    _, data = fixture_model(0.08, "float32", 7, 0.03)
    for indices in (None, np.array([3, 0, 3, 1, 7]), np.array([], np.int64), np.arange(8)[::-2]):
        rows = data if indices is None else data.subset(indices, name="selected")
        features = design(rows)
        assert rows._materialized_user_ids is rows._materialized_item_ids is None
        assert features.has_canonical_format and features.shape == (len(rows), data.n_users + data.n_items)
        assert features.indices.dtype == features.indptr.dtype == np.int32
        assert features.data.dtype == np.float64
        np.testing.assert_array_equal(features.indptr, 2 * np.arange(len(rows) + 1))
        np.testing.assert_array_equal(features.data, np.ones(2 * len(rows)))
        np.testing.assert_array_equal(features.indices[::2], rows.user_ids)
        np.testing.assert_array_equal(features.indices[1::2], data.n_users + rows.item_ids)


def test_sparse_design_rejects_invalid_offsets_and_ids():
    _, data = fixture_model(0.08, "float32", 7, 0.03)
    for r in [-1, len(data)]:
        with pytest.raises(ValueError, match="design row"):
            design(data.subset(np.array([r]), name="bad"))
    for value in [-1, data.n_items]:
        data.base_item_ids[2] = value
        with pytest.raises(ValueError, match="design ID"):
            design(data.subset(np.array([2]), name="bad"))
    data.n_items = 2**31 - data.n_users
    with pytest.raises(ValueError, match="dimensions"):
        design(data)
