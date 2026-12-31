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
