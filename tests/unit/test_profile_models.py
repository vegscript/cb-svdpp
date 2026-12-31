import numpy as np
import pytest

from scripts.classic_study import BayesianTrial, Trial, design, fingerprint
from scripts.profile_models import profile
from tests.unit.test_cb_math import toy


@pytest.mark.parametrize("alpha", [0.0, 0.08])
def test_profile_counts_visits_per_rating_and_replays_validation(alpha):
    _, source = toy(repeats=5)
    train = source.subset(np.array([0, 1, 0, 3]), name="train")
    validation = source.subset(np.array([2, 4]), name="validation")
    trial = Trial(rank=4, epochs=2, users=1, items=1, induction_epochs=2, restarts=1, alpha=alpha)
    result = profile(train, validation, trial, seed=3)
    direct = trial.model(train, 3).fit(train).predict_dataset(validation)
    assert result["prediction_hash"] == fingerprint(direct)
    assert result["validation_rmse"] == pytest.approx(np.mean((direct - validation.ratings) ** 2) ** 0.5)
    assert result["item_visits_per_pass"] == 4 * 3
    assert result["group_visits_per_pass"] == 4
    assert len(result["epoch_s"]) == 2
    assert result["fit_s"] == pytest.approx(result["training_s"] + result["setup_s"])
    assert result["through_validation_s"] >= result["fit_s"] + result["cold_s"]


def test_bayesian_prediction_is_the_mean_of_retained_biased_factor_models():
    pytest.importorskip("myfm")
    _, source = toy(repeats=6)
    train = source.subset(np.array([0, 2, 3, 5]), name="train")
    validation = source.subset(np.array([1, 4]), name="validation")
    trial = BayesianTrial(rank=3, iterations=10, retained=4)
    model = trial.model(7)
    trial.fit(model, train, design(train))
    expected = []
    for u, i in zip(validation.user_ids, validation.item_ids, strict=True):
        j = i + train.n_users
        expected.append(np.mean([s.w0 + s.w[u] + s.w[j] + s.V[u] @ s.V[j] for s in model.predictor_.samples]))
    np.testing.assert_allclose(model.predict(design(validation)), expected, rtol=1e-13, atol=1e-13)
    report = profile(train, validation, trial, seed=7)
    assert report["samples"] == len(model.predictor_.samples) == 4
    assert report["posterior_values"] == sum(1 + s.w.size + s.V.size for s in model.predictor_.samples)
    error = np.clip(expected, 1, 5) - validation.ratings
    assert report["validation_rmse"] == pytest.approx(np.sqrt(np.mean(error**2)))
    with pytest.raises(ValueError, match="posterior"):
        BayesianTrial(iterations=2, retained=3).model(1)
    with pytest.raises(ValueError, match="prior"):
        BayesianTrial(beta_0=0).model(1)
