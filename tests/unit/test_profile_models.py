import numpy as np
import pytest

from scripts.classic_study import BayesianTrial, Trial, design, fingerprint
from scripts.profile_models import profile
from tests.unit.test_cb_math import toy


@pytest.mark.parametrize("alpha", [0.0, 0.08])
@pytest.mark.parametrize("order, passes", [("rating", 4), ("user", 1)])
def test_profile_counts_history_visits_and_replays_validation(alpha, order, passes):
    _, source = toy(repeats=5)
    train = source.subset(np.array([0, 1, 0, 3]), name="train")
    validation = source.subset(np.array([2, 4]), name="validation")
    trial = Trial(rank=4, epochs=2, users=1, items=1, induction_epochs=2, restarts=1, alpha=alpha, sgd_order=order)
    result = profile(train, validation, trial, seed=3)
    direct = trial.model(train, 3).fit(train).predict_dataset(validation)
    assert result["prediction_hash"] == fingerprint(direct)
    assert result["validation_rmse"] == pytest.approx(np.mean((direct - validation.ratings) ** 2) ** 0.5)
    assert result["item_visits_per_pass"] == passes * 3
    assert result["group_visits_per_pass"] == passes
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


@pytest.mark.parametrize("kind", ["rating", "user", "bayes"])
def test_trajectory_reproduces_untimed_fit_and_charges_validation(kind):
    from scripts.profile_models import trajectory

    _, data = toy(repeats=6)
    train = data.subset(np.array([0, 2, 3, 5]), name="train")
    valid = data.subset(np.array([1, 4]), name="validation")
    if kind == "bayes":
        pytest.importorskip("myfm")
        trial = BayesianTrial(rank=3, iterations=10, retained=4)
        steps = [7, 8, 9, 10]
    else:
        trial = Trial(rank=4, alpha=0, epochs=3, sgd_order=kind)
        steps = [1, 2, 3]
    baseline = profile(train, valid, trial, seed=3)
    report = trajectory(train, valid, trial, seed=3)
    for key in ("train_hash", "validation_hash", "prediction_hash", "trial", "seed"):
        assert report[key] == baseline[key]
    curve = report["curve"]
    assert [row["step"] for row in curve] == steps
    assert curve[-1]["rmse"] == baseline["validation_rmse"]
    for field in ("wall_s", "cpu_s", "peak_rss_kib"):
        values = [row[field] for row in curve] + [report[field]]
        assert values[0] > 0 and values == sorted(values)
    if kind == "bayes":
        assert all(np.isfinite([row["draw_mean"], row["draw_rmse"]]).all() for row in curve)
    else:
        for field in ("wall_s", "cpu_s", "peak_rss_kib"):
            assert 0 < report["setup"][field] <= curve[0][field]
        previous, scored = report["setup"]["cpu_s"], 0
        for row in curve:
            assert 0 < row["validation_cpu_s"] - scored < row["cpu_s"] - previous
            previous, scored = row["cpu_s"], row["validation_cpu_s"]
        assert len(report["epoch_s"]) == trial.epochs
        assert 0 < sum(report["epoch_s"]) <= report["wall_s"] - report["setup"]["wall_s"]
        model = trial.model(train, 3)
        assert report["assignment_hashes"] == [fingerprint(model.user_clusters), fingerprint(model.item_clusters)]
        assert report["item_visits_per_pass"] == (16 if kind == "rating" else 4)
        assert report["group_visits_per_pass"] == (4 if kind == "rating" else 1)
        with pytest.raises(ValueError, match="requires validation"):
            model.fit(train, on_validation=lambda *args: None)
        assert [row["rmse"] for row in curve] == model.fit(train, validation=valid).validation_rmse
        assert model.validation_cpu_seconds > 0
        assert model.fit(train).validation_cpu_seconds == 0


def test_screening_order_and_family_controls():
    import json
    from dataclasses import asdict
    from pathlib import Path

    from scripts.profile_models import screening_trials

    profiles = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())
    svd, cb, bayes = (screening_trials(method) for method in ("svd", "cb", "bayes"))
    assert [len(svd), len(cb), len(bayes)] == [20, 31, 15]
    for trials in (svd, cb, bayes):
        assert len(trials) == len(set(trials))
        assert {t.rank for t in trials} == {32, 64, 96, 128, 192, 256}
    assert svd[0] == Trial(**profiles["svd"])
    assert cb[0] == Trial(**profiles["cb"])
    assert bayes[0] == BayesianTrial()
    assert all(t.alpha == 0 for t in svd)
    assert all(0 < t.alpha <= 1 for t in cb)
    for left, right in zip(svd[1:], cb[1 : len(svd)], strict=True):
        assert {**asdict(left), "alpha": right.alpha} == asdict(right)
    assert {t.rate_decay for t in svd} == {1, 0.96, 0.92}
    assert {t.iterations - t.retained for t in bayes} == {64, 128}
    assert {t.retained for t in bayes} == {64, 256, 512}
