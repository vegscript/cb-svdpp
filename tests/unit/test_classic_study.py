import numpy as np
import pytest

from scripts.paired_rmse import paired_rmse


def test_user_bootstrap_preserves_ratings_and_model_seeds():
    # User 0 has twice the weight of user 1. Draw and concatenate complete histories by hand.
    users = np.array([0, 0, 1])
    a = np.array([[1.0, 2.0, 3.0], [3.0, 1.0, 0.0]])
    b = np.array([[3.0, 0.0, 1.0], [2.0, 2.0, 1.0]])
    result = paired_rmse(users, a, b, draws=131)

    def contrast(index):
        return (np.sqrt(np.mean(a[:, index] ** 2, axis=1)) - np.sqrt(np.mean(b[:, index] ** 2, axis=1))).mean()

    draws = np.random.default_rng(619).integers(2, size=(131, 2))
    manual = [contrast(np.concatenate([np.flatnonzero(users == u) for u in row])) for row in draws]
    assert result["mean"] == pytest.approx(contrast(np.arange(3)))
    np.testing.assert_allclose(result["interval"], np.quantile(manual, [0.025, 0.975]))
    assert paired_rmse(users, a, a, draws=4)["interval"] == [0, 0]
    with pytest.raises(ValueError, match="unpaired"):
        paired_rmse(users, a, b[:1])


def test_study_control_and_external_reference():
    from scripts.classic_study import Trial, bayesian_mf
    from tests.unit.test_cb_math import toy

    _, data = toy(repeats=5)
    trial = Trial(rank=5, epochs=2, alpha=0)
    model = trial.model(data, seed=3).fit(data, validation=data)
    assert len(model.validation_rmse) == 2
    pytest.importorskip("myfm")
    predictions = bayesian_mf(data, data, 3)
    assert predictions.shape == (len(data),)
    assert np.all((predictions >= data.rating_min) & (predictions <= data.rating_max))


def test_three_models_share_user_draws_and_control_the_interval_family():
    from itertools import combinations

    from scripts.paired_rmse import rmse_contrasts

    users = np.array([3, 5, 3, 8, 8, 8])
    rng = np.random.default_rng(42)
    errors = {name: rng.normal(size=(3, len(users))) for name in ("cb", "svd", "bayes")}
    result = rmse_contrasts(users, errors, draws=131, seed=7)
    samples = np.random.default_rng(7).choice(np.unique(users), (131, 3))
    assert set(result) == set(combinations(errors, 2))
    for a, b in combinations(errors, 2):

        def difference(ix, a=a, b=b):
            return np.sqrt(np.mean(errors[a][:, ix] ** 2, axis=1)) - np.sqrt(np.mean(errors[b][:, ix] ** 2, axis=1))

        manual = [difference(np.concatenate([np.flatnonzero(users == u) for u in row])).mean() for row in samples]
        np.testing.assert_allclose(result[a, b]["per_seed"], difference(np.arange(len(users))))
        np.testing.assert_allclose(result[a, b]["interval"], np.quantile(manual, [0.05 / 6, 1 - 0.05 / 6]))
    with pytest.raises(ValueError, match="two models"):
        rmse_contrasts(users, {"cb": errors["cb"]})
    errors["svd"][0, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rmse_contrasts(users, errors)


def test_streaming_releases_each_vector_and_pairs_training_seeds():
    from weakref import ref

    from scripts.paired_rmse import rmse_contrasts, streamed_contrasts

    users = np.array([3, 5, 3, 8, 8, 8])
    seeds = [7, 3]
    rng = np.random.default_rng(42)
    errors = {name: rng.normal(size=(2, len(users))) for name in ("cb", "svd", "bayes")}
    previous = None
    calls = []

    def load(name, seed):
        nonlocal previous
        assert previous is None or previous() is None
        calls.append((name, seed))
        row = errors[name][seeds.index(seed)].copy()
        previous = ref(row)
        return row

    names = list(errors)
    result = streamed_contrasts(users, names, seeds, load, draws=131)
    assert previous() is None
    assert calls == [(name, seed) for name in names for seed in seeds]
    assert result == rmse_contrasts(users, errors, draws=131)
    for models, ids in [(names, []), (names, [3, 3]), (["cb", "cb"], seeds)]:
        with pytest.raises(ValueError, match="distinct"):
            streamed_contrasts(users, models, ids, load, draws=1)
    with pytest.raises(ValueError, match="unpaired"):
        streamed_contrasts(users, names, seeds, lambda *_: np.zeros(5), draws=1)


def test_paired_files_require_matching_protocol_and_user_order(tmp_path):
    import json

    from scripts.paired_rmse import compare

    users = np.array([3, 5, 3])
    left, right = tmp_path / "left", tmp_path / "right"
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, 5, len(users)))
    for folder, rows in [(left, a), (right, b)]:
        for seed, errors in zip([11, 23, 37, 53, 71], rows, strict=True):
            root = folder / str(seed)
            root.mkdir(parents=True)
            run = dict(
                dataset="fixture",
                split_seed=1,
                rows={},
                data_hashes=[],
                revision="same",
                model_seed=seed,
                confirm=True,
                trial=folder.name,
                rmse=float(np.sqrt(np.mean(errors**2))),
            )
            (root / "result.json").write_text(json.dumps(run))
            np.savez(root / "errors.npz", users=users, errors=errors)
    assert compare(left, right) == paired_rmse(users, a, b)
    target = right / "71"
    np.savez(target / "errors.npz", users=users[[1, 0, 2]], errors=b[-1])
    with pytest.raises(AssertionError):
        compare(left, right)
    (target / "result.json").write_text(json.dumps(dict(run, revision="different")))
    with pytest.raises(ValueError, match="inconsistent protocol"):
        compare(left, right)
