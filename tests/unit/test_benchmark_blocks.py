import numpy as np
import pytest

from scripts.benchmark_blocks import measure, summarize
from tests.unit.test_implicit_blocks import fixture_model


def test_measured_pairs_restore_initial_state_and_exclude_warmups():
    model, data = fixture_model(0.08, "float32", 7, 0.03)
    before = model.implicit_factors.copy()
    result = measure(model, (data.training_row_indices(), data.user_ids, data.item_ids, data.ratings))
    np.testing.assert_array_equal(model.implicit_factors, before)
    pairs = result["pairs"]
    for i, pair in enumerate(pairs):
        pair["direct"]["wall_ns"] = 100
        pair["blocked"]["wall_ns"] = 800 if i < 2 else 50
    assert summarize(pairs) == dict(median=0.5, interval=[0.5, 0.5])
    with pytest.raises(ValueError, match="balanced"):
        summarize(pairs[:-1])


def test_parallel_comparison_scores_all_cold_calls_on_fixed_rows(monkeypatch):
    from types import SimpleNamespace

    from scripts import benchmark_blocks

    _, data = fixture_model(0.08, "float32", 96, 0.03)
    split = SimpleNamespace(train=data, validation=data)
    monkeypatch.setattr(benchmark_blocks, "training_split", lambda name: (split, 1103))
    original = benchmark_blocks.CBSVDppRecommender.predict_many
    counts = []

    def predict(model, *args, **kwargs):
        assert model._user_context_cache is model._mixed_item_factors_cache is None
        counts.append(model.inference_threads)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(benchmark_blocks.CBSVDppRecommender, "predict_many", predict)
    result = benchmark_blocks.validation_kernel("fixture", workers=2)
    assert sorted(counts) == [1] * 12 + [2] * 12
    assert result["rows"] == len(data)
    assert result["hashes"]["serial"] == result["hashes"]["parallel"]


def test_two_relations_preserve_raw_scores_with_repeated_pairs(monkeypatch):
    from types import SimpleNamespace

    from scripts import benchmark_blocks

    pytest.importorskip("myfm")
    _, data = fixture_model(0.08, "float32", 3, 0.03)
    train = data.subset(np.array([2, 0, 3, 1, 0, 5, 6, 7]), name="train")
    split = SimpleNamespace(train=train, validation=data)
    monkeypatch.setattr(benchmark_blocks, "training_split", lambda name: (split, 1103))
    result = benchmark_blocks.relation_blocks("ml100k")
    assert result["sweeps"] == 8
    assert result["max_error"] <= 1e-10
    assert train._materialized_user_ids is train._materialized_item_ids is None


@pytest.mark.parametrize("rank", [32, 64, 96, 128, 192, 256])
def test_two_feature_draw_scores_match_scalar_and_sparse_predictions(rank):
    from math import fsum

    from scripts.benchmark_blocks import score_draw
    from scripts.classic_study import BayesianTrial, design

    pytest.importorskip("myfm")
    _, data = fixture_model(0.08, "float32", rank, 0.03)
    target = data.subset(np.array([2, 0, 3, 1, 0, 5, 6, 7]), name="target")
    trial = BayesianTrial(rank=rank, iterations=4, retained=3)
    model = trial.model(3)
    trial.fit(model, data, design(data))
    users, items = target.user_ids, target.item_ids
    total = np.zeros(len(target))
    reference = np.zeros(len(target))
    for k, draw in enumerate(model.predictor_.samples, 1):
        scores = score_draw(draw, users, items, data.n_users)
        sparse = draw.predict_score(design(target), [])
        v, w = draw.V, draw.w
        scalar = [
            fsum([draw.w0, w[u], w[j], *(x * y for x, y in zip(v[u], v[j], strict=True))])
            for u, j in zip(users, items + data.n_users, strict=True)
        ]
        for expected in (scalar, sparse):
            np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
        total += scores
        reference += sparse
        np.testing.assert_allclose(total / k, reference / k, rtol=0, atol=1e-12)
        errors = [np.clip(s / k, data.rating_min, data.rating_max) - target.ratings for s in (total, reference)]
        assert abs(np.sqrt(np.mean(errors[0] ** 2)) - np.sqrt(np.mean(errors[1] ** 2))) <= 1e-12


def test_paired_score_check_rejects_nonfinite_or_excessive_error():
    from scripts.benchmark_blocks import paired_scores

    for bad in ([0, np.nan], [0, np.inf], [0, 2e-12], [0]):
        with pytest.raises(ValueError, match="raw score"):
            paired_scores({"reference": lambda: np.zeros(2), "candidate": lambda bad=bad: np.array(bad)}, tuple, 1e-12)
