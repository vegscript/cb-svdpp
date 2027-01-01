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


def test_paired_score_check_rejects_nonfinite_or_excessive_error():
    from scripts.benchmark_blocks import paired_scores

    for bad in ([0, np.nan], [0, np.inf], [0, 2e-12], [0]):
        with pytest.raises(ValueError, match="raw score"):
            paired_scores({"reference": lambda: np.zeros(2), "candidate": lambda bad=bad: np.array(bad)}, tuple, 1e-12)


def test_draw_comparison_replays_both_validation_vectors(monkeypatch):
    from types import SimpleNamespace

    from scripts import benchmark_blocks
    from scripts.classic_study import BayesianTrial, design, fingerprint

    pytest.importorskip("myfm")
    _, data = fixture_model(0.08, "float32", 32, 0.03)
    valid = data.subset(np.array([1, 0, 7, 1]), name="validation")
    monkeypatch.setattr(
        benchmark_blocks, "training_split", lambda name: (SimpleNamespace(train=data, validation=valid), 1103)
    )
    result = benchmark_blocks.draw_scoring("fixture")
    trial = BayesianTrial(iterations=1, retained=1)
    model = trial.model(1)
    trial.fit(model, data, design(data))
    raw = model.predict(design(valid))
    assert result["rows"] == len(valid)
    assert result["design_cpu_ns"] > 0 and result["fit_cpu_ns"] > 0
    assert result["hashes"]["myfm"] == fingerprint(raw)
    assert result["clipped_hashes"]["myfm"] == fingerprint(raw.clip(1, 5))
    assert result["clipped_error"] <= result["max_error"] <= 1e-12
    np.testing.assert_allclose(
        result["validation_rmse"], np.sqrt(np.mean((raw.clip(1, 5) - valid.ratings) ** 2)), rtol=0, atol=1e-12
    )
    monkeypatch.setattr(benchmark_blocks, "score_draw", lambda *args: raw + 1e-5)
    with pytest.raises(ValueError, match="draw comparison"):
        benchmark_blocks.draw_scoring("fixture")


def test_synthetic_retention_uses_registered_width_and_checks_the_posterior(tmp_path, monkeypatch):
    from scripts import benchmark_blocks

    pytest.importorskip("myfm")
    registry = tmp_path / "dimensions.json"
    registry.write_text('{"small": {"arrays": {"counts": [50000, 13, 7]}}}')
    monkeypatch.setattr(benchmark_blocks, "REGISTRY", registry)
    run = benchmark_blocks.retention("small")
    assert run["train_rows"] == 13 and run["queries"] == 4096
    assert run["sweeps"] == 128 and run["max_error"] <= 1e-12
    assert run["payload_bytes"] == 64 * 8 * (1 + 20 * 33)
    peaks = run["peak_kib"]
    assert 0 < peaks["burn"] <= peaks["last"] <= peaks["fit"] <= peaks["predict"]


def test_relation_chain_checks_each_draw_and_posterior_prefix(monkeypatch):
    from scripts import check_relations
    from scripts.classic_study import BayesianTrial

    pytest.importorskip("myfm")
    _, data = fixture_model(0.08, "float32", 32, 0.03)
    train = data.subset(np.array([1, 3, 5, 0, 7, 4]), name="train")
    valid = data.subset(np.array([6, 2]), name="validation")
    trial = BayesianTrial(iterations=8, retained=4)
    result = check_relations.check(train, valid, trial)
    for times in result["fit_intervals_ns"].values():
        assert len(times) == 8 and all(dt > 0 for dt in times)
    assert len(result["csr_5_to_8"]) == 64
    short = check_relations.check(train, valid, BayesianTrial(rank=256, iterations=3, retained=2))
    assert "csr_5_to_8" not in short and short["rank"] == 256
    assert len(short["fit_intervals_ns"]["blocks"]) == 3
    assert result["final_rmse"]["blocks"] == pytest.approx(result["final_rmse"]["csr"], abs=1e-12)
    assert 5 <= result["maxima"]["mean"]["step"] <= 8
    assert 5 <= result["maxima"]["rmse"]["step"] <= 8
    assert set(result["maxima"]) == {
        "csr",
        "blocks",
        "csr_last",
        "blocks_last",
        "intercept",
        "biases",
        "factors",
        "raw",
        "mean",
        "rmse",
    }
    score = check_relations.score_draw
    monkeypatch.setattr(check_relations, "score_draw", lambda *args: score(*args) + 1e-8)
    with pytest.raises(ValueError, match="csr discrepancy"):
        check_relations.check(train, valid, trial)


def test_isolated_encoding_check_matches_repeated_rows_and_rejects_bad_scores(monkeypatch):
    from types import SimpleNamespace

    from scripts import check_relations

    pytest.importorskip("myfm")
    _, data = fixture_model(0.08, "float32", 32, 0.03)
    train = data.subset(np.array([2, 0, 3, 1, 0, 5, 6, 7]), name="train")
    valid = data.subset(np.array([3, 4, 3, 5]), name="validation")
    monkeypatch.setattr(
        check_relations, "training_split", lambda _: (SimpleNamespace(train=train, validation=valid), 1103)
    )
    csr, reference = check_relations.single_sweep("fixture", False)
    blocks, values = check_relations.single_sweep("fixture", True)
    for result in (csr, blocks):
        assert 0 < result["fit_peak_kib"] <= result["validation_peak_kib"]
        assert result["scorer_error"] <= 1e-12
    for name in ("intercept", "biases", "factors", "raw"):
        np.testing.assert_allclose(reference[name], values[name], atol=1e-10, rtol=0)
    monkeypatch.setattr(check_relations, "score_draw", lambda *args: np.full(len(valid), np.nan))
    with pytest.raises(ValueError, match="scorer mismatch"):
        check_relations.single_sweep("fixture", True)
