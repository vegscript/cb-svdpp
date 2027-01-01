from statistics import NormalDist

import numpy as np
import pytest

from scripts.chain_diagnostics import analyze, diagnostics, stability


def test_ranks_and_fft_match_direct_finite_sums():
    rng = np.random.default_rng(42)
    values = np.round(rng.normal(size=(3, 54)).cumsum(axis=1), 1)
    halves = values.reshape(6, 27)

    def ranks(arr):
        data = arr.ravel().tolist()
        normal = NormalDist()
        z = []
        for v in data:
            rank = sum(u < v for u in data) + (data.count(v) + 1) / 2
            z.append(normal.inv_cdf((rank - 0.375) / (len(data) + 0.25)))
        return np.array(z).reshape(arr.shape)

    def direct(arr):
        m, n = arr.shape
        means = arr.mean(axis=1)
        w = sum(sum((row - mu) ** 2) for row, mu in zip(arr, means, strict=True)) / (m * (n - 1))
        v = (n - 1) * w / n + sum((means - means.mean()) ** 2) / (m - 1)
        rho = [1.0]
        for lag in range(1, n):
            cov = (
                sum((x[t] - mu) * (x[t + lag] - mu) for x, mu in zip(arr, means, strict=True) for t in range(n - lag))
                / arr.size
            )
            rho.append(1 - (w - cov) / v)
        pairs = []
        for i in range(0, n - 1, 2):
            pair = rho[i] + rho[i + 1]
            if pair <= 0:
                break
            pairs.append(min(pairs[-1], pair) if pairs else pair)
        return np.sqrt(v / w), arr.size / max(1, 2 * sum(pairs) - 1)

    bulk, ess = direct(ranks(halves))
    folded, _ = direct(ranks(abs(halves - np.median(halves))))
    _, raw = direct(halves)
    assert diagnostics(values) == pytest.approx(
        dict(rhat=max(bulk, folded), bulk_ess=ess, mean_ess=raw, mcse=values.std(ddof=1) / np.sqrt(raw)),
        abs=1e-12,
        rel=1e-12,
    )


def test_diagnostics_detect_stuck_location_and_scale():
    x = np.random.default_rng(3).normal(size=(3, 2048))
    healthy = diagnostics(x)
    assert healthy["rhat"] < 1.01 and healthy["bulk_ess"] > 400
    assert diagnostics(x + np.arange(3)[:, None] * 4)["rhat"] > 1.5
    assert diagnostics(x * (10.0 ** np.arange(3))[:, None])["rhat"] > 1.2
    for bad in [x[:1], x[:, :4], x * np.nan, np.ones_like(x)]:
        with pytest.raises(ValueError):
            diagnostics(bad)


def test_matched_independent_prefixes_only():
    rng = np.random.default_rng(7)
    runs = []
    for seed in (1, 3, 7):
        curve = [
            dict(
                step=i + 5,
                wall_s=i + 1,
                cpu_s=i + 1,
                peak_rss_kib=100,
                rmse=1 + seed / (i + 1),
                draw_mean=rng.normal(),
                draw_rmse=rng.uniform(),
            )
            for i in range(16)
        ]
        runs.append(
            dict(
                method="bayes",
                trial=dict(iterations=20, retained=16),
                seed=seed,
                curve=curve,
                dataset="toy",
                split_seed=1103,
                input_hashes=["x"],
                train_hash="a",
                validation_hash="b",
                revision="rev",
                myfm="0.4.0",
                wall_s=17,
                cpu_s=17,
                peak_rss_kib=100,
            )
        )
    result = analyze(runs, [8, 16])
    assert result["prefixes"][0]["paired_change"] is None
    assert result["prefixes"][1]["paired_change"] == pytest.approx([-1 / 16, -3 / 16, -7 / 16])
    selected = stability(runs, 19)
    assert selected["retained"] == 15 and not selected["stable"]
    assert selected["paired_change"] == pytest.approx([seed * (1 / 15 - 1 / 7) for seed in (1, 3, 7)])
    for key in ("draw_mean", "draw_rmse"):
        equal = [[p[key] for p in (r["curve"][:7] + r["curve"][8:15])] for r in runs]
        assert selected[key] == diagnostics(equal)
        for r in runs:
            r["curve"][15][key] += 10
    assert stability(runs, 19) == selected
    assert stability(runs, 11)["stable"] is None
    assert stability(runs[:1], 19)["stable"] is None
    with pytest.raises(ValueError, match="outside"):
        stability(runs, 21)
    for bad in ([8, 18], [8, 8], [-8, 8], []):
        with pytest.raises(ValueError):
            analyze(runs, bad)
    with pytest.raises(ValueError, match="independent"):
        analyze([runs[0], runs[0]], [8])
    runs[1]["train_hash"] = "other"
    with pytest.raises(ValueError, match="unmatched"):
        analyze(runs, [8])
