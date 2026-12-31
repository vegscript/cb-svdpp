from dataclasses import replace

import numpy as np
import pytest

from scripts.classic_study import Trial, fingerprint
from scripts.cluster_control import ablation, permute
from tests.unit.test_implicit_blocks import fixture_model


def test_permutations_preserve_label_counts_and_separate_streams():
    ids = np.repeat(np.arange(7, dtype=np.int32), np.arange(1, 8))
    groups = ids, ids.copy()
    samples = [array for j in range(3) for array in permute(groups, 7, j)]
    assert len({fingerprint(a) for a in [ids, *samples]}) == 7
    for sample in samples:
        np.testing.assert_array_equal(np.bincount(sample), np.bincount(ids))
    np.testing.assert_array_equal(permute(groups, 7, 0), samples[:2])


@pytest.mark.parametrize("order", ["rating", "user"])
def test_fixed_ablation_matches_ordinary_fits_and_zero_trajectory(order, monkeypatch):
    template, data = fixture_model(0.08, "float32", 8, 0.03)
    trial = Trial(rank=8, epochs=3, users=2, items=3, induction_epochs=2, restarts=1, sgd_order=order, alpha=0.08)
    # Use known assignments including a cold user. Keep ordinary initialization and SGD.
    original = Trial.model

    def fixed(self, train, seed):
        model = original(replace(self, alpha=0), train, seed)
        if self.alpha:
            template.config = replace(model.config, alpha=self.alpha)
            return template
        return model

    monkeypatch.setattr(Trial, "model", fixed)
    report = ablation(data, data, trial, 3)
    for key, spec in (("learned", trial), ("zero", replace(trial, alpha=0))):
        model = spec.model(data, 3).fit(data, validation=data)
        assert report[key]["rmse"] == model.validation_rmse
        assert report[key]["raw_hash"] == fingerprint(model.predict_dataset(data, clip=False))
    assert len(report["zero"]["states"]) == 3
    assert len(report["permuted"]) == 3
    last = report["learned"]["rmse"][-1]
    assert report["minus_zero"] == last - report["zero"]["rmse"][-1]
    assert report["minus_permuted"] == last - sum(row["rmse"][-1] for row in report["permuted"]) / 3
    for invalid in [replace(trial, alpha=0), replace(trial, legacy=True)]:
        with pytest.raises(ValueError, match="positive alpha"):
            ablation(data, data, invalid, 3)
