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


@pytest.mark.parametrize("share_users", [False, True])
@pytest.mark.parametrize("share_items", [False, True])
@pytest.mark.parametrize("share_implicit", [False, True])
def test_private_rows_preserve_initial_scores_and_follow_their_own_gradient(share_users, share_items, share_implicit):
    from copy import deepcopy

    from recsys_lab import _native
    from scripts.check_sharing import copies
    from tests.support.cb_reference import loss_and_gradient, reference_epoch

    initial, data = fixture_model(0.08, "float64", 8, 0.03)
    expected = initial.predict_dataset(data, clip=False)
    model = copies(initial, share_users, share_items, share_implicit)
    labels = initial.item_clusters if share_implicit else np.arange(data.n_items)
    np.testing.assert_allclose(model.predict_dataset(data, clip=False), expected, atol=1e-12, rtol=0)
    if not share_users:
        np.testing.assert_array_equal(model.user_clusters, np.arange(data.n_users))
    if not share_items:
        np.testing.assert_array_equal(model.item_clusters, np.arange(data.n_items))
    if not share_implicit:
        assert model.user_cluster_histories.clusters_for_user(0).tolist() == [0, 1, 2, 3]
        assert model.user_cluster_histories.counts_for_user(0).tolist() == [1, 1, 1, 1]

    # The first three distinct items share a label. Compare data derivatives
    # after removing the single shrinkage term for each touched parameter.
    def implicit_gradient(state, row, assignment):
        _, grad = loss_and_gradient(state, 0, 0, data.ratings[0], implicit_labels=assignment)
        return grad["implicit_cluster_factors", row] - state.config.lambda_yC * state.implicit_cluster_factors[row]

    group = implicit_gradient(initial, 0, initial.item_clusters)
    summed = sum(implicit_gradient(model, j, labels) for j in range(1 if share_implicit else 3))
    np.testing.assert_allclose(summed, group, atol=2e-12, rtol=0)
    reference = deepcopy(model)
    for order in ([0], [1, 7, 3, 4, 5, 6, 2]):
        args = np.array(order, dtype=np.int64), data.user_ids, data.item_ids, data.ratings
        reference_epoch(reference, *args, implicit_labels=labels)
        _native.block_epoch(model, *args)
        for name in model._shapes():
            np.testing.assert_allclose(getattr(model, name), getattr(reference, name), atol=2e-12, rtol=0)
    np.testing.assert_array_equal(initial.predict_dataset(data, clip=False), expected)


def test_marginal_sharing_effects_split_interaction_equally():
    from scripts.check_sharing import effects

    # Main effects -0.02 and -0.03 with a joint offset of +0.01.
    np.testing.assert_allclose(effects(0.90, 0.87, 0.88, 0.86), [-0.015, -0.025, 0.01], atol=1e-14, rtol=0)


def test_split_item_effects_match_the_four_ordered_paths():
    from scripts.check_sharing import split_effects

    rng = np.random.default_rng(815)
    for cells in rng.normal(size=(20, 8)):
        contributions = np.zeros(3)
        for path in ((0, 1, 2), (0, 2, 1), (1, 2, 0), (2, 1, 0)):
            index = 0
            for axis in path:
                new = index + (4 >> axis)
                contributions[axis] += cells[new] - cells[index]
                index = new
        np.testing.assert_allclose(split_effects(*cells), contributions / 4, rtol=0, atol=1e-14)


def test_separate_item_replay_preserves_the_original_four_trajectories():
    from scripts.check_sharing import replay

    model, data = fixture_model(0.08, "float64", 8, 0.03)
    joint = list(replay(model, data, data, 3))
    separate = np.array(list(replay(model, data, data, 3, separate=True)))
    assert separate.shape == (3, 8)
    np.testing.assert_array_equal(joint, separate[:, [0, 3, 4, 7]])
