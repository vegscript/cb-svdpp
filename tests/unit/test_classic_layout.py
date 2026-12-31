from pathlib import Path

import numpy as np
import pytest

from recsys_lab.data.processed import RatingsData
from recsys_lab.data.splitters import random_split_with_train_coverage
from recsys_lab.models.inference import score_pairs


@pytest.mark.parametrize("seed", range(6))
def test_coverage_promotions_preserve_order(seed):
    rng = np.random.default_rng(seed)
    users, items = rng.integers(30, size=(2, 101), dtype=np.int32)
    data = RatingsData(
        user_ids=users,
        item_ids=items,
        ratings=np.ones(101),
        n_users=30,
        n_items=30,
        name="promotions",
        rating_min=1,
        rating_max=5,
        source_manifest_path=Path("toy"),
    )
    split = random_split_with_train_coverage(data, train_ratio=0.4, validation_ratio=0.2, seed=seed)
    order = np.random.default_rng(seed).permutation(len(data))
    train = list(order[:40])
    kept = []
    for row in order[40:]:
        if users[row] in users[train] and items[row] in items[train]:
            kept.append(row)
        else:
            train.append(row)
    for part, expected in zip((split.train, split.validation, split.test), (train, kept[:20], kept[20:]), strict=True):
        np.testing.assert_array_equal(part.row_indices, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bounded_prediction_matches_full_rank_gathers(dtype):
    rng = np.random.default_rng(42)
    users, items = rng.integers(100, size=(2, 6349), dtype=np.int32)
    bu, bi = rng.normal(size=(2, 100)).astype(np.float32)
    p, q = rng.normal(size=(2, 100, 97)).astype(dtype)
    expected = 3.25 + bu[users].astype(dtype) + bi[items].astype(dtype) + (p[users] * q[items]).sum(axis=1)
    np.testing.assert_array_equal(score_pairs(users, items, 3.25, bu, bi, p, q), expected)


def test_packed_history_includes_empty_rows_and_high_item_ids():
    from recsys_lab.data.histories import build_user_history_index

    data = RatingsData(
        user_ids=np.array([2, 0, 2, 0, 2]),
        item_ids=np.array([0, 2**31 - 1, 0, 7, 2**30]),
        ratings=np.ones(5),
        n_users=4,
        n_items=2**31,
        name="packed",
        rating_min=1,
        rating_max=5,
        source_manifest_path=Path("toy"),
    )
    history = build_user_history_index(data)
    np.testing.assert_array_equal(history.indptr, [0, 2, 2, 4, 4])
    np.testing.assert_array_equal(history.item_indices, [7, 2**31 - 1, 0, 2**30])
    data.base_item_ids[0] = -1
    with pytest.raises(ValueError, match="int32"):
        build_user_history_index(data)
