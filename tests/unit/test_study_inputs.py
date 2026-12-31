import numpy as np
import pytest

from recsys_lab.data.processed import RatingsData
from recsys_lab.data.splitters import random_split_with_train_coverage
from scripts.study_inputs import check_first_occurrences, inputs, partitions, verify


def fixture(seed):
    rng = np.random.default_rng(seed)
    users = rng.integers(10, size=203, dtype=np.int32)
    items = rng.integers(15, size=203, dtype=np.int32)
    # Force both new endpoints together, then a later row sharing one of them.
    tail = np.random.default_rng(seed).permutation(len(users))[-3:]
    users[tail] = [10, 10, 10]
    items[tail] = [15, 16, 15]
    data = RatingsData(
        user_ids=users,
        item_ids=items,
        ratings=np.ones(len(users), np.float32),
        n_users=11,
        n_items=17,
        name="fixture",
        rating_min=1,
        rating_max=5,
        source_manifest_path="unused",
    )
    return data, random_split_with_train_coverage(data, seed=seed)


@pytest.mark.parametrize("seed", [1103, 2909, 4153])
def test_first_occurrences_match_sequential_coverage_without_reading_test_labels(seed):
    data, split = fixture(seed)
    check_first_occurrences(data, split, seed)
    frozen = {data.name: dict(arrays=inputs(data), splits={str(seed): partitions(split)})}
    assert verify(data, split, seed, frozen) == inputs(data)["input_hashes"]
    assert split.test._materialized_ratings is None
    assert split.test._materialized_user_ids is split.test._materialized_item_ids is None
    tail = np.random.default_rng(seed).permutation(len(data))[-3:]
    np.testing.assert_array_equal(split.train.row_indices[-2:], tail[:2])
    assert split.test.row_indices[-1] == tail[-1]
    with pytest.raises(ValueError, match="unregistered"):
        verify(data, split, 42, frozen)
    data.base_ratings[0] = 2
    with pytest.raises(ValueError, match="unregistered"):
        verify(data, split, seed, frozen)


@pytest.mark.parametrize("name", ["train", "validation", "test"])
def test_same_size_reordering_is_not_the_same_split(name):
    data, split = fixture(2909)
    frozen = {data.name: dict(arrays=inputs(data), splits={"2909": partitions(split)})}
    ids = getattr(split, name).row_indices
    ids[:2] = ids[:2][::-1]
    with pytest.raises(ValueError, match="first-occurrence"):
        check_first_occurrences(data, split, 2909)
    with pytest.raises(ValueError, match="row order"):
        verify(data, split, 2909, frozen)
