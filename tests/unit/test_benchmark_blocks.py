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
