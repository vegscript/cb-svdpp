"""Average raw Gibbs scores on fixed pairs without storing the whole chain."""

from dataclasses import replace

import numpy as np

from recsys_lab import _native
from scripts.classic_study import design


def score_draw(draw, users, items, n_users):
    """Two active features per row, with the item columns following the users."""
    bias = draw.w
    factors = np.ascontiguousarray(draw.V)
    return _native.score_pairs(
        users, items, draw.w0, bias[:n_users], bias[n_users:], factors[:n_users], factors[n_users:]
    )


def draw_scorer(trial, train, target):
    if (train.n_users, train.n_items) != (target.n_users, target.n_items):
        raise ValueError("inconsistent Gibbs feature dimensions")
    if (
        trial.rank in (32, 64, 96, 128, 192, 256)
        and target.base_user_ids.dtype == target.base_item_ids.dtype == np.int32
    ):
        rows = target.row_indices
        if rows is not None and len(rows) and (rows.min() < 0 or rows.max() >= len(target.base_user_ids)):
            raise ValueError("invalid Gibbs target row")
        users, items = np.ascontiguousarray(target.user_ids), np.ascontiguousarray(target.item_ids)
        return lambda draw: score_draw(draw, users, items, train.n_users)
    features = design(target)
    return lambda draw: draw.predict_score(features, [])


def posterior_mean(trial, train, target, seed, *, observe=None):
    """Call observe(iteration, draw scores, running mean) after each retained draw."""
    model = trial.model(seed)
    score = draw_scorer(trial, train, target)
    total = np.zeros(len(target), dtype=np.float64)
    burn = trial.iterations - trial.retained
    completed = 0

    def accumulate(index, draw, hyper, history):
        nonlocal completed
        if index != completed:
            raise ValueError("unexpected Gibbs iteration")
        completed += 1
        if completed > burn:
            scores = score(draw)
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite Gibbs score")
            total[:] += scores
            if observe is not None:
                observe(completed, scores, total / (completed - burn))
        return False, None

    # n_kept_samples controls predictor storage, not which callbacks run.
    replace(trial, retained=1).fit(model, train, design(train), callback=accumulate)
    if completed != trial.iterations:
        raise ValueError("incomplete Gibbs chain")
    return total / trial.retained
