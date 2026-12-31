"""Average raw Gibbs scores on fixed pairs without storing the whole chain."""

from dataclasses import replace

import numpy as np

from scripts.classic_study import design


def posterior_mean(trial, train, target, seed, *, observe=None):
    """Call observe(iteration, draw scores, running mean) after each retained draw."""
    model = trial.model(seed)
    features = design(target)
    total = np.zeros(len(target), dtype=np.float64)
    burn = trial.iterations - trial.retained
    completed = 0

    def accumulate(index, draw, hyper, history):
        nonlocal completed
        if index != completed:
            raise ValueError("unexpected Gibbs iteration")
        completed += 1
        if completed > burn:
            scores = draw.predict_score(features, [])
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
