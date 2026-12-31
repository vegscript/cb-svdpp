"""Fixed-step validation controls for learned cluster assignments."""

from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np

from recsys_lab.models.cb_svdpp import CBSVDppRecommender
from scripts.classic_study import fingerprint


def permute(assignments, seed, repetition):
    return tuple(
        np.random.default_rng([seed, 4, repetition, side]).permutation(ids) for side, ids in enumerate(assignments)
    )


def ablation(train, valid, trial, seed):
    if not 0 < trial.alpha <= 1 or trial.legacy or trial.epochs < 1:
        raise ValueError("need positive alpha, independent streams and at least one epoch")
    template = trial.model(train, seed)
    learned = template.user_clusters, template.item_clusters
    shuffled = [permute(learned, seed, j) for j in range(3)]

    def fit(groups, alpha):
        if groups is None:
            model = replace(trial, alpha=0).model(train, seed)
        else:
            model = CBSVDppRecommender(
                replace(template.config, alpha=alpha),
                user_clusters=groups[0],
                item_clusters=groups[1],
                n_user_clusters=trial.users,
                n_item_clusters=trial.items,
            )
        states = []

        def capture(step, error):
            digest = sha256()
            for name in ("user_bias", "item_bias", "user_factors", "item_factors", "implicit_factors"):
                digest.update(getattr(model, name))
            states.append(digest.hexdigest())

        model.fit(train, validation=valid, on_validation=capture if alpha == 0 else None)
        raw = model.predict_dataset(valid, clip=False)
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite ablation prediction")
        return dict(rmse=model.validation_rmse, raw_hash=fingerprint(raw), states=states)

    zero = fit(None, 0)
    for groups in (learned, shuffled[0]):
        if fit(groups, 0) != zero:
            raise ValueError("assignment changed the zero-alpha trajectory")
    actual = fit(learned, trial.alpha)
    controls = [fit(groups, trial.alpha) for groups in shuffled]
    final = actual["rmse"][-1]
    return dict(
        trial=asdict(trial),
        seed=seed,
        learned=actual,
        permuted=controls,
        zero=zero,
        assignment_hashes=[[fingerprint(ids) for ids in pair] for pair in [learned, *shuffled]],
        minus_permuted=final - float(np.mean([run["rmse"][-1] for run in controls])),
        minus_zero=final - zero["rmse"][-1],
    )
