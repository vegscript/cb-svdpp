from __future__ import annotations

from typing import Callable

import numpy as np


def build_unique_user_context_batch(
    *,
    user_ids: np.ndarray,
    context_dim: int,
    build_user_context: Callable[[int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users = np.asarray(user_ids, dtype=np.int64)
    unique_users, inverse = np.unique(users, return_inverse=True)
    contexts = np.empty((unique_users.shape[0], context_dim), dtype=np.float64)

    for position, user_id in enumerate(unique_users):
        contexts[position] = np.asarray(build_user_context(int(user_id)), dtype=np.float64)

    return users, inverse.astype(np.int64, copy=False), contexts


def build_user_context_cache(
    *,
    n_users: int,
    context_dim: int,
    build_user_context: Callable[[int], np.ndarray],
) -> np.ndarray:
    cache = np.empty((n_users, context_dim), dtype=np.float64)
    for user_id in range(n_users):
        cache[user_id] = np.asarray(build_user_context(user_id), dtype=np.float64)
    return cache


def score_pairs(
    users: np.ndarray,
    items: np.ndarray,
    mean: float,
    user_bias: np.ndarray,
    item_bias: np.ndarray,
    contexts: np.ndarray,
    factors: np.ndarray,
) -> np.ndarray:
    """Bound each gathered factor block to 1 MiB while preserving NumPy's row reductions."""
    block = max(1, (1 << 20) // (contexts.shape[1] * contexts.itemsize))
    scores = np.empty(len(users), np.float64)
    for start in range(0, len(users), block):
        u, i = users[start : start + block], items[start : start + block]
        products = contexts[u]
        products *= factors[i]
        scores[start : start + block] = (
            mean
            + user_bias[u].astype(contexts.dtype, copy=False)
            + item_bias[i].astype(contexts.dtype, copy=False)
            + products.sum(axis=1)
        )
    return scores
