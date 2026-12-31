from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recsys_lab import _native
from recsys_lab.data.processed import RatingsData


@dataclass(frozen=True, slots=True)
class UserHistoryIndex:
    indptr: np.ndarray
    item_indices: np.ndarray
    counts: np.ndarray
    norms: np.ndarray

    def items_for_user(self, user_id: int) -> np.ndarray:
        start = int(self.indptr[user_id])
        end = int(self.indptr[user_id + 1])
        return self.item_indices[start:end]


@dataclass(frozen=True, slots=True)
class UserExplicitFeedbackIndex:
    indptr: np.ndarray
    item_indices: np.ndarray
    ratings: np.ndarray
    counts: np.ndarray
    norms: np.ndarray

    def items_for_user(self, user_id: int) -> np.ndarray:
        start = int(self.indptr[user_id])
        end = int(self.indptr[user_id + 1])
        return self.item_indices[start:end]

    def ratings_for_user(self, user_id: int) -> np.ndarray:
        start = int(self.indptr[user_id])
        end = int(self.indptr[user_id + 1])
        return self.ratings[start:end]


@dataclass(frozen=True, slots=True)
class UserClusterCountIndex:
    indptr: np.ndarray
    cluster_ids: np.ndarray
    counts: np.ndarray

    def clusters_for_user(self, user_id: int) -> np.ndarray:
        start = int(self.indptr[user_id])
        end = int(self.indptr[user_id + 1])
        return self.cluster_ids[start:end]

    def counts_for_user(self, user_id: int) -> np.ndarray:
        start = int(self.indptr[user_id])
        end = int(self.indptr[user_id + 1])
        return self.counts[start:end]


def validate_user_history_index(
    history_index: UserHistoryIndex,
    *,
    n_users: int,
    name: str = "user_history_index",
) -> None:
    if history_index.indptr.shape != (n_users + 1,):
        raise ValueError(f"{name}.indptr must have shape ({n_users + 1},)")
    if history_index.counts.shape != (n_users,):
        raise ValueError(f"{name}.counts must have shape ({n_users},)")
    if history_index.norms.shape != (n_users,):
        raise ValueError(f"{name}.norms must have shape ({n_users},)")
    if history_index.item_indices.ndim != 1:
        raise ValueError(f"{name}.item_indices must be 1D")
    if int(history_index.indptr[-1]) != int(history_index.item_indices.shape[0]):
        raise ValueError(f"{name}.indptr[-1] must match item_indices length")


def validate_user_explicit_feedback_index(
    explicit_feedback_index: UserExplicitFeedbackIndex,
    *,
    n_users: int,
    name: str = "explicit_feedback_index",
) -> None:
    if explicit_feedback_index.indptr.shape != (n_users + 1,):
        raise ValueError(f"{name}.indptr must have shape ({n_users + 1},)")
    if explicit_feedback_index.counts.shape != (n_users,):
        raise ValueError(f"{name}.counts must have shape ({n_users},)")
    if explicit_feedback_index.norms.shape != (n_users,):
        raise ValueError(f"{name}.norms must have shape ({n_users},)")
    if explicit_feedback_index.item_indices.ndim != 1:
        raise ValueError(f"{name}.item_indices must be 1D")
    if explicit_feedback_index.ratings.ndim != 1:
        raise ValueError(f"{name}.ratings must be 1D")
    if explicit_feedback_index.item_indices.shape != explicit_feedback_index.ratings.shape:
        raise ValueError(f"{name}.item_indices and ratings must have identical shape")
    if int(explicit_feedback_index.indptr[-1]) != int(explicit_feedback_index.item_indices.shape[0]):
        raise ValueError(f"{name}.indptr[-1] must match item_indices length")


def validate_user_cluster_count_index(
    cluster_count_index: UserClusterCountIndex,
    *,
    n_users: int,
    name: str = "user_cluster_count_index",
) -> None:
    if cluster_count_index.indptr.shape != (n_users + 1,):
        raise ValueError(f"{name}.indptr must have shape ({n_users + 1},)")
    if cluster_count_index.cluster_ids.ndim != 1:
        raise ValueError(f"{name}.cluster_ids must be 1D")
    if cluster_count_index.counts.ndim != 1:
        raise ValueError(f"{name}.counts must be 1D")
    if cluster_count_index.cluster_ids.shape != cluster_count_index.counts.shape:
        raise ValueError(f"{name}.cluster_ids and counts must have identical shape")
    if int(cluster_count_index.indptr[-1]) != int(cluster_count_index.cluster_ids.shape[0]):
        raise ValueError(f"{name}.indptr[-1] must match cluster_ids length")


def build_user_history_index(
    data: RatingsData,
    *,
    dtype: str = "float32",
) -> UserHistoryIndex:
    if dtype not in {"float32", "float64"}:
        raise ValueError("history dtype must be 'float32' or 'float64'")
    if len(data) == 0:
        raise ValueError("cannot build user histories from empty ratings data")

    # An unsigned 64-bit key orders nonnegative (user, item) IDs lexicographically.
    # Sorting it in place avoids an int64 permutation and two reordered columns.
    pairs = np.empty(len(data), dtype=np.uint64)
    for start in range(0, len(data), 1 << 18):
        block = slice(start, start + (1 << 18))
        rows = block if data.row_indices is None else data.row_indices[block]
        users, items = data.base_user_ids[rows], data.base_item_ids[rows]
        if (
            users.dtype.kind not in "iu"
            or items.dtype.kind not in "iu"
            or users.min() < 0
            or users.max() >= min(data.n_users, 2**31)
            or items.min() < 0
            or items.max() >= min(data.n_items, 2**31)
        ):
            raise ValueError("history IDs outside int32 tables")
        pairs[block] = users
        pairs[block] <<= 32
        pairs[block] |= items.astype(np.uint64, copy=False)
    pairs.sort()
    if np.any(pairs[1:] == pairs[:-1]):
        pairs = pairs[np.r_[True, pairs[1:] != pairs[:-1]]]
    boundaries = np.arange(data.n_users + 1, dtype=np.uint64) << 32
    indptr = np.searchsorted(pairs, boundaries).astype(np.int64, copy=False)
    counts = np.diff(indptr).astype(np.int32)
    unique_items = pairs.astype(np.int32)

    norms = np.zeros(data.n_users, dtype=np.dtype(dtype))
    nonzero = counts > 0
    norms[nonzero] = 1.0 / np.sqrt(counts[nonzero].astype(np.float64))
    norms = norms.astype(np.dtype(dtype), copy=False)

    return UserHistoryIndex(
        indptr=indptr,
        item_indices=unique_items,
        counts=counts,
        norms=norms,
    )


def build_user_explicit_feedback_index(
    data: RatingsData,
    *,
    dtype: str = "float32",
) -> UserExplicitFeedbackIndex:
    if dtype not in {"float32", "float64"}:
        raise ValueError("explicit feedback dtype must be 'float32' or 'float64'")
    if len(data) == 0:
        raise ValueError("cannot build explicit feedback index from empty ratings data")

    if data.row_indices is None:
        selected_user_ids = data.base_user_ids
        selected_item_ids = data.base_item_ids
        selected_ratings = data.base_ratings
    else:
        selected_user_ids = data.base_user_ids[data.row_indices]
        selected_item_ids = data.base_item_ids[data.row_indices]
        selected_ratings = data.base_ratings[data.row_indices]

    order = np.lexsort((selected_item_ids.astype(np.int64), selected_user_ids.astype(np.int64)))
    sorted_users = selected_user_ids[order]
    sorted_items = selected_item_ids[order]
    sorted_ratings = selected_ratings[order]

    is_new_pair = np.ones(sorted_users.shape[0], dtype=bool)
    is_new_pair[1:] = (sorted_users[1:] != sorted_users[:-1]) | (sorted_items[1:] != sorted_items[:-1])

    unique_users = sorted_users[is_new_pair].astype(np.int32, copy=False)
    unique_items = sorted_items[is_new_pair].astype(np.int32, copy=False)
    unique_ratings = sorted_ratings[is_new_pair].astype(np.dtype(dtype), copy=False)

    counts = np.bincount(unique_users, minlength=data.n_users).astype(np.int32, copy=False)
    indptr = np.zeros(data.n_users + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts, dtype=np.int64)

    norms = np.zeros(data.n_users, dtype=np.dtype(dtype))
    nonzero = counts > 0
    norms[nonzero] = 1.0 / np.sqrt(counts[nonzero].astype(np.float64))
    norms = norms.astype(np.dtype(dtype), copy=False)

    return UserExplicitFeedbackIndex(
        indptr=indptr,
        item_indices=unique_items,
        ratings=unique_ratings,
        counts=counts,
        norms=norms,
    )


def checked_ids(values: np.ndarray, limit: int) -> np.ndarray:
    ids = np.asarray(values)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < limit <= 2**31:
        raise ValueError("expected one-dimensional integer IDs and a positive int32 address space")
    if ids.size and (ids.min() < 0 or ids.max() >= limit):
        raise ValueError("ID outside table")
    return np.ascontiguousarray(ids, dtype=np.int32)


def build_user_cluster_count_index(
    history_index: UserHistoryIndex,
    item_clusters: np.ndarray,
    *,
    n_clusters: int,
) -> UserClusterCountIndex:
    labels = checked_ids(item_clusters, n_clusters)
    validate_user_history_index(history_index, n_users=len(history_index.counts))
    if history_index.indptr.dtype.kind not in "iu":
        raise ValueError("history offsets must be integers")
    items = history_index.item_indices
    if items.dtype != np.int32:
        items = checked_ids(items, len(labels))
    if n_clusters > len(labels):
        # Sparse label spaces must not allocate a histogram up to the largest ID.
        original, inverse = np.unique(labels, return_inverse=True)
        labels = inverse.astype(np.int32)
        n_clusters = len(original)
    else:
        original = None
    ptr, ids, counts = _native.cluster_counts(
        np.ascontiguousarray(history_index.indptr, dtype=np.int64),
        np.ascontiguousarray(items),
        labels,
        n_clusters,
    )
    return UserClusterCountIndex(ptr, ids if original is None else original[ids], counts)
