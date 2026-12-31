from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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


def build_user_cluster_count_index(
    history_index: UserHistoryIndex,
    item_clusters: np.ndarray,
    *,
    n_clusters: int,
) -> UserClusterCountIndex:
    if n_clusters <= 0:
        raise ValueError("n_clusters must be positive")

    item_cluster_ids = np.asarray(item_clusters, dtype=np.int32)
    if item_cluster_ids.ndim != 1:
        raise ValueError("item_clusters must be a 1D array")

    n_users = history_index.counts.shape[0]
    user_cluster_lists: list[np.ndarray] = []
    user_count_lists: list[np.ndarray] = []
    indptr = np.zeros(n_users + 1, dtype=np.int64)
    running_total = 0

    for user_id in range(n_users):
        items = history_index.items_for_user(user_id)
        if items.size == 0:
            user_cluster_lists.append(np.empty(0, dtype=np.int32))
            user_count_lists.append(np.empty(0, dtype=np.int32))
            indptr[user_id + 1] = running_total
            continue

        cluster_counts = np.bincount(
            item_cluster_ids[items].astype(np.int64, copy=False),
            minlength=n_clusters,
        ).astype(np.int32, copy=False)
        active_clusters = np.flatnonzero(cluster_counts).astype(np.int32, copy=False)
        active_counts = cluster_counts[active_clusters].astype(np.int32, copy=False)

        user_cluster_lists.append(active_clusters)
        user_count_lists.append(active_counts)
        running_total += int(active_clusters.shape[0])
        indptr[user_id + 1] = running_total

    if running_total == 0:
        cluster_ids = np.empty(0, dtype=np.int32)
        counts = np.empty(0, dtype=np.int32)
    else:
        cluster_ids = np.concatenate(user_cluster_lists).astype(np.int32, copy=False)
        counts = np.concatenate(user_count_lists).astype(np.int32, copy=False)

    return UserClusterCountIndex(
        indptr=indptr,
        cluster_ids=cluster_ids,
        counts=counts,
    )
