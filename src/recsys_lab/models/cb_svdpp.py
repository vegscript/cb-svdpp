from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from recsys_lab._native import block_epoch as _block_epoch
from recsys_lab._native import contexts as _contexts
from recsys_lab._native import epoch as _epoch
from recsys_lab._native import group_order as _group_order
from recsys_lab._native import score_pairs as _score_pairs
from recsys_lab.data.histories import (
    UserClusterCountIndex,
    UserHistoryIndex,
    build_user_cluster_count_index,
    build_user_history_index,
    checked_ids,
    validate_user_cluster_count_index,
    validate_user_history_index,
)
from recsys_lab.data.processed import RatingsData
from recsys_lab.metrics import rmse
from recsys_lab.models.inference import build_user_context_cache, score_pairs


def _check_history_order(ptr: np.ndarray, items: np.ndarray) -> None:
    # Only adjacent items inside the same row must increase. Both endpoints
    # are sentinels, so even repeated offsets for empty rows can be masked.
    invalid = np.empty(len(items) + 1, dtype=bool)
    np.less_equal(items[1:], items[:-1], out=invalid[1:-1])
    invalid[ptr] = False
    if invalid.any():
        raise ValueError("expected sorted unique history items")


@dataclass(frozen=True, slots=True)
class CBSVDppConfig:
    latent_dim: int = 50
    epochs: int = 20
    learning_rate: float = 0.01
    lambda_b: float = 0.02
    lambda_p: float = 0.02
    lambda_q: float = 0.02
    lambda_y: float = 0.02
    lambda_pC: float = 0.02
    lambda_qC: float = 0.02
    lambda_yC: float = 0.02
    alpha: float = 0.10
    seed: int = 42
    legacy_rng: bool = False
    init_std: float = 0.1
    dtype: str = "float32"
    implicit_policy: str = "ratings_as_implicit"
    sgd_order: str = "rating"
    rate_decay: float = 1.0


class CBSVDppRecommender:
    def __init__(
        self,
        config: CBSVDppConfig,
        *,
        user_clusters: np.ndarray,
        item_clusters: np.ndarray,
        n_user_clusters: int,
        n_item_clusters: int,
        inference_threads: int = 1,
    ) -> None:
        self.inference_threads = inference_threads
        self.config = config
        self.is_fitted = False
        self.user_clusters = checked_ids(user_clusters, n_user_clusters)
        self.item_clusters = checked_ids(item_clusters, n_item_clusters)
        self.n_user_clusters = int(n_user_clusters)
        self.n_item_clusters = int(n_item_clusters)
        self.global_mean = 0.0
        self.user_bias: np.ndarray | None = None
        self.item_bias: np.ndarray | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.implicit_factors: np.ndarray | None = None
        self.user_cluster_factors: np.ndarray | None = None
        self.item_cluster_factors: np.ndarray | None = None
        self.implicit_cluster_factors: np.ndarray | None = None
        self.user_histories: UserHistoryIndex | None = None
        self.user_cluster_histories: UserClusterCountIndex | None = None
        self.rating_min = 0.0
        self.rating_max = 0.0
        self.epoch_durations_seconds: list[float] = []
        self.validation_rmse: list[float] = []
        self.validation_cpu_seconds = 0.0
        self._user_context_cache: np.ndarray | None = None
        self._mixed_item_factors_cache: np.ndarray | None = None

    training_backend_effective = "cpp23"

    @property
    def inference_threads(self) -> int:
        """Native validation and prediction workers, including the calling thread."""
        return self._inference_threads

    @inference_threads.setter
    def inference_threads(self, count: int) -> None:
        if type(count) is not int or not 1 <= count <= 20:
            raise ValueError("inference_threads must be an integer from 1 to 20")
        self._inference_threads = count

    def _parameter_dtype(self) -> np.dtype:
        if self.config.dtype not in {"float32", "float64"}:
            raise ValueError("cb_svdpp dtype must be 'float32' or 'float64'")
        return np.dtype(self.config.dtype)

    def _validate_config(self) -> None:
        for name, value in asdict(self.config).items():
            if name.startswith("lambda_") or name in ("init_std", "learning_rate"):
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be finite and nonnegative")
        if self.config.epochs < 0 or self.config.latent_dim <= 0 or self.config.learning_rate <= 0:
            raise ValueError("epochs must be nonnegative, latent_dim and learning_rate must be positive")
        if not 0 < self.config.rate_decay <= 1:
            raise ValueError("rate_decay must be in (0, 1]")
        if self.config.sgd_order not in ("rating", "user"):
            raise ValueError("sgd_order must be 'rating' or 'user'")
        if self.config.implicit_policy != "ratings_as_implicit":
            raise ValueError("only implicit_policy='ratings_as_implicit' is currently supported")
        if not 0.0 <= self.config.alpha <= 1.0:
            raise ValueError("alpha must be in the closed interval [0, 1]")

    def _validate_contracts(self, data: RatingsData) -> None:
        self._validate_config()
        if (
            not len(data)
            or not np.isfinite([data.rating_min, data.rating_max]).all()
            or data.rating_min > data.rating_max
        ):
            raise ValueError("expected nonempty training data with finite ordered rating bounds")
        rows = data.row_indices
        if rows is not None and (rows.min() < 0 or rows.max() >= len(data.base_ratings)):
            raise ValueError("invalid training row")
        if self.user_clusters.shape != (data.n_users,):
            raise ValueError("user cluster assignments do not match dataset n_users")
        if self.item_clusters.shape != (data.n_items,):
            raise ValueError("item cluster assignments do not match dataset n_items")

    def fit(
        self,
        data: RatingsData,
        *,
        validation: RatingsData | None = None,
        on_validation: Callable[[int, float], None] | None = None,
        checkpoint: Path | None = None,
        user_histories: UserHistoryIndex | None = None,
        user_cluster_histories: UserClusterCountIndex | None = None,
    ) -> "CBSVDppRecommender":
        self.is_fitted = False
        self._validate_contracts(data)
        if on_validation is not None and validation is None:
            raise ValueError("on_validation requires validation data")
        rng = np.random.default_rng(self.config.seed)
        # Historical runs shared one stream. New runs pair shuffles across ranks and cluster counts.
        cluster_rng = rng if self.config.legacy_rng else np.random.default_rng([self.config.seed, 1])
        shuffle = rng if self.config.legacy_rng else np.random.default_rng([self.config.seed, 2])
        parameter_dtype = self._parameter_dtype()

        user_ids = checked_ids(data.base_user_ids, data.n_users)
        item_ids = checked_ids(data.base_item_ids, data.n_items)
        self.global_mean = data.effective_ratings_mean()
        if not np.isfinite(self.global_mean):
            raise ValueError("non-finite training mean")
        self.rating_min = data.rating_min
        self.rating_max = data.rating_max
        self.user_bias = np.zeros(data.n_users, dtype=parameter_dtype)
        self.item_bias = np.zeros(data.n_items, dtype=parameter_dtype)
        self.user_factors = rng.normal(0.0, self.config.init_std, size=(data.n_users, self.config.latent_dim)).astype(
            parameter_dtype, copy=False
        )
        self.item_factors = rng.normal(0.0, self.config.init_std, size=(data.n_items, self.config.latent_dim)).astype(
            parameter_dtype, copy=False
        )
        self.implicit_factors = rng.normal(
            0.0, self.config.init_std, size=(data.n_items, self.config.latent_dim)
        ).astype(parameter_dtype, copy=False)
        self.user_cluster_factors = cluster_rng.normal(
            0.0, self.config.init_std, size=(self.n_user_clusters, self.config.latent_dim)
        ).astype(parameter_dtype, copy=False)
        self.item_cluster_factors = cluster_rng.normal(
            0.0, self.config.init_std, size=(self.n_item_clusters, self.config.latent_dim)
        ).astype(parameter_dtype, copy=False)
        self.implicit_cluster_factors = cluster_rng.normal(
            0.0, self.config.init_std, size=(self.n_item_clusters, self.config.latent_dim)
        ).astype(parameter_dtype, copy=False)
        if user_histories is None:
            self.user_histories = build_user_history_index(data, dtype=self.config.dtype)
        else:
            validate_user_history_index(user_histories, n_users=data.n_users)
            self.user_histories = user_histories
        if user_cluster_histories is None:
            self.user_cluster_histories = build_user_cluster_count_index(
                self.user_histories,
                self.item_clusters,
                n_clusters=self.n_item_clusters,
            )
        else:
            validate_user_cluster_count_index(user_cluster_histories, n_users=data.n_users)
            self.user_cluster_histories = user_cluster_histories

        order = data.training_row_indices()
        ratings = np.ascontiguousarray(data.base_ratings, dtype=parameter_dtype)
        self.epoch_durations_seconds = []
        self.validation_rmse = []
        self.validation_cpu_seconds = 0.0  # Only work done during this fit, including on resume.
        self._user_context_cache = None
        self._mixed_item_factors_cache = None

        completed = 0
        if checkpoint is not None:
            signature = self._training_signature(data, validation)
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as state:
                    if state["signature"].item() != signature:
                        raise ValueError("checkpoint belongs to a different training problem")
                    for name in self._shapes():
                        setattr(self, name, state[name])
                    self._check_parameters()
                    self.validation_rmse = state["curve"].tolist()
                    self.epoch_durations_seconds = state["seconds"].tolist()
                completed = len(self.epoch_durations_seconds)
                if completed > self.config.epochs or len(self.validation_rmse) != (completed if validation else 0):
                    raise ValueError("inconsistent checkpoint progress")
                # Recreate the permutation and generator together, including the legacy stream.
                for _ in range(completed):
                    shuffle.shuffle(order)

        for epoch in range(completed, self.config.epochs):
            epoch_started = perf_counter()
            shuffle.shuffle(order)
            if self.config.sgd_order == "user":
                # Preserve the shared rating shuffle, including across checkpoint replay.
                rng_order = np.random.default_rng([self.config.seed, 3, epoch])
                priority = rng_order.permutation(data.n_users)
                grouped = _group_order(order, user_ids, priority)
                _block_epoch(self, grouped, user_ids, item_ids, ratings, epoch)
                del grouped
            else:
                _epoch(self, order, user_ids, item_ids, ratings, epoch)
            self.epoch_durations_seconds.append(perf_counter() - epoch_started)
            if validation is not None:
                validation_start = process_time()
                self._user_context_cache = None
                self._mixed_item_factors_cache = None
                predictions = self._score(validation.user_ids, validation.item_ids, clip=True)
                self.validation_rmse.append(rmse(validation.ratings, predictions))
                self.validation_cpu_seconds += process_time() - validation_start
                if on_validation is not None:
                    on_validation(epoch + 1, self.validation_rmse[-1])
            if checkpoint is not None:
                temporary = checkpoint.with_name(checkpoint.name + ".tmp")
                with temporary.open("wb") as stream:
                    np.savez(
                        stream,
                        signature=signature,
                        curve=self.validation_rmse,
                        seconds=self.epoch_durations_seconds,
                        **{name: getattr(self, name) for name in self._shapes()},
                    )
                temporary.replace(checkpoint)

        self._check_parameters()
        self.is_fitted = True
        return self

    def _training_signature(self, train: RatingsData, validation: RatingsData | None) -> str:
        digest = hashlib.sha256(repr((self.config, self._shapes(), np.__version__)).encode())

        def include(array: np.ndarray) -> None:
            digest.update(repr((array.dtype.str, array.shape)).encode())
            digest.update(np.ascontiguousarray(array))

        for split in (train, validation):
            if split is not None:
                digest.update(repr((split.rating_min, split.rating_max)).encode())
                for values in (split.base_user_ids, split.base_item_ids, split.base_ratings, split.row_indices):
                    if values is not None:
                        include(values)
        include(self.user_clusters)
        include(self.item_clusters)
        assert self.user_histories is not None and self.user_cluster_histories is not None
        h, g = self.user_histories, self.user_cluster_histories
        for array in (h.indptr, h.item_indices, h.norms, g.indptr, g.cluster_ids, g.counts):
            include(array)
        return digest.hexdigest()

    def _shapes(self) -> dict[str, tuple[int, ...]]:
        u, i, k = len(self.user_clusters), len(self.item_clusters), self.config.latent_dim
        return {
            "user_bias": (u,),
            "item_bias": (i,),
            "user_factors": (u, k),
            "item_factors": (i, k),
            "implicit_factors": (i, k),
            "user_cluster_factors": (self.n_user_clusters, k),
            "item_cluster_factors": (self.n_item_clusters, k),
            "implicit_cluster_factors": (self.n_item_clusters, k),
        }

    def _check_parameters(self) -> None:
        for name, shape in self._shapes().items():
            values = getattr(self, name)
            if values.shape != shape or values.dtype != self._parameter_dtype() or not np.isfinite(values).all():
                raise ValueError(f"invalid {name}")

    def save(self, path: Path) -> None:
        """Save the fitted predictor. Caches and derived history statistics are rebuilt on load."""
        if not self.is_fitted or self.user_histories is None:
            raise RuntimeError("cb_svdpp is not fitted")
        with Path(path).open("wb") as stream:
            np.savez(
                stream,
                version=1,
                config=json.dumps(asdict(self.config)),
                mean=self.global_mean,
                bounds=[self.rating_min, self.rating_max],
                user_clusters=self.user_clusters,
                item_clusters=self.item_clusters,
                indptr=self.user_histories.indptr,
                items=self.user_histories.item_indices,
                **{name: getattr(self, name) for name in self._shapes()},
            )

    @classmethod
    def load(cls, path: Path) -> CBSVDppRecommender:
        with np.load(path, allow_pickle=False) as archive:
            if archive["version"].item() != 1:
                raise ValueError("unsupported CB-SVD++ format")
            pc, qc = archive["user_cluster_factors"], archive["item_cluster_factors"]
            model = cls(
                CBSVDppConfig(**json.loads(archive["config"].item())),
                user_clusters=archive["user_clusters"],
                item_clusters=archive["item_clusters"],
                n_user_clusters=len(pc),
                n_item_clusters=len(qc),
            )
            model._validate_config()
            model.global_mean = float(archive["mean"].item())
            model.rating_min, model.rating_max = map(float, archive["bounds"])
            if (
                not np.isfinite([model.global_mean, model.rating_min, model.rating_max]).all()
                or model.rating_min > model.rating_max
            ):
                raise ValueError("invalid rating metadata")
            model.user_cluster_factors, model.item_cluster_factors = pc, qc
            for name in model._shapes():
                if getattr(model, name) is None:
                    setattr(model, name, archive[name])
            model._check_parameters()
            ptr, items = archive["indptr"], checked_ids(archive["items"], len(model.item_clusters))
        if (
            ptr.dtype != np.int64
            or ptr.shape != (len(model.user_clusters) + 1,)
            or ptr[0] != 0
            or ptr[-1] != len(items)
            or np.any(ptr[1:] < ptr[:-1])
        ):
            raise ValueError("invalid history offsets")
        counts = np.diff(ptr)
        if np.any(counts > len(model.item_clusters)):
            raise ValueError("invalid history counts")
        _check_history_order(ptr, items)
        norms = np.zeros(len(counts), dtype=model._parameter_dtype())
        np.divide(1.0, np.sqrt(counts), out=norms, where=counts > 0)
        model.user_histories = UserHistoryIndex(ptr, items, counts.astype(np.int32), norms)
        model.user_cluster_histories = build_user_cluster_count_index(
            model.user_histories, model.item_clusters, n_clusters=model.n_item_clusters
        )
        model.is_fitted = True
        return model

    def _compute_user_context(self, user_id: int) -> np.ndarray:
        if (
            self.user_factors is None
            or self.implicit_factors is None
            or self.user_cluster_factors is None
            or self.implicit_cluster_factors is None
            or self.user_histories is None
            or self.user_cluster_histories is None
        ):
            raise RuntimeError("model parameters are not initialized")

        alpha = float(self.config.alpha)
        one_minus_alpha = 1.0 - alpha
        user_cluster_id = int(self.user_clusters[user_id])
        context = (
            one_minus_alpha * self.user_factors[user_id].astype(np.float64, copy=False)
            + alpha * self.user_cluster_factors[user_cluster_id].astype(np.float64, copy=False)
        ).copy()

        history_items = self.user_histories.items_for_user(user_id)
        history_clusters = self.user_cluster_histories.clusters_for_user(user_id)
        history_cluster_counts = self.user_cluster_histories.counts_for_user(user_id).astype(
            np.float64,
            copy=False,
        )
        implicit_norm = float(self.user_histories.norms[user_id])

        if history_items.size > 0:
            context += (
                implicit_norm
                * one_minus_alpha
                * np.sum(self.implicit_factors[history_items].astype(np.float64, copy=False), axis=0)
            )
        if history_clusters.size > 0:
            context += (
                implicit_norm
                * alpha
                * np.sum(
                    history_cluster_counts[:, None]
                    * self.implicit_cluster_factors[history_clusters].astype(np.float64, copy=False),
                    axis=0,
                )
            )

        return context

    def _ensure_user_context_cache(self) -> np.ndarray:
        if self.user_factors is None:
            raise RuntimeError("model parameters are not initialized")
        if self._user_context_cache is None:
            # For rank one NumPy can use a pairwise reduction along the contiguous axis.
            if self.user_factors.shape[1] == 1:
                self._user_context_cache = build_user_context_cache(
                    n_users=len(self.user_factors), context_dim=1, build_user_context=self._compute_user_context
                )
            else:
                self._user_context_cache = _contexts(self, self.user_factors, self.inference_threads)
        return self._user_context_cache

    def _ensure_mixed_item_factors_cache(self) -> np.ndarray:
        if self.item_factors is None or self.item_cluster_factors is None:
            raise RuntimeError("model parameters are not initialized")
        if self._mixed_item_factors_cache is None:
            alpha = float(self.config.alpha)
            one_minus_alpha = 1.0 - alpha
            self._mixed_item_factors_cache = one_minus_alpha * self.item_factors.astype(
                np.float64, copy=False
            ) + alpha * self.item_cluster_factors[self.item_clusters].astype(np.float64, copy=False)
        return self._mixed_item_factors_cache

    def _user_context(self, user_id: int) -> np.ndarray:
        return self._ensure_user_context_cache()[user_id]

    def predict(self, user_id: int, item_id: int, *, clip: bool = True) -> float:
        return float(self.predict_many(np.array([user_id]), np.array([item_id]), clip=clip)[0])

    def predict_many(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        *,
        clip: bool = True,
    ) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("cb_svdpp is not fitted")
        return self._score(user_ids, item_ids, clip=clip)

    def _score(self, user_ids: np.ndarray, item_ids: np.ndarray, *, clip: bool) -> np.ndarray:
        if (
            self.user_bias is None
            or self.item_bias is None
            or self.item_factors is None
            or self.item_cluster_factors is None
            or self.user_factors is None
        ):
            raise RuntimeError("model parameters are not initialized")

        users = checked_ids(user_ids, len(self.user_clusters))
        items = checked_ids(item_ids, len(self.item_clusters))
        if users.shape != items.shape:
            raise ValueError("expected paired user and item IDs")
        # Match the NumPy reduction tree at the supported study ranks.
        rank = self.user_factors.shape[1]
        args = (
            users,
            items,
            self.global_mean,
            self.user_bias,
            self.item_bias,
            self._ensure_user_context_cache(),
            self._ensure_mixed_item_factors_cache(),
        )
        if 0 < rank <= 256 and rank % 8 == 0:
            predictions = _score_pairs(*args, self.inference_threads)
        else:
            predictions = score_pairs(*args)
        if clip:
            np.clip(predictions, self.rating_min, self.rating_max, out=predictions)
        return predictions

    def predict_dataset(self, data: RatingsData, *, clip: bool = True) -> np.ndarray:
        return self.predict_many(data.user_ids, data.item_ids, clip=clip)
