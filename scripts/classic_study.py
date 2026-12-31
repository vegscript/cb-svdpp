"""One reproducible validation curve or frozen evaluation per invocation."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from platform import machine, python_version
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from recsys_lab import _native
from recsys_lab.clustering.latent_kmeans import induce_train_only_clusters
from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage
from recsys_lab.metrics import mae, rmse
from recsys_lab.models.biased_mf import BiasedMFConfig
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender


@dataclass(frozen=True)
class Trial:
    rank: int = 64
    epochs: int = 20
    rate: float = 0.01
    reg: float = 0.025
    bias: float = 0.025
    implicit: float = 0.025
    group: float = 0.025
    init: float = 0.1
    alpha: float = 0.2
    users: int = 80
    items: int = 80
    induction_rank: int = 64
    induction_epochs: int = 20
    restarts: int = 10
    legacy: bool = False
    sgd_order: str = "rating"
    rate_decay: float = 1.0

    def model(self, train, seed):
        cfg = CBSVDppConfig(
            latent_dim=self.rank,
            epochs=self.epochs,
            seed=seed,
            alpha=self.alpha,
            init_std=self.init,
            legacy_rng=self.legacy,
            sgd_order=self.sgd_order,
            learning_rate=self.rate,
            rate_decay=self.rate_decay,
            lambda_b=self.bias,
            lambda_p=self.reg,
            lambda_q=self.reg,
            lambda_y=self.implicit,
            lambda_pC=self.group,
            lambda_qC=self.group,
            lambda_yC=self.group,
        )
        if self.alpha == 0:
            # Exact SVD++ restriction. All group terms vanish from the individual recurrence.
            return CBSVDppRecommender(
                cfg,
                user_clusters=np.zeros(train.n_users, np.int32),
                item_clusters=np.zeros(train.n_items, np.int32),
                n_user_clusters=1,
                n_item_clusters=1,
            )
        induction = BiasedMFConfig(
            latent_dim=self.induction_rank,
            epochs=self.induction_epochs,
            seed=seed,
            learning_rate=0.0075,
            lambda_b=0.025,
            lambda_p=0.025,
            lambda_q=0.025,
            training_backend="numba",
        )
        clusters = induce_train_only_clusters(
            train,
            induction_config=induction,
            n_user_clusters=self.users,
            n_item_clusters=self.items,
            algorithm="kmeans",
            kmeans_n_init=self.restarts,
        )
        return CBSVDppRecommender(
            cfg,
            user_clusters=clusters.user_clusters,
            item_clusters=clusters.item_clusters,
            n_user_clusters=self.users,
            n_item_clusters=self.items,
        )


def design(data):
    """Two active features per rating. Their only interaction is the user-item dot product."""
    from scipy.sparse import csr_matrix

    n, width = len(data), data.n_users + data.n_items
    if max(2 * n, width) > np.iinfo(np.int32).max or min(data.n_users, data.n_items) <= 0:
        raise ValueError("unsupported sparse design dimensions")
    u, i = data.base_user_ids, data.base_item_ids
    if data.row_indices is not None and u.dtype == i.dtype == np.int32:
        idx = _native.pair_columns(
            np.ascontiguousarray(data.row_indices),
            np.ascontiguousarray(u),
            np.ascontiguousarray(i),
            data.n_users,
            data.n_items,
        )
    else:
        rows = data.row_indices
        if rows is not None and n and (rows.min() < 0 or rows.max() >= len(u)):
            raise ValueError("invalid sparse design row")
        idx = np.empty(2 * n, dtype=np.int32)
        for side, (ids, limit) in enumerate(((data.user_ids, data.n_users), (data.item_ids, data.n_items))):
            if ids.dtype.kind not in "iu" or (n and (ids.min() < 0 or ids.max() >= limit)):
                raise ValueError("invalid sparse design ID")
            idx[side::2] = ids
        idx[1::2] += data.n_users
    offsets = np.arange(0, 2 * n + 1, 2, dtype=np.int32)
    return csr_matrix((np.ones(2 * n), idx, offsets), shape=(n, width))


@dataclass(frozen=True)
class BayesianTrial:
    rank: int = 32
    iterations: int = 128
    retained: int = 64
    alpha_0: float = 1.0
    beta_0: float = 1.0
    gamma_0: float = 1.0

    def model(self, seed):
        from myfm import MyFMRegressor

        if self.rank < 1 or not 1 <= self.retained <= self.iterations:
            raise ValueError("invalid rank or posterior sample count")
        for prior in (self.alpha_0, self.beta_0, self.gamma_0):
            if not np.isfinite(prior) or prior <= 0:
                raise ValueError("prior parameters must be finite and positive")
        return MyFMRegressor(
            rank=self.rank, random_seed=seed, alpha_0=self.alpha_0, beta_0=self.beta_0, gamma_0=self.gamma_0
        )

    def fit(self, model, train, features, *, callback=None):
        model.fit(
            features,
            train.ratings,  # myFM 0.4.0 converts the response to float64 internally.
            n_iter=self.iterations,
            n_kept_samples=self.retained,
            grouping=[0] * train.n_users + [1] * train.n_items,
            callback=callback,
        )


def bayesian_mf(train, target, seed):
    trial = BayesianTrial()
    fm = trial.model(seed)
    trial.fit(fm, train, design(train))
    return np.clip(fm.predict(design(target)), train.rating_min, train.rating_max)


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def run(args):
    manifest = next(Path("data/processed", args.dataset).glob("*_manifest.json"))
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    split = random_split_with_train_coverage(data, seed=args.split)
    train = split.train
    target = split.test if args.confirm else split.validation
    trial = Trial(**json.loads(args.trial))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        command=sys.argv,
        machine=machine(),
        python=python_version(),
        numpy=np.__version__,
        logical_cpus=psutil.cpu_count(),
        ram=psutil.virtual_memory().total,
        device_profile="configs/runtime/devices/local_u300_24gb.yaml",
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dataset=args.dataset,
        split_seed=args.split,
        model_seed=args.seed,
        confirm=args.confirm,
        trial=asdict(trial) if not args.bayes else "myfm-0.4.0",
        threads=1,
        data_hashes=[fingerprint(a) for a in (data.user_ids, data.item_ids, data.ratings)],
        rows={s.name: [len(s), fingerprint(s.row_indices)] for s in (train, split.validation, split.test)},
    )
    manifest_path = out / "manifest.json"
    if (out / "result.json").exists():
        raise FileExistsError("completed trial already exists")
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != report:
        raise ValueError("cannot resume with a different manifest")
    manifest_path.write_text(json.dumps(report, indent=2))
    checkpoint = out / "progress.npz"
    start = perf_counter()
    if args.bayes:
        predictions = bayesian_mf(train, target, args.seed)
    else:
        model = trial.model(train, args.seed)
        report["induction_seconds"] = perf_counter() - start
        model.fit(train, validation=None if args.confirm else target, checkpoint=checkpoint)
        report["curve"] = model.validation_rmse
        report["epoch_seconds"] = model.epoch_durations_seconds
        predictions = model.predict_dataset(target)
        if args.confirm:
            path = out / "model.npz"
            model.save(path)
            np.testing.assert_array_equal(predictions, CBSVDppRecommender.load(path).predict_dataset(target))
    report.update(
        seconds=perf_counter() - start, rmse=rmse(target.ratings, predictions), mae=mae(target.ratings, predictions)
    )
    if args.confirm:
        np.savez(out / "errors.npz", users=target.user_ids, errors=predictions - target.ratings)
    payload = json.dumps(report, indent=2, allow_nan=False)
    temporary = out / "result.tmp"
    temporary.write_text(payload)
    temporary.replace(out / "result.json")
    checkpoint.unlink(missing_ok=True)
    print(out, report["rmse"], report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ml100k", "ml1m"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", type=int, default=1103)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--confirm", action="store_true")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--trial", default="{}", help="JSON overrides of Trial")
    method.add_argument("--bayes", action="store_true")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("artifacts/benchmarks").resolve()):
        parser.error("output must be under artifacts/benchmarks")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        parser.error("use a clean checkout for measurements")
    ram = psutil.virtual_memory()
    reserve = (1152 if args.dataset == "ml1m" else 400) * 2**20
    if ram.available - reserve < ram.total * 0.2:
        parser.error("insufficient free memory for the local 80% limit")
    with threadpool_limits(limits=1):
        run(args)
