"""Record and verify the MovieLens releases and ordered study partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from recsys_lab.data.processed import load_ratings_data_from_manifest
from recsys_lab.data.splitters import random_split_with_train_coverage

REGISTRY = Path("configs/experiments/scale-inputs.json")


def inputs(data):
    arrays = (data.user_ids, data.item_ids, data.ratings)
    return dict(
        counts=[len(data), data.n_users, data.n_items],
        scale=[data.rating_min, data.rating_max],
        dtypes=[a.dtype.str for a in arrays],
        input_hashes=[hashlib.sha256(a).hexdigest() for a in arrays],
    )


def partitions(split):
    rows = (split.train, split.validation, split.test)
    if any(part is None or not len(part) or part.row_indices is None for part in rows):
        raise ValueError("expected three nonempty row selections")
    return {
        label: [len(part), hashlib.sha256(part.row_indices).hexdigest()]
        for label, part in zip(("train", "validation", "test"), rows, strict=True)
    }


def verify(data, split, seed, registry):
    if data.name not in registry:
        raise ValueError(f"unregistered study release {data.name}")
    release = registry[data.name]
    actual = inputs(data)
    if actual != release["arrays"] or partitions(split) != release["splits"].get(str(seed)):
        raise ValueError(f"unregistered study inputs or row order for {data.name} split {seed}")
    return actual["input_hashes"]


def check_first_occurrences(data, split, seed):
    """Independent construction using the first position of every user and item."""
    n = len(data)
    order = np.random.default_rng(seed).permutation(n)
    positions = np.arange(n)

    def first(ids, size):
        result = np.full(size, n)
        np.minimum.at(result, ids[order], positions)
        if np.any(result == n):
            raise ValueError("unobserved user or item in the mapped rating table")
        return result

    # A row is promoted iff it is the first appearance of at least one endpoint.
    train = positions < 4 * n // 5
    train[first(data.user_ids, data.n_users)] = True
    train[first(data.item_ids, data.n_items)] = True
    held = order[~train]
    for part, expected in zip(
        (split.train, split.validation, split.test),
        (order[train], held[: n // 10], held[n // 10 :]),
        strict=True,
    ):
        if not np.array_equal(part.row_indices, expected):
            raise ValueError("partition differs from the first-occurrence construction")


def record(name):
    (manifest,) = Path("data/processed", name).glob("*_manifest.json")
    data = load_ratings_data_from_manifest(manifest, prefer_interaction_arrays=True)
    if data.name != name:
        raise ValueError("dataset mismatch")
    raw = Path("data/raw", name)
    (archive,) = raw.glob("*.zip")
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != json.loads((raw / "download_manifest.json").read_text())["sha256"]:
        raise ValueError("archive checksum mismatch")
    splits = {}
    for seed in (1103,) if name in ("ml100k", "ml1m") else (2909, 4153):
        split = random_split_with_train_coverage(data, seed=seed)
        check_first_occurrences(data, split, seed)
        splits[str(seed)] = partitions(split)
    return dict(archive_sha256=digest.hexdigest(), arrays=inputs(data), splits=splits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=["ml100k", "ml1m", "ml10m", "ml20m", "ml32m"])
    print(json.dumps({name: record(name) for name in parser.parse_args().datasets}, indent=2, allow_nan=False))
