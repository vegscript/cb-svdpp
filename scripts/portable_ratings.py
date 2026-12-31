"""Emit a location-independent manifest for the three rating arrays on stdout."""

import argparse
import hashlib
import json
from pathlib import Path

from recsys_lab.data.processed import load_processed_dataset_manifest, load_ratings_data_from_manifest


def portable_manifest(path: Path) -> dict:
    payload = load_processed_dataset_manifest(path)
    files = payload["artifacts"]["interaction_arrays"]
    data = load_ratings_data_from_manifest(path, prefer_interaction_arrays=True)
    names = {key: Path(files[key]).name for key in ("user_ids_npy", "item_ids_npy", "ratings_npy")}
    if len(set(names.values())) != 3:
        raise ValueError("the three array filenames must be distinct")
    return {
        "kind": "portable_ratings_v1",
        "dataset_short_name": data.name,
        "counts": {"users": data.n_users, "rated_items": data.n_items, "interactions": len(data)},
        "rating_range": {"min": data.rating_min, "max": data.rating_max},
        "dtype": data.ratings.dtype.name,
        "artifacts": {"interaction_arrays": names},
        "array_sha256": {
            key: hashlib.sha256(array).hexdigest()
            for key, array in zip(names, (data.user_ids, data.item_ids, data.ratings), strict=True)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(portable_manifest(parser.parse_args().manifest), indent=2, allow_nan=False))
