"""Independently recompute FID from the original cached Inception arrays.

This optional numerical cross-check uses a symmetric eigenproblem rather
than sqrtm of a matrix product. It needs the local, untracked feature cache.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def checked_cache(path, images, protocol=None):
    """Verify image provenance, feature settings, hash and array shape."""
    meta = read(path.with_suffix(".json"))
    if any(meta["images"][k] != v for k, v in images.items()):
        raise ValueError(f"Different pixel set for {path}")
    if protocol is not None and meta["protocol"] != protocol:
        raise ValueError(f"Feature protocol mismatch for {path}")
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != meta["features_sha256"]
        ):
            raise ValueError(f"Feature digest mismatch for {path}")
    values = np.load(path, allow_pickle=False)
    if values.shape != (images["count"], 2048):
        raise ValueError(f"Wrong feature dimensions for {path}")
    return values.astype(np.float64), meta["protocol"]


def reference(features):
    """Keep the common real covariance square root for all comparisons."""
    covariance = np.cov(features.T)
    eigen, vectors = np.linalg.eigh(covariance)
    root = (vectors * np.sqrt(eigen.clip(min=0))) @ vectors.T
    return features.mean(axis=0), np.trace(covariance), root


def distance(real, fake):
    """Compute the covariance cross-term by its nonnegative spectrum."""
    mean, trace, root = real
    covariance = np.cov(fake.T)
    eigen = np.linalg.eigvalsh(root @ covariance @ root)
    difference = mean - fake.mean(axis=0)
    result = (
        difference @ difference
        + trace
        + np.trace(covariance)
        - 2 * np.sqrt(eigen.clip(min=0)).sum()
    )
    return float(result)


def validate(root, data):
    primary = read(root / "final/summary.json")
    images = dict(
        count=10000, pixels_sha256=primary["provenance"]["test_pixels_sha256"]
    )
    real, protocol = checked_cache(data / "features-cifar10-test.npy", images)
    ref = reference(real)
    output = {}
    for part in [
        "final",
        "controls",
        "intermediate",
        "intermediate-42",
        "intermediate-73",
    ]:
        if not (root / part).exists():
            continue
        for name in read(root / part / "summary.json")["models"]:
            folder = root / part / name
            measured = read(folder / "metrics.json")
            if (
                part == "final"
                and not (folder / "features-images.npy").exists()
            ):
                folder = root / "shards" / name / name
                if name.startswith("teacher-") and not folder.exists():
                    folder = root / "teachers" / name
            fake, _ = checked_cache(
                folder / "features-images.npy",
                measured["generated_images"],
                protocol,
            )
            actual = distance(ref, fake)
            reported = measured["fid"]
            if not math.isclose(actual, reported, abs_tol=1e-5, rel_tol=0):
                raise ValueError(
                    f"FID mismatch for {name}: {actual} vs {reported}"
                )
            output[name] = dict(
                reported=reported,
                recomputed=actual,
                absolute_error=abs(reported - actual),
            )
            print(f"{name}: {actual:.6f}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    scores = validate(args.root, args.data)
    with (args.root / "fid_check.json").open("x") as stream:
        json.dump(scores, stream, indent=2, allow_nan=False)
        stream.write("\n")
