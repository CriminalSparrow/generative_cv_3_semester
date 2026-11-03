"""Standard 2048-D Inception FID, without silently changing the backbone."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from torch_fidelity.feature_extractor_inceptionv3 import (
    FeatureExtractorInceptionV3,
)

from diffdistill.runtime import ROOT, save_json, sha256


def features(folder, target, batch_size=64):
    folder = Path(folder)
    cache = folder.parent / f"features-{folder.name}.npy"
    paths = sorted(folder.glob("*.png"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(sha256(path)))
    fingerprint = digest.hexdigest()
    metadata_path = cache.with_suffix(".json")
    valid_cache = (
        cache.exists()
        and metadata_path.exists()
        and json.loads(metadata_path.read_text()).get("images_sha256")
        == fingerprint
    )
    if valid_cache:
        cached = np.load(cache)
        if cached.shape == (len(paths), 2048):
            return cached
    if not paths:
        raise ValueError(f"No PNG images in {folder}")
    network = (
        FeatureExtractorInceptionV3("inception-v3-compat", ["2048"])
        .to(target)
        .eval()
    )
    result = []
    with torch.inference_mode():
        for offset in range(0, len(paths), batch_size):
            images = np.stack(
                [
                    np.array(Image.open(path).convert("RGB"), copy=True)
                    for path in paths[offset : offset + batch_size]
                ]
            )
            batch = torch.from_numpy(images).permute(0, 3, 1, 2).to(target)
            result.append(network(batch)[0].cpu().numpy())
            if offset % (batch_size * 10) == 0:
                print(
                    f"FID features {folder}: {offset}/{len(paths)}", flush=True
                )
    values = np.concatenate(result)
    np.save(cache, values)
    save_json(
        metadata_path,
        {
            "images_sha256": fingerprint,
            "count": len(values),
            "features": 2048,
            "extractor": "torch-fidelity 0.3.0 inception-v3-compat",
        },
    )
    return values


def frechet_distance(first, second):
    """Float64 plug-in FID, matching torch-fidelity's sqrtm definition."""
    if len(first) < 2 or len(second) < 2:
        raise ValueError("FID needs at least two samples per distribution.")
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    mean1, mean2 = first.mean(0), second.mean(0)
    cov1, cov2 = np.cov(first, rowvar=False), np.cov(second, rowvar=False)
    covmean = linalg.sqrtm(cov1 @ cov2)
    if not np.isfinite(covmean).all():
        offset = np.eye(cov1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((cov1 + offset) @ (cov2 + offset))
    if np.iscomplexobj(covmean):
        if np.max(np.abs(covmean.imag)) > 1e-2:
            raise ValueError("Unstable complex covariance square root.")
        covmean = covmean.real
    diff = mean1 - mean2
    value = diff @ diff + np.trace(cov1 + cov2 - 2 * covmean)
    return float(max(value, 0))


def evaluate(output, reference, target="cpu"):
    torch.set_num_threads(4)
    output = Path(output)
    generated = features(output / "images", target)
    real = features(reference, target)
    fid = frechet_distance(generated, real)
    path = output / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics.update(
        {
            "status": "complete",
            "fid": fid,
            "fid_generated_count": len(generated),
            "fid_reference_count": len(real),
            "fid_features": "torch-fidelity inception-v3-compat 2048",
            "fid_device": target,
            "fid_reference": str(reference),
            "fid_protocol": "uint8 RGB PNG; torch-fidelity internal resizing",
            "fid_limitation": "Finite-sample bias; not comparable to FID-50k.",
            "inception_weights_sha256": sha256(
                ROOT
                / ".cache"
                / "torch"
                / "hub"
                / "checkpoints"
                / "weights-inception-2015-12-05-6726825d.pth"
            ),
        }
    )
    save_json(path, metrics)
    print(f"FID ({len(generated)} vs {len(real)}): {fid:.6f}", flush=True)
