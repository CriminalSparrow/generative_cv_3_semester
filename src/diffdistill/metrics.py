"""Standard 2048-D Inception FID, without silently changing the backbone."""

import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from torch_fidelity.feature_extractor_inceptionv3 import (
    URL_INCEPTION_V3,
    FeatureExtractorInceptionV3,
)

from diffdistill.runtime import ROOT, device, image_manifest, save_json, sha256

INCEPTION_SHA256 = (
    "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
)


def inception_weights():
    """Resolve TORCH_HOME consistently and verify the standard FID weights."""
    path = Path(torch.hub.get_dir()) / "checkpoints"
    path = path / URL_INCEPTION_V3.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            URL_INCEPTION_V3, path, hash_prefix=INCEPTION_SHA256
        )
    if sha256(path) != INCEPTION_SHA256:
        raise ValueError(f"Inception weight checksum mismatch: {path}")
    return path


def feature_protocol(target, weights, batch_size):
    return {
        "schema": 2,
        "extractor": "inception-v3-compat",
        "features": 2048,
        "weights_sha256": sha256(weights),
        "torch_fidelity_version": version("torch-fidelity"),
        "torch_version": torch.__version__,
        "device": str(target),
        "dtype": "float32",
        "batch_size": batch_size,
        "preprocessing": "RGB uint8; torch-fidelity internal TF1 resize",
    }


def features(folder, target="auto", batch_size=64, *, weights_path=None):
    folder = Path(folder)
    target = device(target)
    if batch_size < 1:
        raise ValueError("Feature batch size must be positive.")
    weights = inception_weights() if weights_path is None else weights_path
    protocol = feature_protocol(target, weights, batch_size)
    cache = folder.parent / f"features-{folder.name}.npy"
    paths = sorted(folder.glob("*.png"))
    manifest = image_manifest(folder)
    metadata_path = cache.with_suffix(".json")
    metadata = (
        json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    )
    if (
        cache.exists()
        and metadata.get("images") == manifest
        and metadata.get("protocol") == protocol
        and metadata.get("features_sha256") == sha256(cache)
    ):
        cached = np.load(cache)
        if cached.shape == (len(paths), 2048) and np.isfinite(cached).all():
            return cached
    network = (
        FeatureExtractorInceptionV3(
            "inception-v3-compat",
            ["2048"],
            feature_extractor_weights_path=str(weights),
        )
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
    if values.shape != (len(paths), 2048) or not np.isfinite(values).all():
        raise ValueError("Invalid Inception features; cache was not saved.")
    np.save(cache, values)
    save_json(
        metadata_path,
        {
            "images": manifest,
            "protocol": protocol,
            "features_sha256": sha256(cache),
        },
    )
    return values


def frechet_distance(first, second):
    """Float64 plug-in FID, matching torch-fidelity's sqrtm definition."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if (
        first.ndim != 2
        or second.ndim != 2
        or first.shape[1] != second.shape[1]
        or first.shape[1] == 0
    ):
        raise ValueError("FID features must be 2-D with matching dimensions.")
    if len(first) < 2 or len(second) < 2:
        raise ValueError("FID needs at least two samples per distribution.")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("FID features must be finite.")
    mean1, mean2 = first.mean(0), second.mean(0)
    cov1 = np.atleast_2d(np.cov(first, rowvar=False))
    cov2 = np.atleast_2d(np.cov(second, rowvar=False))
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
    if not np.isfinite(value) or value < -1e-5:
        raise ValueError(
            "Invalid Frechet distance; check covariance stability."
        )
    return float(max(value, 0))


def evaluate(output, reference, target="auto"):
    torch.set_num_threads(4)
    output = Path(output)
    path = output / "metrics.json"
    metrics = json.loads(path.read_text())
    if metrics["status"] not in ("complete", "sampling_complete; FID pending"):
        raise ValueError("Sampling is not complete.")
    if (output / "run.json").exists():
        run = json.loads((output / "run.json").read_text())
        if run["status"] != "sampling_complete":
            raise ValueError("Sampling run is incomplete or failed.")
    generated_manifest = image_manifest(
        output / "images", metrics["num_samples"]
    )
    if (
        "generated_images" in metrics
        and metrics["generated_images"] != generated_manifest
    ):
        raise ValueError("Generated images changed after sampling.")
    real_manifest = image_manifest(reference, 10000)
    source = json.loads((ROOT / "results" / "data-test.json").read_text())
    if (
        source["pixels_sha256"] != real_manifest["pixels_sha256"]
        or source["revision"] != metrics["config"]["dataset_revision"]
    ):
        raise ValueError("FID reference does not match pinned CIFAR-10 test.")
    target = str(device(target))
    print(f"FID feature device: {target}", flush=True)
    weights = inception_weights()
    generated = features(output / "images", target, weights_path=weights)
    real = features(reference, target, weights_path=weights)
    fid = frechet_distance(generated, real)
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
            "inception_weights_sha256": sha256(weights),
            "generated_images": generated_manifest,
            "reference_images": real_manifest,
            "fid_feature_protocol": feature_protocol(target, weights, 64),
            "fid_evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    save_json(path, metrics)
    print(f"FID ({len(generated)} vs {len(real)}): {fid:.6f}", flush=True)
