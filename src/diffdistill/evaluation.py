"""Final stage-2 evaluation: shared 10k noise, FID, timing, diversity.

Each model is evaluated by this harness with the same
initial noise, the same batch size and timing protocol as the stage-1
baseline, and Inception features from the saved uint8 PNG files.
"""

import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

from diffdistill.baseline import to_uint8
from diffdistill.diffusion import sample, time_grid
from diffdistill.diversity import (
    near_duplicate_fraction,
    nearest_neighbour_distance,
    precision_recall,
)
from diffdistill.metrics import (
    feature_protocol,
    features,
    frechet_distance,
    inception_weights,
)
from diffdistill.models import load_teacher
from diffdistill.runtime import (
    ROOT,
    device,
    environment,
    fixed_noise,
    image_manifest,
    reserve_output,
    save_json,
    sha256,
    synchronize,
)
from diffdistill.training import clone_module, read_checkpoint

TEACHER_STEPS = 32


def generate(model, alphas, grid, noise, target, batch_size, folder):
    """Save every sample as PNG; return per-batch sampling durations."""
    folder.mkdir(parents=True, exist_ok=True)
    durations = []
    with torch.inference_mode():
        for offset in range(0, len(noise), batch_size):
            batch = noise[offset : offset + batch_size].to(target)
            synchronize(target)
            start = time.perf_counter()
            images = to_uint8(sample(model, alphas, batch, grid)).cpu()
            synchronize(target)
            durations.append(time.perf_counter() - start)
            for index, image in enumerate(images):
                path = folder / f"{offset + index:05d}.png"
                Image.fromarray(image.permute(1, 2, 0).numpy()).save(path)
            if offset % (batch_size * 50) == 0:
                print(
                    f"{folder.parent.name}: {offset}/{len(noise)}", flush=True
                )
    return durations


def time_sampling(model, alphas, grid, batch, target, repeats):
    """One warmup trajectory, then synchronized repeats of one batch."""
    durations = []
    with torch.inference_mode():
        sample(model, alphas, batch, grid)
        synchronize(target)
        for _ in range(repeats):
            synchronize(target)
            start = time.perf_counter()
            sample(model, alphas, batch, grid)
            synchronize(target)
            durations.append(time.perf_counter() - start)
    return durations


def load_model(spec, base, target):
    """Teacher weights or EMA/raw weights of a saved checkpoint."""
    if spec["kind"] == "teacher":
        return base, {"kind": "teacher", "weights": "frozen"}
    path = ROOT / spec["path"]
    payload = read_checkpoint(path)
    if payload["student_grid"] != time_grid(32)[:: 32 // spec["steps"]]:
        raise ValueError("Checkpoint does not match the sampling grid.")
    weights = spec.get("weights", "ema")
    model = clone_module(base, payload[weights])
    identity = {
        "kind": "checkpoint",
        "weights": weights,
        "checkpoint": spec["path"],
        "checkpoint_sha256": sha256(path),
        "global_step": payload["global_step"],
        "gan_weight": payload["extra"]["gan_weight"],
        "seed": payload["extra"]["seed"],
        "init_sha256": payload["extra"].get("init_sha256"),
    }
    return model.eval().requires_grad_(False).to(target), identity


def run(config):
    out = reserve_output(config["output"])
    save_json(out / "config.json", config)
    try:
        _run(config, out)
    except Exception as error:
        save_json(
            out / "run.json",
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
        )
        raise
    save_json(out / "run.json", {"status": "complete"})


def evaluation_noise(config, path):
    """Reuse the exact test tensor across different PyTorch builds."""
    count = config["final_generated_samples"]
    if "test_noise_file" not in config:
        return fixed_noise(count, config["test_seed"], path)
    shutil.copyfile(ROOT / config["test_noise_file"], path)
    if sha256(path) != config["test_noise_sha256"]:
        raise ValueError("Wrong test noise file.")
    noise = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(noise, torch.Tensor)
        or noise.shape != (count, 3, 32, 32)
        or noise.dtype != torch.float32
        or not torch.isfinite(noise).all()
    ):
        raise ValueError("Invalid noise tensor.")
    return noise


def _run(config, out):
    target = device(config.get("device", "auto"))
    torch.set_num_threads(4)
    save_json(out / "environment.json", environment(target))
    print(f"Evaluation device: {target}", flush=True)
    base, scheduler = load_teacher(config, target)
    alphas = scheduler.alphas_cumprod.to(target)
    count = config["final_generated_samples"]
    noise = evaluation_noise(config, out / "noise.pt")
    provenance = {"noise_sha256": sha256(out / "noise.pt")}
    baseline_noise = ROOT / "results" / "baseline" / "noise.pt"
    if baseline_noise.exists():
        previous = torch.load(baseline_noise, weights_only=True)
        provenance["baseline_noise_prefix_matches"] = bool(
            torch.equal(previous, noise[: len(previous)])
        )
    weights = inception_weights()
    real = np.asarray(
        features(ROOT / "data" / "cifar10-test", target, weights_path=weights)
    )
    if count == 10000:
        import json

        source = json.loads((ROOT / "results/data-test.json").read_text())
        manifest = image_manifest(ROOT / "data/cifar10-test", count)
        if (
            source["pixels_sha256"] != manifest["pixels_sha256"]
            or source["revision"] != config["dataset_revision"]
        ):
            raise ValueError("Unexpected CIFAR-10 reference data.")
        provenance["test_pixels_sha256"] = manifest["pixels_sha256"]
    if len(real) != count:
        raise ValueError(
            "Final FID needs equally sized reference and samples."
        )
    reference = {
        "nn_distance_real": nearest_neighbour_distance(real, device=target),
        "near_duplicate_fraction_real": near_duplicate_fraction(
            _sample_pixels(ROOT / "data" / "cifar10-test")
        ),
    }
    batch_size = config["final_batch_size"]
    timing_batch = config["timing_batch_size"]
    teacher_grid = time_grid(TEACHER_STEPS)
    summary = {"device": str(target), "models": {}}
    for spec in config["models"]:
        name = spec["name"]
        folder = out / name
        folder.mkdir()
        (folder / "README.md").write_text(
            f"# Final evaluation: {name}\n\n"
            "Shared 10k noise, FID-10k vs CIFAR-10 test, timing, diversity.\n",
            encoding="utf-8",
        )
        model, identity = load_model(spec, base, target)
        steps = spec["steps"]
        if TEACHER_STEPS % steps:
            raise ValueError("Steps must divide the 32-step teacher grid.")
        grid = teacher_grid[:: TEACHER_STEPS // steps]
        if len(grid) - 1 != steps:
            raise ValueError("Nested grid length does not match the steps.")
        started = datetime.now(timezone.utc).isoformat()
        durations = generate(
            model, alphas, grid, noise, target, batch_size, folder / "images"
        )
        repeated = time_sampling(
            model,
            alphas,
            grid,
            noise[:timing_batch].to(target),
            target,
            config["timing_repeats"],
        )
        manifest = image_manifest(folder / "images", count)
        generated = np.asarray(
            features(folder / "images", target, weights_path=weights)
        )
        precision, recall = precision_recall(
            real, generated, config["diversity_knn_k"], device=target
        )
        images = torch.stack(
            [
                torch.from_numpy(np.array(Image.open(path)))
                for path in sorted((folder / "images").glob("*.png"))[:64]
            ]
        ).permute(0, 3, 1, 2)
        Image.fromarray(
            make_grid(images, nrow=8, padding=2).permute(1, 2, 0).numpy()
        ).resize((544, 544), Image.Resampling.NEAREST).save(
            folder / "samples.png"
        )
        median = float(np.median(repeated))
        metrics = {
            "status": "complete",
            "name": name,
            "identity": identity,
            "started_at_utc": started,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "num_samples": count,
            "seed": config["test_seed"],
            "noise_sha256": provenance["noise_sha256"],
            "device": str(target),
            "sampler": "DDIM eta=0, unclipped internal x0",
            "timesteps": grid,
            "nfe_per_image": steps,
            "sampling_seconds": float(np.sum(durations)),
            "sampling_includes": "DDIM, uint8 conversion and CPU transfer",
            "sampling_ms_per_image": 1000 * float(np.sum(durations)) / count,
            "timing_batch_size": timing_batch,
            "timing_repeats_seconds": repeated,
            "timing_median_ms_per_image": 1000 * median / timing_batch,
            "timing_images_per_second": timing_batch / median,
            "timing_excludes": "warmup, CPU noise, transfers, PNG I/O, FID",
            "batch_durations_seconds": durations,
            "fid": frechet_distance(generated, real),
            "fid_generated_count": len(generated),
            "fid_reference_count": len(real),
            "fid_features": "torch-fidelity inception-v3-compat 2048",
            "fid_reference": "cifar10-test-10000",
            "fid_protocol": "uint8 RGB PNG; torch-fidelity internal resizing",
            "fid_limitation": "Finite-sample bias; not comparable to FID-50k.",
            "precision": precision,
            "recall": recall,
            "knn_k": config["diversity_knn_k"],
            "nn_distance_fake": nearest_neighbour_distance(
                generated, device=target
            ),
            "near_duplicate_fraction_fake": near_duplicate_fraction(
                _sample_pixels(folder / "images")
            ),
            **reference,
            "generated_images": manifest,
            "fid_feature_protocol": feature_protocol(target, weights, 64),
            "inception_weights_sha256": sha256(weights),
        }
        save_json(folder / "metrics.json", metrics)
        summary["models"][name] = {
            key: metrics[key]
            for key in (
                "nfe_per_image",
                "fid",
                "precision",
                "recall",
                "nn_distance_fake",
                "nn_distance_real",
                "near_duplicate_fraction_fake",
                "sampling_ms_per_image",
                "timing_median_ms_per_image",
                "timing_images_per_second",
                "identity",
            )
        }
        print(
            f"{name}: FID {metrics['fid']:.3f}, "
            f"{metrics['timing_median_ms_per_image']:.2f} ms/img, "
            f"{steps} NFE",
            flush=True,
        )
        del model
    summary["provenance"] = provenance
    save_json(out / "summary.json", summary)


def _sample_pixels(folder, limit=2048, seed=20261103):
    """Pixel tensor of a fixed subset for the duplicate check."""
    paths = sorted(Path(folder).glob("*.png"))
    order = torch.randperm(
        len(paths), generator=torch.Generator().manual_seed(seed)
    )[:limit]
    return (
        torch.stack(
            [torch.from_numpy(np.array(Image.open(paths[i]))) for i in order]
        )
        .permute(0, 3, 1, 2)
        .float()
        / 127.5
        - 1
    )
