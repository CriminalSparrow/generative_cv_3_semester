"""Teacher sampling, synchronized timing and visual evidence."""

import copy
import time
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

from diffdistill.diffusion import sample, time_grid
from diffdistill.models import Discriminator, initialize_student, load_teacher
from diffdistill.runtime import (
    device,
    environment,
    fixed_noise,
    image_manifest,
    reserve_output,
    save_json,
    sha256,
    synchronize,
)


def to_uint8(images):
    if not torch.isfinite(images).all():
        raise ValueError("Generator produced non-finite images.")
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def run(config):
    for key in (
        "num_samples",
        "batch_size",
        "timing_batch_size",
        "timing_repeats",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if config["dtype"] != "float32":
        raise ValueError("The generator protocol requires float32.")
    time_grid(config["teacher_steps"])
    out = reserve_output(config["output"])
    try:
        _run(config, out)
    except Exception as error:
        save_json(
            out / "run.json",
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
        )
        raise
    save_json(out / "run.json", {"status": "sampling_complete"})


def _run(config, out):
    target = device(config.get("device", "auto"))
    torch.set_num_threads(4)
    save_json(out / "config.json", config)
    save_json(out / "environment.json", environment(target))
    print(f"Generation device: {target}", flush=True)
    model, scheduler = load_teacher(config, target)
    alphas = scheduler.alphas_cumprod.to(target)
    grid = time_grid(config["teacher_steps"])
    count = config["num_samples"]
    noise = fixed_noise(count, config["seed"], out / "noise.pt")
    batch_size = config["batch_size"]
    images_dir = out / "images"
    images_dir.mkdir(exist_ok=True)
    start_wall = datetime.now(timezone.utc).isoformat()
    durations = []
    first_images = []
    # One full trajectory warmup; exclude compilation and initialization.
    with torch.inference_mode():
        sample(model, alphas, noise[:batch_size].to(target), grid)
        synchronize(target)
        for offset in range(0, count, batch_size):
            batch = noise[offset : offset + batch_size].to(target)
            synchronize(target)
            start = time.perf_counter()
            generated = sample(model, alphas, batch, grid)
            synchronize(target)
            durations.append(time.perf_counter() - start)
            generated = to_uint8(generated).cpu()
            if offset < 64:
                first_images.append(generated[: 64 - offset])
            for index, image in enumerate(generated):
                array = image.permute(1, 2, 0).numpy()
                Image.fromarray(array).save(
                    images_dir / f"{offset + index:05d}.png"
                )
            print(
                f"Generated {min(offset + batch_size, count)}/{count}; "
                f"batch {durations[-1]:.3f}s",
                flush=True,
            )
            save_json(
                out / "progress.json",
                {
                    "generated": min(offset + batch_size, count),
                    "target": count,
                    "sampling_seconds": sum(durations),
                },
            )
        timing_noise = noise[: config["timing_batch_size"]].to(target)
        repeated = []
        for _ in range(config["timing_repeats"]):
            synchronize(target)
            start = time.perf_counter()
            sample(model, alphas, timing_noise, grid)
            synchronize(target)
            repeated.append(time.perf_counter() - start)
    grid_image = make_grid(torch.cat(first_images), nrow=8, padding=2)
    Image.fromarray(grid_image.permute(1, 2, 0).numpy()).resize(
        (544, 544), resample=Image.Resampling.NEAREST
    ).save(out / "samples.png")
    # Prove exact architecture and value compatibility on real weights.
    student = initialize_student(model)
    equal = all(
        torch.equal(a, b)
        for a, b in zip(
            model.state_dict().values(), student.state_dict().values()
        )
    )
    independent = all(
        a.data_ptr() != b.data_ptr()
        for a, b in zip(model.parameters(), student.parameters())
    )
    architecture = {
        "config": dict(model.config),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "teacher_frozen": all(not p.requires_grad for p in model.parameters()),
        "student_trainable": all(
            p.requires_grad for p in student.parameters()
        ),
        "state_dict_equal": equal,
        "independent_storage": independent,
        "discriminator_parameters": sum(
            p.numel() for p in Discriminator().parameters()
        ),
    }
    del student
    save_json(out / "architecture.json", architecture)
    seconds = float(np.median(repeated))
    metrics = {
        "status": "sampling_complete; FID pending",
        "started_at_utc": start_wall,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_samples": count,
        "seed": config["seed"],
        "device": str(target),
        "device_requested": config.get("device", "auto"),
        "noise_sha256": sha256(out / "noise.pt"),
        "sampler": "DDIM eta=0, unclipped internal x0",
        "timesteps": grid,
        "nfe_per_image": len(grid) - 1,
        "forward_calls_generation": len(durations) * (len(grid) - 1),
        "sampling_seconds": sum(durations),
        "sampling_ms_per_image": 1000 * sum(durations) / count,
        "timing_batch_size": len(timing_noise),
        "timing_repeats_seconds": repeated,
        "timing_median_ms_per_image": 1000 * seconds / len(timing_noise),
        "timing_images_per_second": len(timing_noise) / seconds,
        "timing_excludes": "warmup, CPU noise, transfers, PNG I/O, FID",
        "batch_durations_seconds": durations,
        "config": copy.deepcopy(config),
        "generated_images": image_manifest(images_dir, count),
    }
    save_json(out / "metrics.json", metrics)
    print(metrics, flush=True)
