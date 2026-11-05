"""Check real PD/GAN backward on the selected device without updates."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from diffdistill.diffusion import (
    alpha_sigma,
    distillation_loss,
    progressive_target,
    sample,
    time_grid,
)
from diffdistill.models import (
    Discriminator,
    discriminator_loss,
    generator_loss,
    initialize_student,
    load_teacher,
)
from diffdistill.runtime import device, save_json, synchronize

ROOT = Path(__file__).resolve().parents[1]


def gradient_norm(loss, parameters):
    """Each loss must independently produce a finite, nonzero gradient."""
    gradients = torch.autograd.grad(loss, tuple(parameters))
    norm = torch.linalg.vector_norm(
        torch.stack(
            [
                torch.linalg.vector_norm(gradient.detach())
                for gradient in gradients
            ]
        )
    )
    value = float(norm.cpu())
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Loss has zero or non-finite gradient norm.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", help="auto (CUDA > MPS > CPU), cuda[:index], mps or cpu"
    )
    parser.add_argument(
        "--output", type=Path, help="New JSON file; defaults to a dated file"
    )
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / f"results/readiness-{timestamp}.json"
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite previous result: {output}"
        )
    torch.set_num_threads(4)
    torch.manual_seed(17)
    config = json.loads((ROOT / "configs/baseline.json").read_text())
    requested_device = args.device or config.get("device", "auto")
    target = device(requested_device)
    print(f"Backward check device: {target}", flush=True)
    teacher, scheduler = load_teacher(config, target)
    student = initialize_student(teacher)
    discriminator = Discriminator().to(target)
    alphas = scheduler.alphas_cumprod.to(target)
    train_ids = np.load(ROOT / "data/split-indices.npz")["train"][:2]
    clean = np.load(ROOT / "data/cifar10-train.npz")["images"][train_ids]
    clean = torch.from_numpy(clean).permute(0, 3, 1, 2).to(target)
    clean = clean.float() / 127.5 - 1
    noise = torch.randn(2, 3, 32, 32).to(target)
    grid = time_grid(32)
    t, middle, end = grid[10:13]
    alpha, sigma = alpha_sigma(alphas, t, clean)
    noisy = alpha * clean + sigma * noise
    expected = progressive_target(teacher, noisy, t, middle, end, alphas)
    pd_loss = distillation_loss(student, noisy, expected, t, alphas)
    pd_norm = gradient_norm(pd_loss, student.parameters())
    discriminator.eval().requires_grad_(False)
    before = {
        name: value.clone() for name, value in discriminator.named_buffers()
    }
    raw_fake = sample(student, alphas, noise, grid[::8])
    saturated = float((raw_fake.detach().abs() >= 1).float().mean().cpu())
    fake = raw_fake.clamp(-1, 1)
    gan_loss = generator_loss(discriminator(fake))
    gan_norm = gradient_norm(gan_loss, student.parameters())
    buffers_frozen = all(
        torch.equal(before[name], value)
        for name, value in discriminator.named_buffers()
    )
    teacher_has_no_grad = all(p.grad is None for p in teacher.parameters())
    discriminator.train().requires_grad_(True)
    d_loss = discriminator_loss(
        discriminator(clean), discriminator(fake.detach())
    )
    d_norm = gradient_norm(d_loss, discriminator.parameters())
    synchronize(target)
    result = {
        "device": str(target),
        "device_requested": requested_device,
        "batch": 2,
        "student_nfe_gan": 4,
        "optimizer_updates": 0,
        "pd_loss": float(pd_loss.detach().cpu()),
        "gan_loss": float(gan_loss.detach().cpu()),
        "d_loss": float(d_loss.detach().cpu()),
        "student_gradients_finite": True,
        "discriminator_gradients_finite": True,
        "pd_gradient_norm": pd_norm,
        "gan_gradient_norm": gan_norm,
        "d_gradient_norm": d_norm,
        "gan_saturated_fraction": saturated,
        "discriminator_buffers_frozen_during_g_update": buffers_frozen,
        "teacher_has_no_grad": teacher_has_no_grad,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "technical backward check, not trained student evidence",
    }
    if not teacher_has_no_grad or not buffers_frozen:
        raise ValueError("Frozen teacher/discriminator state was modified.")
    save_json(output, result)
    print(f"Saved backward check: {output}", flush=True)
    print(result)


if __name__ == "__main__":
    main()
