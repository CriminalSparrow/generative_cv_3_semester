"""Check real PD/GAN backward on MPS without any optimizer updates."""

import json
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


def finite_gradients(model):
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    return bool(gradients) and all(
        bool(torch.isfinite(gradient).all()) for gradient in gradients
    )


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    config = json.loads((ROOT / "configs/baseline.json").read_text())
    target = device("mps")
    teacher, scheduler = load_teacher(config, target)
    student = initialize_student(teacher)
    discriminator = Discriminator().to(target)
    alphas = scheduler.alphas_cumprod.to(target)
    clean = np.load(ROOT / "data/cifar10-train.npz")["images"][:2]
    clean = torch.from_numpy(clean).permute(0, 3, 1, 2).to(target)
    clean = clean.float() / 127.5 - 1
    noise = torch.randn(2, 3, 32, 32).to(target)
    grid = time_grid(32)
    t, middle, end = grid[10:13]
    alpha, sigma = alpha_sigma(alphas, t, clean)
    noisy = alpha * clean + sigma * noise
    expected = progressive_target(teacher, noisy, t, middle, end, alphas)
    pd_loss = distillation_loss(student, noisy, expected, t, alphas)
    discriminator.requires_grad_(False)
    fake = sample(student, alphas, noise, grid[::8]).clamp(-1, 1)
    gan_loss = generator_loss(discriminator(fake))
    (pd_loss + 0.01 * gan_loss).backward()
    generator_finite = finite_gradients(student)
    teacher_has_no_grad = all(p.grad is None for p in teacher.parameters())
    discriminator.requires_grad_(True)
    d_loss = discriminator_loss(
        discriminator(clean), discriminator(fake.detach())
    )
    d_loss.backward()
    synchronize(target)
    result = {
        "device": "mps",
        "batch": 2,
        "student_nfe_gan": 4,
        "optimizer_updates": 0,
        "pd_loss": float(pd_loss.detach().cpu()),
        "gan_loss": float(gan_loss.detach().cpu()),
        "d_loss": float(d_loss.detach().cpu()),
        "student_gradients_finite": generator_finite,
        "discriminator_gradients_finite": finite_gradients(discriminator),
        "teacher_has_no_grad": teacher_has_no_grad,
        "purpose": "technical backward check, not trained student evidence",
    }
    assert generator_finite and teacher_has_no_grad
    assert result["discriminator_gradients_finite"]
    save_json(ROOT / "results/mps-readiness.json", result)
    print(result)


if __name__ == "__main__":
    main()
