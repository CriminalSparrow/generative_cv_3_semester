"""Numerical invariants which catch timestep and target regressions."""

from types import SimpleNamespace

import pytest
import torch
from diffusers import DDIMScheduler

from diffdistill.diffusion import (
    ddim_step,
    distillation_loss,
    progressive_target,
    sample,
    time_grid,
)
from diffdistill.models import Discriminator, initialize_student
from diffdistill.runtime import fixed_noise, save_json


class Oracle(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.1))
        self.calls = 0

    def forward(self, images, timestep):
        self.calls += 1
        return SimpleNamespace(sample=images * self.weight)


@pytest.mark.parametrize("end", [31, -1])
def test_target_matches_two_teacher_steps(end):
    scheduler = DDIMScheduler(clip_sample=False)
    alphas = scheduler.alphas_cumprod
    x = torch.randn(2, 3, 4, 4)
    teacher = Oracle().requires_grad_(False)
    target = progressive_target(teacher, x, 999, 500, end, alphas)
    alpha = alphas[999].sqrt()
    sigma = (1 - alphas[999]).sqrt()
    epsilon = (x - alpha * target) / sigma
    one = ddim_step(x, epsilon, 999, end, alphas)
    mid = ddim_step(x, teacher(x, 999).sample, 999, 500, alphas)
    two = ddim_step(mid, teacher(mid, 500).sample, 500, end, alphas)
    torch.testing.assert_close(one, two, atol=2e-5, rtol=2e-5)
    assert not target.requires_grad


def test_ddim_agrees_with_diffusers_unclipped():
    scheduler = DDIMScheduler(clip_sample=False, set_alpha_to_one=True)
    scheduler.set_timesteps(20)
    x, epsilon = torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4)
    expected = scheduler.step(epsilon, 950, x, eta=0).prev_sample
    actual = ddim_step(x, epsilon, 950, 900, scheduler.alphas_cumprod)
    torch.testing.assert_close(actual, expected)


def test_grid_is_nested_and_calls_are_exact():
    grid = time_grid(32)
    assert grid[0] == 999 and grid[-1] == -1
    assert all(a > b for a, b in zip(grid[:-1], grid[1:]))
    assert len(grid[::2]) - 1 == 16
    model = Oracle()
    alphas = DDIMScheduler().alphas_cumprod
    sample(model, alphas, torch.randn(1, 3, 4, 4), grid)
    assert model.calls == 32


def test_student_is_independent_and_loss_has_gradients():
    teacher = Oracle().requires_grad_(False).eval()
    student = initialize_student(teacher)
    assert student.weight.data_ptr() != teacher.weight.data_ptr()
    torch.testing.assert_close(student.weight, teacher.weight)
    alphas = DDIMScheduler().alphas_cumprod
    x = torch.randn(2, 3, 4, 4)
    target = progressive_target(teacher, x, 999, 500, 31, alphas)
    loss = distillation_loss(student, x, target, 999, alphas)
    loss.backward()
    assert torch.isfinite(loss)
    assert student.weight.grad is not None
    assert teacher.weight.grad is None


def test_discriminator_shape_and_gradient():
    model = Discriminator(width=8)
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    logits = model(x)
    assert logits.shape == (2,)
    logits.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_noise_is_reproducible(tmp_path):
    a = fixed_noise(4, 17, tmp_path / "a.pt")
    b = fixed_noise(4, 17, tmp_path / "b.pt")
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_model_path_metadata_is_serializable(tmp_path):
    import json

    path = tmp_path / "metadata.json"
    save_json(path, {"model_path": tmp_path})
    assert json.loads(path.read_text())["model_path"] == str(tmp_path)


@pytest.mark.parametrize("steps", [0, 1, 1001])
def test_invalid_grid_rejected(steps):
    with pytest.raises(ValueError):
        time_grid(steps)
