"""Check the diagnostics of the actual adversarial training step."""

import json

import pytest
import torch
from diffusers import DDPMScheduler

from diffdistill import training
from diffdistill.diffusion import time_grid
from diffdistill.runtime import ROOT


@pytest.fixture
def state(tiny_unet_factory):
    config = json.loads((ROOT / "configs/stage2.json").read_text())
    config.update(
        seed=17,
        effective_batch_size=2,
        pd_microbatch=2,
        gan_batch_size=2,
        gan_microbatch=2,
    )
    teacher = tiny_unet_factory()
    current = training.TrainState(
        config,
        torch.device("cpu"),
        teacher,
        training.initialize_student(teacher),
        DDPMScheduler().alphas_cumprod,
        time_grid(32)[::4],
        torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8),
        seed=config["seed"],
    )
    current.enable_gan(0.01)
    return current


def test_saturated_pixels_hide_only_the_gan_gradient(state, monkeypatch):
    sample = training.sample

    def saturated_sample(*args):
        return 2.0 + 0.1 * sample(*args).tanh()

    monkeypatch.setattr(training, "sample", saturated_sample)
    record = training.gan_update(state)
    assert record["saturated"] == 1.0
    assert record["gan_norm"] == 0.0
    assert record["g_norm"] == record["pd_norm"] > 0


def test_nonfinite_gan_gradient_stops_student_update(state, monkeypatch):
    def invalid_gradient(logits):
        return (logits - logits.detach()).sqrt().mean()

    monkeypatch.setattr(training, "generator_loss", invalid_gradient)
    with pytest.raises(training.Divergence, match="Non-finite GAN"):
        training.gan_update(state)
    assert not state.optimizer.state
