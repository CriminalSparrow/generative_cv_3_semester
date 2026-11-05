"""Compatible teacher/student pair and the proposed small discriminator."""

import copy
import json

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


def load_teacher(config, target):
    from diffusers import DDPMScheduler, UNet2DModel

    from diffdistill.runtime import ROOT

    verify_teacher_assets(config, ROOT)
    folder = ROOT / "models" / "teacher"
    model = UNet2DModel.from_pretrained(
        folder, use_safetensors=True, low_cpu_mem_usage=False
    )
    scheduler = DDPMScheduler.from_pretrained(folder)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("This experiment requires an epsilon teacher.")
    if scheduler.config.num_train_timesteps != 1000:
        raise ValueError("The fixed teacher grid requires 1000 timesteps.")
    model.requires_grad_(False).eval().to(target)
    return model, scheduler


def verify_teacher_assets(config, root):
    """Bind requested model identity to the actual local weights/schedule."""
    from diffdistill.runtime import sha256

    manifest = json.loads((root / "results" / "assets.json").read_text())
    for key in ("model_id", "revision"):
        if manifest[key] != config[key]:
            raise ValueError(f"Teacher {key} mismatch; run prepare first.")
    required = (
        "config.json",
        "scheduler_config.json",
        "diffusion_pytorch_model.safetensors",
    )
    for name in required:
        relative = f"models/teacher/{name}"
        expected = manifest["checksums"].get(relative)
        if not expected or sha256(root / relative) != expected:
            raise ValueError(f"Teacher integrity check failed: {relative}")


def initialize_student(teacher):
    """All student parameters train; teacher stays frozen and independent."""
    student = copy.deepcopy(teacher).train().requires_grad_(True)
    return student


class Discriminator(nn.Module):
    """Unconditional 32x32 CNN with spectral normalization and raw logits."""

    def __init__(self, width=64):
        super().__init__()
        layers = []
        channels = 3
        for out_channels in (width, width * 2, width * 4):
            layers.extend(
                [
                    spectral_norm(nn.Conv2d(channels, out_channels, 4, 2, 1)),
                    nn.LeakyReLU(0.2, inplace=False),
                ]
            )
            channels = out_channels
        layers.extend(
            [
                nn.Flatten(),
                spectral_norm(nn.Linear(channels * 4 * 4, 1)),
            ]
        )
        self.network = nn.Sequential(*layers)

    def forward(self, images):
        return self.network(images).flatten()


def discriminator_loss(real_logits, fake_logits):
    return (
        torch.relu(1 - real_logits).mean() + torch.relu(1 + fake_logits).mean()
    )


def generator_loss(fake_logits):
    return -fake_logits.mean()
