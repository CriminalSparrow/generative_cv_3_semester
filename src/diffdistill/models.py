"""Compatible teacher/student pair and the proposed small discriminator."""

import copy

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


def load_teacher(config, target):
    from diffusers import DDPMScheduler, UNet2DModel

    from diffdistill.runtime import ROOT

    folder = ROOT / "models" / "teacher"
    model = UNet2DModel.from_pretrained(folder, use_safetensors=True)
    scheduler = DDPMScheduler.from_pretrained(folder)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("This experiment requires an epsilon teacher.")
    model.requires_grad_(False).eval().to(target)
    return model, scheduler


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
