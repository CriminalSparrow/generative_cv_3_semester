"""A live PD gradient must not conceal an inactive GAN branch."""

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_mps_training.py"
SPEC = importlib.util.spec_from_file_location("mps_readiness", SCRIPT)
READINESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READINESS)


def test_saturated_gan_branch_is_rejected_independently_of_pd():
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    pd_loss = parameter.square()
    assert READINESS.gradient_norm(pd_loss, [parameter]) > 0
    gan_loss = parameter.clamp(-1, 1)
    with pytest.raises(ValueError, match="zero or non-finite"):
        READINESS.gradient_norm(gan_loss, [parameter])


def test_nonfinite_gradients_rejected():
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    with pytest.raises(ValueError, match="zero or non-finite"):
        READINESS.gradient_norm(parameter.sqrt(), [parameter])
