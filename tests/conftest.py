"""Shared fixtures: a tiny CPU U-Net with the real Diffusers interface."""

import pytest
from diffusers import UNet2DModel


@pytest.fixture
def tiny_unet_factory():
    def build():
        return UNet2DModel(
            sample_size=32,
            in_channels=3,
            out_channels=3,
            layers_per_block=1,
            block_out_channels=(8, 16),
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
            norm_num_groups=4,
        )

    return build
