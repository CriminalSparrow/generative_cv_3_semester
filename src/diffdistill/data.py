"""CIFAR-10 tensors for stage 2 and a resumable deterministic sampler."""

from pathlib import Path

import numpy as np
import torch

from diffdistill.runtime import ROOT

SPLIT_NAMES = ("train", "validation")


def load_images(subset, root=None):
    """uint8 CHW tensors of the pinned CIFAR-10 train split (train/val)."""
    if subset not in SPLIT_NAMES:
        raise ValueError(f"Unknown subset: {subset}")
    root = ROOT if root is None else Path(root)
    images = np.load(root / "data" / "cifar10-train.npz")["images"]
    indices = np.load(root / "data" / "split-indices.npz")[subset]
    return torch.from_numpy(images[indices]).permute(0, 3, 1, 2).contiguous()


def to_unit(images):
    """uint8 [N,3,32,32] -> float32 in [-1,1], the teacher's input range."""
    return images.float() / 127.5 - 1


class Sampler:
    """Epoch permutations are a pure function of (seed, epoch): resumable.

    The tail of an epoch is dropped so that every batch has the same size.
    """

    def __init__(self, count, seed, batch_size):
        if count < batch_size or batch_size < 1:
            raise ValueError("The sampler needs count >= batch_size >= 1.")
        self.count = count
        self.seed = seed
        self.batch_size = batch_size
        self.epoch = 0
        self.position = 0

    def permutation(self, epoch=None):
        epoch = self.epoch if epoch is None else epoch
        generator = torch.Generator().manual_seed(
            self.seed + epoch * 1_000_003
        )
        return torch.randperm(self.count, generator=generator)

    def next(self):
        """Indices of the next batch; advances the epoch when exhausted."""
        limit = self.count - self.count % self.batch_size
        if self.position + self.batch_size > limit:
            self.epoch += 1
            self.position = 0
        order = self.permutation()[
            self.position : self.position + self.batch_size
        ]
        self.position += self.batch_size
        return order

    def state(self):
        return {"epoch": self.epoch, "position": self.position}

    def load(self, state):
        self.epoch = int(state["epoch"])
        self.position = int(state["position"])
        return self
