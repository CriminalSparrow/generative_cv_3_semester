"""Deterministic, resumable data order for paired training branches."""

import numpy as np
import pytest
import torch

from diffdistill.data import Sampler, load_images, to_unit


def test_same_seed_gives_same_batches_and_other_seeds_differ():
    first, second, other = (
        Sampler(100, 17, 8),
        Sampler(100, 17, 8),
        Sampler(100, 18, 8),
    )
    for _ in range(30):
        a = first.next()
        torch.testing.assert_close(a, second.next())
        assert a.numel() == 8 and a.unique().numel() == 8
        assert not torch.equal(a, other.next())


def test_each_epoch_is_a_permutation_and_tail_is_dropped():
    sampler = Sampler(20, 3, 8)
    seen = torch.cat([sampler.next() for _ in range(6)])
    assert (sampler.epoch, sampler.position) == (2, 16)
    sampler.next()
    assert (sampler.epoch, sampler.position) == (3, 8)
    for epoch in range(3):
        chunk = seen[epoch * 16 : (epoch + 1) * 16]
        assert chunk.unique().numel() == 16
        assert chunk.max() < 20


def test_state_roundtrip_continues_the_identical_sequence():
    sampler = Sampler(50, 5, 4)
    for _ in range(7):
        sampler.next()
    state = sampler.state()
    restored = Sampler(50, 5, 4).load(state)
    for _ in range(40):
        torch.testing.assert_close(sampler.next(), restored.next())


def test_invalid_sampler_rejected():
    with pytest.raises(ValueError):
        Sampler(4, 1, 5)
    with pytest.raises(ValueError):
        Sampler(10, 1, 0)


def test_load_images_uses_pinned_split(tmp_path):
    images = np.zeros((10, 32, 32, 3), dtype=np.uint8)
    images[3] = 7
    images[9] = 255
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data" / "cifar10-train.npz", images=images)
    np.savez(
        tmp_path / "data" / "split-indices.npz", train=[0, 3], validation=[9]
    )
    train = load_images("train", tmp_path)
    validation = load_images("validation", tmp_path)
    assert train.shape == (2, 3, 32, 32) and train.dtype == torch.uint8
    assert train[1].unique().tolist() == [7]
    assert validation[0].unique().tolist() == [255]
    unit = to_unit(validation)
    assert unit.dtype == torch.float32 and abs(float(unit.max()) - 1) < 1e-6
    assert float(to_unit(train)[0].min()) == -1
    with pytest.raises(ValueError, match="Unknown subset"):
        load_images("test", tmp_path)
