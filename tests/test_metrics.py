"""Closed-form FID sanity checks independent of Inception downloads."""

import numpy as np
import pytest

from diffdistill.metrics import frechet_distance


def test_identical_distributions_have_zero_fid():
    data = np.random.default_rng(17).normal(size=(100, 8))
    assert frechet_distance(data, data) == pytest.approx(0, abs=1e-8)


def test_mean_shift_has_known_fid():
    data = np.random.default_rng(17).normal(size=(100, 8))
    assert frechet_distance(data, data + 2) == pytest.approx(32, abs=1e-7)


def test_too_few_samples_rejected():
    with pytest.raises(ValueError):
        frechet_distance(np.zeros((1, 8)), np.zeros((2, 8)))
