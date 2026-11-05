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


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_features_rejected(value):
    data = np.zeros((10, 3))
    data[0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        frechet_distance(data, np.zeros((10, 3)))


def test_feature_dimensions_must_match():
    with pytest.raises(ValueError, match="dimensions"):
        frechet_distance(np.zeros((10, 3)), np.zeros((10, 4)))


def test_one_dimensional_feature_shift():
    data = np.arange(10).reshape(-1, 1)
    assert frechet_distance(data, data + 2) == pytest.approx(4)
