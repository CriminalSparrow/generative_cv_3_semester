"""Check the independent FID calculation against known distributions."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from diffdistill.metrics import frechet_distance

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check", ROOT / "scripts/validate_fid.py"
)
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def test_shift_only():
    samples = np.random.default_rng(13).standard_normal((50, 3))
    real = check.reference(samples)
    assert check.distance(real, samples) == pytest.approx(0, abs=1e-10)
    assert check.distance(real, samples + [1, -2, 3]) == pytest.approx(14)


def test_correlated_features_match_sqrtm():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(75, 8)) @ rng.normal(size=(8, 8))
    b = rng.normal(size=(65, 8)) @ rng.normal(size=(8, 8))
    assert check.distance(check.reference(a), b) == pytest.approx(
        frechet_distance(a, b), abs=1e-8
    )
