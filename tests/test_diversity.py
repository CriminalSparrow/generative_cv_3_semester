"""Improved precision/recall on sets with analytically known coverage."""

import pytest
import torch

from diffdistill.diversity import (
    near_duplicate_fraction,
    nearest_neighbour_distance,
    neighbour_radii,
    precision_recall,
)


def clusters(per_cluster=12, dim=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    spread = 0.05 * torch.randn(2 * per_cluster, dim, generator=generator)
    points = torch.cat([spread[:per_cluster], 100 + spread[per_cluster:]])
    labels = torch.cat([torch.zeros(per_cluster), torch.ones(per_cluster)])
    return points, labels


def test_identical_sets_have_unit_precision_and_recall():
    points, _ = clusters()
    precision, recall = precision_recall(points, points.clone(), k=3)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)


def test_disjoint_sets_have_zero_precision_and_recall():
    points, labels = clusters()
    far = points[labels == 1]
    near = points[labels == 0]
    precision, recall = precision_recall(near, far + 1000, k=3)
    assert precision == 0 and recall == 0


def test_half_covered_modes_halve_recall_but_keep_precision():
    points, labels = clusters()
    near, far = points[labels == 0], points[labels == 1]
    real = torch.cat([near, far])
    precision, recall = precision_recall(real, near + 0.001, k=3)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.5, abs=0.1)


def test_radii_match_brute_force_knn():
    generator = torch.Generator().manual_seed(1)
    points = torch.randn(30, 6, generator=generator)
    distances = torch.cdist(points, points)
    distances[torch.arange(30), torch.arange(30)] = float("inf")
    expected = distances.sort(dim=1).values[:, 2]
    torch.testing.assert_close(neighbour_radii(points, k=3), expected)
    with pytest.raises(ValueError):
        neighbour_radii(points, k=0)
    with pytest.raises(ValueError):
        neighbour_radii(points, k=30)


def test_nearest_neighbour_distance_detects_collapse():
    spread = torch.randn(50, 5, generator=torch.Generator().manual_seed(2))
    collapsed = spread[:1].repeat(50, 1)
    assert nearest_neighbour_distance(collapsed) == pytest.approx(0.0)
    assert nearest_neighbour_distance(spread) > 0.5


def test_near_duplicate_fraction_counts_images_with_twins():
    first = torch.full((3, 3, 4, 4), -1.0)
    first[2] = 1.0
    second = first.clone()
    second[1] = 0.5
    assert near_duplicate_fraction(first) == pytest.approx(2 / 3)
    assert near_duplicate_fraction(second) == 0
    with pytest.raises(ValueError):
        near_duplicate_fraction(first[:1])
