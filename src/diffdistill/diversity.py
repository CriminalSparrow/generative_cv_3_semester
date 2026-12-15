"""Improved precision/recall and diversity diagnostics (Kynkäänniemi 2019).

All distances are Euclidean and computed block-wise so that 10k x 10k
matrices reside on CPU, limiting peak accelerator memory.
Features come from the FID Inception space.
"""

import torch


def _matrix(first, second, block, device):
    first = torch.as_tensor(first, dtype=torch.float32)
    second = torch.as_tensor(second, dtype=torch.float32)
    if (
        first.ndim != 2
        or second.ndim != 2
        or first.shape[1] != second.shape[1]
    ):
        raise ValueError("Features must be 2-D with matching dimensions.")
    second = second.to(device)
    rows = []
    for start in range(0, len(first), block):
        chunk = first[start : start + block].to(device)
        rows.append(torch.cdist(chunk, second).cpu())
    return torch.cat(rows) if rows else torch.empty(0, len(second))


def _self_distances(features, block, device):
    """Distances inside one set; the diagonal (self) is excluded."""
    features = torch.as_tensor(features, dtype=torch.float32)
    if len(features) < 2:
        raise ValueError("Need at least two samples for self distances.")
    distances = _matrix(features, features, block, device)
    rows = torch.arange(len(features))
    distances[rows, rows] = float("inf")
    return distances


def neighbour_radii(features, k=3, block=1024, device="cpu"):
    """Distance from each sample to its k-th nearest other sample."""
    if k < 1 or k >= len(features):
        raise ValueError("k must satisfy 1 <= k < number of samples.")
    distances = _self_distances(features, block, device)
    return distances.topk(k, dim=1, largest=False).values[:, -1]


def precision_recall(real, fake, k=3, block=1024, device="cpu"):
    """Share of fakes inside real balls (precision) and the reverse."""
    real_radius = neighbour_radii(real, k, block, device)
    fake_radius = neighbour_radii(fake, k, block, device)
    distances = _matrix(torch.as_tensor(fake), real, block, device)
    precision = (distances <= real_radius[None, :]).any(dim=1)
    recall = (distances <= fake_radius[:, None]).any(dim=0)
    return float(precision.float().mean()), float(recall.float().mean())


def nearest_neighbour_distance(features, block=1024, device="cpu"):
    """Mean distance to the closest other sample of the same set.

    Collapsed generators produce near-identical images and small values.
    Compare sets of equal size: the statistic shrinks as sets grow.
    """
    distances = _self_distances(features, block, device)
    return float(distances.min(dim=1).values.mean())


def near_duplicate_fraction(images, threshold=1e-3, block=1024):
    """Share of images whose nearest other image has pixel MSE < threshold.

    Images are float tensors [N, C, H, W] in [-1, 1]; 1e-3 corresponds to an
    RMS pixel error of about 4/255.
    """
    flat = torch.as_tensor(images, dtype=torch.float32).flatten(1)
    if len(flat) < 2:
        raise ValueError("Need at least two images.")
    squared = _matrix(flat, flat, block, flat.device).square()
    rows = torch.arange(len(flat))
    squared[rows, rows] = float("inf")
    return float(
        (squared.min(dim=1).values / flat.shape[1] < threshold).float().mean()
    )
