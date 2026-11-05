"""Cache provenance and sample validation without downloads or GPU work."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from diffdistill import metrics
from diffdistill.runtime import sha256


@pytest.fixture
def fake_extractor(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for index in range(2):
        Image.new("RGB", (32, 32), color=(17 + index, 40, 80)).save(
            images / f"{index:05d}.png"
        )
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"local fake weights")
    calls = {"initializations": 0}

    class FakeInception(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            calls["initializations"] += 1
            assert kwargs["feature_extractor_weights_path"] == str(weights)

        def forward(self, batch):
            assert batch.device.type == "cpu" and batch.dtype == torch.uint8
            mean = batch.float().mean(dim=(1, 2, 3))
            return (mean[:, None].repeat(1, 2048),)

    monkeypatch.setattr(metrics, "FeatureExtractorInceptionV3", FakeInception)
    monkeypatch.setattr(
        metrics,
        "inception_weights",
        lambda: pytest.fail("Explicit fixture weights should be used"),
    )
    return images, weights, calls


def test_matching_cache_is_reused_without_extractor(fake_extractor):
    images, weights, calls = fake_extractor
    first = metrics.features(images, "cpu", weights_path=weights)
    second = metrics.features(images, "cpu", weights_path=weights)
    assert calls["initializations"] == 1
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "mutation", ["legacy", "device", "weights", "images", "corruption"]
)
def test_changed_cache_provenance_triggers_extraction(
    fake_extractor, mutation
):
    images, weights, calls = fake_extractor
    first = metrics.features(images, "cpu", weights_path=weights)
    metadata_path = images.parent / "features-images.json"
    metadata = json.loads(metadata_path.read_text())
    if mutation == "legacy":
        metadata = {"images_sha256": metadata["images"]["images_sha256"]}
    elif mutation == "device":
        metadata["protocol"]["device"] = "mps"
    elif mutation == "weights":
        weights.write_bytes(b"new fake weights")
    elif mutation == "images":
        Image.new("RGB", (32, 32), color=(255, 0, 0)).save(
            images / "00000.png"
        )
    elif mutation == "corruption":
        (images.parent / "features-images.npy").write_bytes(b"broken cache")
    metadata_path.write_text(json.dumps(metadata))
    second = metrics.features(images, "cpu", weights_path=weights)
    assert calls["initializations"] == 2
    assert second.shape == (2, 2048)
    if mutation == "images":
        assert not np.array_equal(first, second)


def test_inception_weights_use_torch_home_and_verify_bytes(
    tmp_path, monkeypatch
):
    torch_home = tmp_path / "torch-cache"
    monkeypatch.setenv("TORCH_HOME", str(torch_home))
    monkeypatch.setattr(torch.hub, "_hub_dir", None)
    name = metrics.URL_INCEPTION_V3.rsplit("/", 1)[-1]
    path = torch_home / "hub" / "checkpoints" / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"verified fixture weights")
    monkeypatch.setattr(metrics, "INCEPTION_SHA256", sha256(path))
    monkeypatch.setattr(
        torch.hub,
        "download_url_to_file",
        lambda *args, **kwargs: pytest.fail("No download should be needed"),
    )
    assert metrics.inception_weights() == path
    path.write_bytes(b"tampered weights")
    with pytest.raises(ValueError, match="checksum mismatch"):
        metrics.inception_weights()


@pytest.mark.parametrize(
    "names", [["00000.png"], ["00000.png", "00001.png", "extra.png"]]
)
def test_incomplete_generated_sample_rejected_before_extraction(
    tmp_path, monkeypatch, names
):
    images = tmp_path / "images"
    images.mkdir()
    for name in names:
        Image.new("RGB", (32, 32)).save(images / name)
    metrics_path = tmp_path / "metrics.json"
    original = json.dumps({"status": "complete", "num_samples": 2, "fid": 1})
    metrics_path.write_text(original)
    monkeypatch.setattr(
        metrics,
        "features",
        lambda *args, **kwargs: pytest.fail("Extraction must not start"),
    )
    monkeypatch.setattr(
        metrics,
        "inception_weights",
        lambda: pytest.fail("Weight loading must not start"),
    )
    with pytest.raises(ValueError, match="Incomplete or extra"):
        metrics.evaluate(tmp_path, Path("unused-reference"), target="cpu")
    assert metrics_path.read_text() == original
