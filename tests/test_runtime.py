"""Protect measured runs and reject invalid metadata before publication."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from diffdistill.runtime import image_manifest, reserve_output, save_json


@pytest.mark.parametrize("status", ["complete", "sampling", "failed"])
def test_existing_run_is_preserved_when_reservation_rejected(tmp_path, status):
    output = tmp_path / "run"
    output.mkdir()
    metadata = output / "metrics.json"
    metadata.write_text(json.dumps({"status": status, "fid": 32.1}))
    (output / "images").mkdir()
    image = output / "images" / "00000.png"
    image.write_bytes(b"existing sample evidence")
    original = {
        str(path.relative_to(output)): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    with pytest.raises(FileExistsError, match="new --output"):
        reserve_output(output)
    actual = {
        str(path.relative_to(output)): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    assert actual == original


def test_output_can_only_be_reserved_once(tmp_path):
    output = reserve_output(tmp_path / "run")
    assert json.loads((output / "run.json").read_text()) == {
        "status": "initializing"
    }
    assert (output / "README.md").is_file()
    with pytest.raises(FileExistsError):
        reserve_output(output)


@pytest.mark.parametrize(
    ("payload", "error"),
    [({"fid": float("nan")}, ValueError), ({"value": object()}, TypeError)],
)
@pytest.mark.parametrize("existing", [True, False])
def test_failed_json_serialization_never_replaces_evidence(
    tmp_path, payload, error, existing
):
    path = tmp_path / "metrics.json"
    original = b'{"status": "complete", "fid": 32.175}\n'
    if existing:
        path.write_bytes(original)
    with pytest.raises(error):
        save_json(path, payload)
    if existing:
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not path.exists()
        assert not list(tmp_path.iterdir())


def test_image_manifest_hashes_decoded_rgb_pixels_in_filename_order(tmp_path):
    first = np.full((32, 32, 3), 17, dtype=np.uint8)
    second = np.full((32, 32, 3), 90, dtype=np.uint8)
    Image.fromarray(second).save(tmp_path / "00001.png")
    Image.fromarray(first).save(tmp_path / "00000.png")
    manifest = image_manifest(tmp_path, expected_count=2)
    assert manifest["count"] == 2
    assert (
        manifest["pixels_sha256"]
        == hashlib.sha256(first.tobytes() + second.tobytes()).hexdigest()
    )


@pytest.mark.parametrize(
    "image", [Image.new("L", (32, 32)), Image.new("RGB", (16, 16))]
)
def test_image_manifest_rejects_wrong_image_contract(tmp_path, image):
    image.save(tmp_path / "00000.png")
    with pytest.raises(ValueError):
        image_manifest(tmp_path, expected_count=1)


@pytest.mark.parametrize("names", [["00001.png"], ["00000.png", "extra.png"]])
def test_image_manifest_rejects_missing_or_extra_samples(tmp_path, names):
    for name in names:
        Image.new("RGB", (32, 32)).save(tmp_path / name)
    with pytest.raises(ValueError, match="Incomplete or extra"):
        image_manifest(tmp_path, expected_count=1)
