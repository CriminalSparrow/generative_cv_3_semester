"""Bind model identity to verified local bytes without loading a U-Net."""

import json

import pytest

from diffdistill.models import verify_teacher_assets
from diffdistill.runtime import sha256


@pytest.fixture
def teacher_assets(tmp_path):
    folder = tmp_path / "models" / "teacher"
    folder.mkdir(parents=True)
    checksums = {}
    for name in (
        "config.json",
        "scheduler_config.json",
        "diffusion_pytorch_model.safetensors",
    ):
        path = folder / name
        path.write_bytes(f"fixture bytes for {name}".encode())
        checksums[str(path.relative_to(tmp_path))] = sha256(path)
    config = {"model_id": "test/teacher", "revision": "pinned-revision"}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "assets.json").write_text(
        json.dumps(
            {
                **config,
                "checksums": checksums,
            }
        )
    )
    return tmp_path, config


def test_matching_teacher_manifest_is_accepted(teacher_assets):
    root, config = teacher_assets
    verify_teacher_assets(config, root)


@pytest.mark.parametrize("field", ["model_id", "revision"])
def test_changed_requested_teacher_is_rejected(teacher_assets, field):
    root, config = teacher_assets
    config[field] = "different-request"
    with pytest.raises(ValueError, match=f"Teacher {field} mismatch"):
        verify_teacher_assets(config, root)


@pytest.mark.parametrize(
    "name",
    [
        "config.json",
        "scheduler_config.json",
        "diffusion_pytorch_model.safetensors",
    ],
)
def test_modified_local_teacher_bytes_are_rejected(teacher_assets, name):
    root, config = teacher_assets
    (root / "models" / "teacher" / name).write_bytes(b"modified bytes")
    with pytest.raises(ValueError, match="integrity check failed"):
        verify_teacher_assets(config, root)
