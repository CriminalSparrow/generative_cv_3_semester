"""Final evaluation harness: shared noise, PNG evidence, timing, FID."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from diffusers import DDPMScheduler
from PIL import Image

from diffdistill import cli, evaluation

COUNT = 16


@pytest.fixture
def harness(tmp_path, monkeypatch, tiny_unet_factory):
    def load_teacher(config, target):
        torch.manual_seed(5)
        model = tiny_unet_factory().requires_grad_(False).eval()
        return model, DDPMScheduler()

    weights = tmp_path / "inception.pth"
    weights.write_bytes(b"fixture weights")
    real_folder = tmp_path / "data" / "cifar10-test"
    real_folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        Image.fromarray(
            rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        ).save(real_folder / f"{index:05d}.png")

    def features(folder, target, batch_size=64, *, weights_path=None):
        paths = sorted(Path(folder).glob("*.png"))
        means = np.stack(
            [
                np.array(Image.open(path)).reshape(-1, 3).mean(0)
                for path in paths
            ]
        )
        return np.tile(means, (1, 3)).astype(np.float32)[:, :8]

    monkeypatch.setattr(evaluation, "load_teacher", load_teacher)
    monkeypatch.setattr(evaluation, "inception_weights", lambda: weights)
    monkeypatch.setattr(evaluation, "features", features)
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    return tmp_path


def evaluation_config(tmp_path, models):
    return {
        "device": "cpu",
        "final_generated_samples": COUNT,
        "final_batch_size": 4,
        "test_seed": 20261103,
        "timing_batch_size": 4,
        "timing_repeats": 2,
        "diversity_knn_k": 3,
        "models": models,
        "output": str(tmp_path / "final"),
    }


def test_final_models_cover_teacher_control_checkpoint_and_branches():
    models = cli.final_models(
        {"training_seeds": [17], "gan_weights": [0.0, 0.01]}
    )
    assert [model["name"] for model in models] == [
        "teacher-32",
        "teacher-4",
        "seed17-C",
        "seed17-lambda0",
        "seed17-lambda0.01",
    ]
    assert [model["steps"] for model in models] == [32, 4, 4, 4, 4]
    assert models[3]["path"].endswith("seed17-lambda0/checkpoint.pt")


def test_shared_noise_matches_stage_one_baseline_prefix(harness):
    models = [
        {"name": "teacher-32", "kind": "teacher", "steps": 32},
        {"name": "teacher-4", "kind": "teacher", "steps": 4},
    ]
    baseline = harness / "results" / "baseline"
    baseline.mkdir(parents=True)
    from diffdistill.runtime import fixed_noise

    fixed_noise(COUNT, 20261103, baseline / "noise.pt")
    evaluation.run(evaluation_config(harness, models))
    summary = json.loads((harness / "final" / "summary.json").read_text())
    assert summary["provenance"]["baseline_noise_prefix_matches"] is True
    assert set(summary["models"]) == {"teacher-32", "teacher-4"}
    assert summary["models"]["teacher-32"]["nfe_per_image"] == 32
    assert summary["models"]["teacher-4"]["nfe_per_image"] == 4
    for name in summary["models"]:
        folder = harness / "final" / name
        metrics = json.loads((folder / "metrics.json").read_text())
        assert metrics["fid_generated_count"] == metrics["fid_reference_count"]
        assert metrics["fid"] >= 0
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert len(list((folder / "images").glob("*.png"))) == COUNT
        assert len(metrics["timing_repeats_seconds"]) == 2
        assert metrics["timing_median_ms_per_image"] > 0
        assert (folder / "samples.png").exists()
        assert summary["models"][name]["fid"] == metrics["fid"]
    assert json.loads((harness / "final" / "run.json").read_text()) == {
        "status": "complete"
    }


def test_inconsistent_steps_are_rejected(harness):
    with pytest.raises(ValueError, match="divide"):
        evaluation.run(
            evaluation_config(
                harness, [{"name": "odd", "kind": "teacher", "steps": 5}]
            )
        )
    assert (
        json.loads((harness / "final" / "run.json").read_text())["status"]
        == "failed"
    )
