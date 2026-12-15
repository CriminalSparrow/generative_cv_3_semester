"""End-to-end checks with small networks and real checkpoint serialization."""

import json

import pytest
import torch
from diffusers import DDPMScheduler

from diffdistill import training
from diffdistill.runtime import ROOT, sha256


def make_config(path):
    config = json.loads((ROOT / "configs/stage2.json").read_text())
    return dict(
        config,
        output=str(path),
        seed=17,
        teacher_steps=8,
        student_steps=[4],
        updates_per_stage=2,
        continuation_updates=2,
        warmup_updates=1,
        evaluation_every_updates=1,
        effective_batch_size=2,
        gan_batch_size=2,
        pd_microbatch=2,
        gan_microbatch=2,
    )


def setup(config, out, factory):
    def validate(model, alphas, grid):
        return dict(fid=2.0, precision=0.4, recall=0.5)

    torch.manual_seed(99)
    return (
        torch.device("cpu"),
        factory().eval().requires_grad_(False),
        DDPMScheduler().alphas_cumprod,
        torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8),
        validate,
    )


def test_full_flow_common_resume_and_paired_streams(
    tmp_path, monkeypatch, tiny_unet_factory
):
    monkeypatch.setattr(training, "ROOT", tmp_path)
    monkeypatch.setattr(
        training,
        "_setup",
        lambda cfg, out: setup(cfg, out, tiny_unet_factory),
    )
    config = make_config("parent")
    training.run_progressive(config)
    init = tmp_path / "parent/checkpoint-common.pt"
    common = training.read_checkpoint(init)
    assert common["scheduler"]["last_epoch"] == 2
    assert json.loads((init.parent / "common.json").read_text())[
        "sha256"
    ] == sha256(init)
    with pytest.raises(ValueError, match="Incompatible"):
        training.validate_common(common, dict(config, seed=42))
    with pytest.raises(ValueError, match="Incompatible"):
        training.validate_common(common, dict(config, updates_per_stage=10))
    states = []
    for weight in (0, 0.01):
        folder = tmp_path / f"branch{weight}"
        branch = dict(
            config,
            output=str(folder),
            gan_weight=weight,
            init=str(init),
            init_sha256=sha256(init),
            init_global_step=2,
            keep_updates=[1],
        )
        training.run_continuation(branch)
        early = training.read_checkpoint(folder / "checkpoint-1.pt")
        assert early["global_step"] == 1
        saved = training.read_checkpoint(folder / "checkpoint.pt")
        assert saved["extra"]["init_sha256"] == sha256(init)
        assert saved["scheduler"]["last_epoch"] == 4
        states.append(saved)
        with pytest.raises(ValueError, match="changed gan_weight"):
            training.run_continuation(dict(branch, resume=True, gan_weight=1))
    assert torch.equal(states[0]["rng"]["pd"], states[1]["rng"]["pd"])
    assert states[0]["sampler"]["pd"] == states[1]["sampler"]["pd"]
    assert not torch.equal(states[0]["rng"]["gan"], states[1]["rng"]["gan"])
    assert states[0]["discriminator"] is None
    assert states[1]["discriminator"] is not None
    assert any(
        not torch.equal(param, states[1]["student"][k])
        for k, param in states[0]["student"].items()
    )


def test_reuse_noise_across_devices(tmp_path):
    from diffdistill.evaluation import evaluation_noise

    source = tmp_path / "original.pt"
    dest = tmp_path / "copy.pt"
    noise = torch.randn(3, 3, 32, 32)
    torch.save(noise, source)
    cfg = dict(
        test_noise_file=str(source),
        test_noise_sha256=sha256(source),
        final_generated_samples=3,
    )
    assert torch.equal(noise, evaluation_noise(cfg, dest))
    assert sha256(dest) == sha256(source)
    with pytest.raises(ValueError, match="Invalid noise"):
        evaluation_noise(dict(cfg, final_generated_samples=1), dest)
    with pytest.raises(ValueError, match="Wrong test noise"):
        evaluation_noise(dict(cfg, test_noise_sha256="incorrect"), dest)
