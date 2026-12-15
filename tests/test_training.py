"""Paired branches, frozen parts, checkpoints and resume determinism."""

import copy
import json

import pytest
import torch
from diffusers import DDPMScheduler

from diffdistill import training
from diffdistill.diffusion import time_grid
from diffdistill.training import (
    EMA,
    Divergence,
    TrainState,
    Validator,
    gan_update,
    nested_grid,
    pd_update,
    restore_state,
    train_loop,
    transition_pairs,
)

CPU = torch.device("cpu")


def tiny_config(**overrides):
    config = {
        "seed": 17,
        "effective_batch_size": 4,
        "pd_microbatch": 2,
        "gan_batch_size": 2,
        "gan_microbatch": 1,
        "student_lr": 1e-4,
        "student_betas": [0.9, 0.999],
        "discriminator_lr": 1e-4,
        "discriminator_betas": [0.0, 0.99],
        "weight_decay": 0.0,
        "ema_decay": 0.9,
        "grad_clip": 1.0,
        "validation_generated_samples": 8,
        "validation_reference_samples": 20,
        "validation_seed": 3,
        "validation_batch_size": 4,
        "diversity_knn_k": 3,
    }
    config.update(overrides)
    return config


def tiny_images():
    return torch.randint(0, 256, (40, 3, 32, 32), dtype=torch.uint8)


@pytest.fixture
def make_state(tiny_unet_factory):
    """Build a tiny CPU state; everything else mirrors the real runs."""

    def build(config=None, gan_weight=0.0, seed=17, images=None):
        config = config or tiny_config()
        config["seed"] = seed
        torch.manual_seed(seed)
        teacher = tiny_unet_factory().eval().requires_grad_(False)
        images = tiny_images() if images is None else images
        state = TrainState(
            config,
            CPU,
            teacher,
            training.initialize_student(teacher),
            DDPMScheduler().alphas_cumprod,
            time_grid(32)[::8],
            images,
            seed=seed,
        )
        if gan_weight:
            state.enable_gan(gan_weight)
        return state

    return build


class FakeExtractor(torch.nn.Module):
    """uint8 RGB batch -> 16-D features, mirroring the real interface."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3 * 32 * 32, 16)

    def forward(self, batch):
        assert batch.dtype == torch.uint8
        return (self.proj(batch.float().flatten(1) / 255),)


def fake_validator(config):
    torch.manual_seed(1)
    extractor = FakeExtractor()
    real_images = torch.randint(0, 256, (20, 3, 32, 32), dtype=torch.uint8)
    return Validator(
        config,
        CPU,
        extractor=extractor,
        real=(extractor(real_images)[0] * 10).detach(),
    )


def test_nested_grids_and_pairs():
    grid = time_grid(32)
    assert len(grid) == 33 and grid[-1] == -1
    assert nested_grid(grid) == grid[::2]
    assert nested_grid(grid[::2]) == grid[::4]
    four = nested_grid(grid[::4])
    assert (len(four), four[-1]) == (5, -1)
    assert nested_grid(grid) != time_grid(16)
    eight = grid[::4]
    assert len(transition_pairs(eight)) == 4
    assert transition_pairs(eight)[0] == (eight[0], eight[1], eight[2])
    assert transition_pairs(eight)[-1] == (eight[6], eight[7], eight[8])
    assert len(transition_pairs(eight)) * 2 == 8
    with pytest.raises(ValueError):
        nested_grid([3, 2, 1, 0])


def test_ema_is_a_weighted_average_of_frozen_copy():
    model = torch.nn.Linear(2, 1)
    initial = model.weight.detach().clone()
    ema = EMA(model, 0.9)
    with torch.no_grad():
        model.weight.add_(1)
    ema.update(model)
    torch.testing.assert_close(ema.shadow.weight, initial + 0.1)
    assert not ema.shadow.training
    assert not any(p.requires_grad for p in ema.shadow.parameters())
    assert ema.shadow.weight.data_ptr() != model.weight.data_ptr()
    with pytest.raises(ValueError):
        EMA(model, 1.0)


def test_pd_stream_is_paired_between_lambda_zero_and_gan_branches(make_state):
    plain, gan = make_state(), make_state(gan_weight=0.01)
    plain_record, gan_record = pd_update(plain), gan_update(gan)
    assert plain_record["pair"] == gan_record["pair"]
    assert plain_record["pd_loss"] == pytest.approx(
        gan_record["pd_loss"], rel=1e-6
    )
    assert torch.equal(plain.pd_rng.get_state(), gan.pd_rng.get_state())
    assert plain.pd_sampler.state() == gan.pd_sampler.state()
    assert gan_record["gan_norm"] > 0 and gan_record["g_norm"] > 0
    assert gan_record["d_norm"] > 0 and gan_record["d_loss"] > 0
    assert plain_record["gan_loss"] is None
    assert plain_record["g_norm"] == plain_record["pd_norm"]


def test_identical_discriminator_init_for_every_lambda(make_state):
    first, second = make_state(gan_weight=0.001), make_state(gan_weight=0.1)
    for a, b in zip(
        first.discriminator.parameters(), second.discriminator.parameters()
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    other = make_state(gan_weight=0.001, seed=42)
    assert not torch.equal(
        next(other.discriminator.parameters()),
        next(first.discriminator.parameters()),
    )


def test_update_keeps_teacher_frozen_and_moves_student_and_ema(make_state):
    state = make_state(gan_weight=0.1)
    teacher = copy.deepcopy(state.teacher.state_dict())
    student = copy.deepcopy(state.student.state_dict())
    ema = copy.deepcopy(state.ema.shadow.state_dict())
    gan_update(state)
    assert all(
        torch.equal(value, state.teacher.state_dict()[key])
        for key, value in teacher.items()
    )
    assert all(p.grad is None for p in state.teacher.parameters())
    assert any(
        not torch.equal(value, state.student.state_dict()[key])
        for key, value in student.items()
    )
    assert any(
        not torch.equal(value, state.ema.shadow.state_dict()[key])
        for key, value in ema.items()
    )
    assert all(p.grad is None for p in state.student.parameters())


def test_discriminator_modes_and_detached_fakes(monkeypatch, make_state):
    state = make_state(gan_weight=0.1)
    seen = {"d": [], "g": []}
    original_d, original_g = (
        training.discriminator_loss,
        training.generator_loss,
    )

    def reaches_student(logits):
        gradients = torch.autograd.grad(
            logits.sum(),
            tuple(state.student.parameters()),
            allow_unused=True,
            retain_graph=True,
        )
        return any(gradient is not None for gradient in gradients)

    def discriminator_loss(real, fake):
        d = state.discriminator
        seen["d"].append(
            (
                d.training,
                all(p.requires_grad for p in d.parameters()),
                reaches_student(fake),
            )
        )
        return original_d(real, fake)

    def generator_loss(fake):
        d = state.discriminator
        seen["g"].append(
            (
                d.training,
                any(p.requires_grad for p in d.parameters()),
                reaches_student(fake),
            )
        )
        return original_g(fake)

    monkeypatch.setattr(training, "discriminator_loss", discriminator_loss)
    monkeypatch.setattr(training, "generator_loss", generator_loss)
    gan_update(state)
    assert seen["d"] == [(True, True, False)] * state.gan_microbatches
    assert seen["g"] == [(False, False, True)] * state.gan_microbatches


def test_generator_gradient_reaches_every_sampler_step(make_state):
    state = make_state(gan_weight=0.1)
    calls = []
    inner = state.student

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner

        def forward(self, x, timestep):
            calls.append((int(timestep), torch.is_grad_enabled()))
            return self.inner(x, timestep)

    state.student = Spy().train()
    record = gan_update(state)
    fake_steps = state.student_grid[:-1] * state.gan_microbatches
    assert calls[: len(fake_steps)] == [(t, False) for t in fake_steps]
    assert [t for t, _ in calls[-len(fake_steps) :]] == fake_steps
    assert all(flag for _, flag in calls[len(fake_steps) :])
    pd_calls = calls[len(fake_steps) : -len(fake_steps)]
    assert len(pd_calls) == state.pd_microbatches
    assert {t for t, _ in pd_calls} == {state.pairs[record["pair"]][0]}


def test_nonfinite_loss_stops_the_update(monkeypatch, make_state):
    state = make_state()
    monkeypatch.setattr(
        training,
        "distillation_loss",
        lambda *args, **kwargs: torch.tensor(float("nan"), requires_grad=True),
    )
    with pytest.raises(Divergence, match="Non-finite PD loss"):
        pd_update(state)


def test_train_loop_logs_validates_and_checkpoints(tmp_path, make_state):
    state = make_state(gan_weight=0.1)
    history = train_loop(
        state,
        fake_validator(tiny_config()),
        tmp_path,
        updates=5,
        eval_every=2,
        extra={},
    )
    assert [h["step"] for h in history] == [0, 2, 4, 5]
    assert all(h["fid"] >= 0 and h["generated"] == 8 for h in history)
    log = [
        json.loads(line)
        for line in (tmp_path / "log.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in log] == [1, 2, 3, 4, 5]
    assert all(r["d_loss"] is not None for r in log)
    assert json.loads((tmp_path / "progress.json").read_text())["step"] == 5
    assert (tmp_path / "checkpoint.pt").exists()


def test_resume_matches_an_uninterrupted_run_bitwise(
    tmp_path, make_state, tiny_unet_factory
):
    config, images = tiny_config(), tiny_images()
    straight = make_state(config, gan_weight=0.1, images=images)
    validator = fake_validator(config)
    train_loop(straight, validator, tmp_path / "a", 7, 2, {})
    cut = make_state(config, gan_weight=0.1, images=images)
    train_loop(cut, validator, tmp_path / "b", 4, 2, {})
    payload = training.read_checkpoint(tmp_path / "b" / "checkpoint.pt")
    resumed = restore_state(
        payload,
        config,
        CPU,
        tiny_unet_factory(),
        DDPMScheduler().alphas_cumprod,
        images,
    )
    assert resumed.step == 4 and resumed.gan_weight == 0.1
    history = train_loop(resumed, validator, tmp_path / "b", 7, 2, {})
    assert [h["step"] for h in history] == [0, 2, 4, 6, 7]
    for a, b in zip(
        straight.student.parameters(), resumed.student.parameters()
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(
        straight.discriminator.parameters(),
        resumed.discriminator.parameters(),
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(straight.pd_rng.get_state(), resumed.pd_rng.get_state())
    assert torch.equal(
        straight.gan_rng.get_state(), resumed.gan_rng.get_state()
    )
    log = [
        json.loads(line)
        for line in (tmp_path / "b" / "log.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in log] == [1, 2, 3, 4, 5, 6, 7]
