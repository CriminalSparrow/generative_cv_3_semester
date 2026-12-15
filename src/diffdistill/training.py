"""Stage-2 training: progressive distillation, GAN continuation, pilot.

Two RNG streams keep branches comparable: ``pd`` drives the transition
pair, the PD images and the PD noise; ``gan`` drives the GAN noise and
the D images. Samplers are pure functions of (seed, epoch), so a resumed
or a different-lambda branch sees exactly the same PD inputs per update.
"""

import copy
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from diffdistill.baseline import to_uint8
from diffdistill.data import Sampler, load_images
from diffdistill.diffusion import (
    alpha_sigma,
    distillation_loss,
    progressive_target,
    sample,
    time_grid,
)
from diffdistill.diversity import (
    near_duplicate_fraction,
    nearest_neighbour_distance,
    precision_recall,
)
from diffdistill.metrics import features, frechet_distance, inception_weights
from diffdistill.models import (
    Discriminator,
    discriminator_loss,
    generator_loss,
    initialize_student,
    load_teacher,
)
from diffdistill.runtime import (
    ROOT,
    device,
    environment,
    reserve_output,
    save_json,
    seeded_noise,
    sha256,
    synchronize,
)

SCHEMA = 1
GAN_FIELDS = (
    "gan_loss",
    "gan_norm",
    "g_norm",
    "d_loss",
    "d_norm",
    "d_real",
    "d_fake",
    "saturated",
)


class Divergence(RuntimeError):
    """Non-finite loss or gradient; the run is recorded as failed."""


def nested_grid(teacher_grid):
    """Student nodes: every second teacher node, including the clean end."""
    grid = teacher_grid[::2]
    if len(grid) * 2 - 1 != len(teacher_grid):
        raise ValueError("The teacher grid must have an odd number of nodes.")
    return grid


def transition_pairs(teacher_grid):
    """(t, middle, end) triples: two teacher edges become one student edge."""
    return [
        (teacher_grid[i], teacher_grid[i + 1], teacher_grid[i + 2])
        for i in range(0, len(teacher_grid) - 2, 2)
    ]


class EMA:
    """Exponential moving average of student parameters used for evaluation."""

    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must lie strictly between 0 and 1.")
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for shadow, param in zip(self.shadow.parameters(), model.parameters()):
            shadow.mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)


def _noise(count, generator, target):
    return torch.randn(count, 3, 32, 32, generator=generator).to(target)


def _batch(images, indices, target):
    return images[indices].to(target).float() / 127.5 - 1


def _accumulate(parameters, gradients, scale):
    for param, gradient in zip(parameters, gradients):
        if gradient is None:
            continue
        if param.grad is None:
            param.grad = gradient * scale
        else:
            param.grad.add_(gradient, alpha=scale)


def _norm(gradients):
    parts = [
        torch.linalg.vector_norm(gradient)
        for gradient in gradients
        if gradient is not None
    ]
    if not parts:
        raise Divergence("No parameter received a gradient.")
    return float(torch.linalg.vector_norm(torch.stack(parts)).cpu())


def _finite(*values):
    return all(math.isfinite(value) for value in values if value is not None)


def _difference(total, reference):
    """GAN-only gradients: total minus a snapshot of the PD gradients."""
    return [
        None
        if gradient is None
        else gradient - ref
        if ref is not None
        else gradient
        for gradient, ref in zip(total, reference)
    ]


def _discriminator(seed):
    """Identical D initialization for every lambda of the same seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 1000)
        return Discriminator()


class Validator:
    """Fixed-noise EMA evaluation against the validation split."""

    def __init__(self, config, target, *, extractor=None, real=None):
        self.count = config["validation_generated_samples"]
        self.seed = config["validation_seed"]
        self.batch = config.get("validation_batch_size", 64)
        self.k = config["diversity_knn_k"]
        self.noise = seeded_noise(self.count, self.seed)
        self.target = target
        if extractor is None:
            from torch_fidelity.feature_extractor_inceptionv3 import (
                FeatureExtractorInceptionV3,
            )

            weights = inception_weights()
            extractor = FeatureExtractorInceptionV3(
                "inception-v3-compat",
                ["2048"],
                feature_extractor_weights_path=str(weights),
            )
            real = features(
                ROOT / "data" / "cifar10-val", target, weights_path=weights
            )
        self.extractor = extractor.to(target).eval()
        if not isinstance(real, torch.Tensor):
            real = torch.as_tensor(np.asarray(real))
        self.real = real.detach().cpu().to(torch.float32)
        if len(self.real) != config["validation_reference_samples"]:
            raise ValueError("Unexpected validation reference size.")
        subset = torch.randperm(
            len(self.real), generator=torch.Generator().manual_seed(self.seed)
        )[: self.count]
        self.reference_distance = nearest_neighbour_distance(
            self.real[subset], device=target
        )

    @torch.no_grad()
    def _features(self, images):
        parts = []
        for offset in range(0, len(images), self.batch):
            batch = images[offset : offset + self.batch].to(self.target)
            parts.append(self.extractor(batch)[0].cpu())
        return torch.cat(parts)

    @torch.no_grad()
    def __call__(self, model, alphas, grid):
        model.eval()
        start = time.perf_counter()
        images = []
        for offset in range(0, self.count, self.batch):
            z = self.noise[offset : offset + self.batch].to(self.target)
            images.append(to_uint8(sample(model, alphas, z, grid)).cpu())
        images = torch.cat(images)
        fake = self._features(images)
        fid = frechet_distance(fake.numpy(), self.real.numpy())
        precision, recall = precision_recall(
            self.real, fake, self.k, device=self.target
        )
        synchronize(self.target)
        return {
            "fid": fid,
            "precision": precision,
            "recall": recall,
            "nn_distance_fake": nearest_neighbour_distance(
                fake, device=self.target
            ),
            "nn_distance_real": self.reference_distance,
            "near_duplicate_fraction": near_duplicate_fraction(
                images.float() / 127.5 - 1
            ),
            "generated": len(images),
            "reference": len(self.real),
            "knn_k": self.k,
            "seconds": time.perf_counter() - start,
        }


def peak_memory(target):
    """Driver-allocated bytes sampled after an update (None on CPU)."""
    if target.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if target.type == "cuda":
        return int(torch.cuda.max_memory_allocated(target))
    return None


class TrainState:
    """Models, optimizers and RNG streams of one stage or branch."""

    def __init__(
        self,
        config,
        target,
        teacher,
        student,
        alphas,
        teacher_grid,
        train_images,
        *,
        seed,
        warmup_updates=0,
    ):
        self.config = config
        self.target = target
        self.teacher = teacher.eval().requires_grad_(False)
        self.student = student.train().requires_grad_(True)
        self.parameters = tuple(self.student.parameters())
        self.alphas = alphas
        self.teacher_grid = list(teacher_grid)
        self.student_grid = nested_grid(teacher_grid)
        self.pairs = transition_pairs(teacher_grid)
        self.train_images = train_images
        self.effective_batch = config["effective_batch_size"]
        if self.effective_batch % config["pd_microbatch"]:
            raise ValueError("microbatch must divide the effective batch.")
        self.pd_microbatches = self.effective_batch // config["pd_microbatch"]
        self.gan_batch = config["gan_batch_size"]
        if self.gan_batch % config["gan_microbatch"]:
            raise ValueError("GAN microbatch must divide the GAN batch.")
        self.gan_microbatches = self.gan_batch // config["gan_microbatch"]
        self.clip = config["grad_clip"]
        self.ema = EMA(student, config["ema_decay"])
        self.optimizer = torch.optim.AdamW(
            self.parameters,
            lr=config["student_lr"],
            betas=tuple(config["student_betas"]),
            weight_decay=config["weight_decay"],
        )
        warmup = int(warmup_updates)
        factor = (
            (lambda update: min(1.0, (update + 1) / warmup))
            if warmup
            else (lambda update: 1.0)
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, factor
        )
        self.pd_rng = torch.Generator().manual_seed(seed)
        self.gan_rng = torch.Generator().manual_seed(seed + 7)
        self.pd_sampler = Sampler(
            len(train_images), seed + 11, config["pd_microbatch"]
        )
        self.gan_sampler = Sampler(
            len(train_images), seed + 13, config["gan_microbatch"]
        )
        self.discriminator = None
        self.d_optimizer = None
        self.gan_weight = 0.0
        self.init_sha256 = None
        self.step = 0
        self.peak_memory = 0

    def enable_gan(self, weight):
        """Create D and its optimizer; the weight scales the GAN term."""
        if not weight > 0:
            raise ValueError("Enable the GAN only for a positive weight.")
        seed = int(self.config["seed"])
        self.gan_weight = float(weight)
        self.discriminator = _discriminator(seed).to(self.target)
        self.d_optimizer = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=self.config["discriminator_lr"],
            betas=tuple(self.config["discriminator_betas"]),
            weight_decay=0.0,
        )

    @property
    def extra(self):
        return {
            "seed": self.config["seed"],
            "gan_weight": self.gan_weight,
            "warmup_updates": self.config.get("warmup_updates", 0),
            "init_sha256": self.init_sha256,
        }


def pd_accumulate(state):
    """Accumulate PD gradients into .grad; return losses and a snapshot."""
    index = int(torch.randint(len(state.pairs), (1,), generator=state.pd_rng))
    t, middle, end = state.pairs[index]
    state.optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(state.pd_microbatches):
        indices = state.pd_sampler.next()
        images = _batch(state.train_images, indices, state.target)
        noise = _noise(len(indices), state.pd_rng, state.target)
        alpha, sigma = alpha_sigma(state.alphas, t, images)
        x_t = alpha * images + sigma * noise
        target = progressive_target(
            state.teacher, x_t, t, middle, end, state.alphas
        )
        loss = distillation_loss(state.student, x_t, target, t, state.alphas)
        gradients = torch.autograd.grad(
            loss, state.parameters, allow_unused=True
        )
        share = len(indices) / state.effective_batch
        _accumulate(state.parameters, gradients, share)
        total += float(loss.detach()) * share
    step = state.step + 1
    if not math.isfinite(total):
        raise Divergence(f"Non-finite PD loss at update {step}.")
    pd_grads = [
        None if param.grad is None else param.grad.clone()
        for param in state.parameters
    ]
    norm = _norm(pd_grads)
    if not math.isfinite(norm):
        raise Divergence(f"Non-finite PD gradient at update {step}.")
    return {"pair": index, "pd_loss": total, "pd_norm": norm}, pd_grads


def pd_update(state):
    """One student optimizer update of the two-to-one progressive loss."""
    record, _ = pd_accumulate(state)
    _student_step(state)
    record.update(dict.fromkeys(GAN_FIELDS))
    record["g_norm"] = record["pd_norm"]
    return record


def gan_update(state):
    """One D update (hinge) and one student update (PD + lambda * GAN).

    D sees the raw student's final 4-step output. On the student update D
    is in eval mode with gradients disabled: parameters and spectral-norm
    buffers stay fixed, while the gradient flows through D to its input
    and back through every student step.
    """
    discriminator = state.discriminator
    discriminator.train().requires_grad_(True)
    state.d_optimizer.zero_grad(set_to_none=True)
    d_total, real_total, fake_total = 0.0, 0.0, 0.0
    state.student.eval()
    for _ in range(state.gan_microbatches):
        indices = state.gan_sampler.next()
        real = _batch(state.train_images, indices, state.target)
        noise = _noise(len(indices), state.gan_rng, state.target)
        with torch.no_grad():
            fake = sample(
                state.student, state.alphas, noise, state.student_grid
            ).clamp(-1, 1)
        real_logits = discriminator(real)
        fake_logits = discriminator(fake)
        loss = discriminator_loss(real_logits, fake_logits)
        share = len(indices) / state.gan_batch
        (loss * share).backward()
        d_total += float(loss.detach()) * share
        real_total += float(real_logits.detach().mean()) * share
        fake_total += float(fake_logits.detach().mean()) * share
    state.student.train()
    d_norm = _norm([p.grad for p in discriminator.parameters()])
    if not _finite(d_total, d_norm, real_total, fake_total):
        raise Divergence(f"Non-finite D update at update {state.step + 1}.")
    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), state.clip)
    state.d_optimizer.step()
    state.d_optimizer.zero_grad(set_to_none=True)

    record, pd_grads = pd_accumulate(state)
    discriminator.eval().requires_grad_(False)
    gan_total, saturated = 0.0, 0.0
    count = state.config["gan_microbatch"]
    for _ in range(state.gan_microbatches):
        noise = _noise(count, state.gan_rng, state.target)
        raw_fake = sample(
            state.student, state.alphas, noise, state.student_grid
        )
        saturated += float((raw_fake.detach().abs() >= 1).float().mean())
        gan_loss = generator_loss(discriminator(raw_fake.clamp(-1, 1)))
        gradients = torch.autograd.grad(
            gan_loss, state.parameters, allow_unused=True
        )
        _accumulate(
            state.parameters,
            gradients,
            state.gan_weight / state.gan_microbatches,
        )
        gan_total += float(gan_loss.detach()) / state.gan_microbatches
    gan_grads = _difference([p.grad for p in state.parameters], pd_grads)
    del pd_grads
    gan_norm = _norm(gan_grads)
    del gan_grads
    total_norm = _norm([p.grad for p in state.parameters])
    if not _finite(gan_total, total_norm):
        raise Divergence(f"Non-finite GAN update at update {state.step + 1}.")
    _student_step(state)
    record.update(
        {
            "gan_loss": gan_total,
            "gan_norm": gan_norm,
            "g_norm": total_norm,
            "d_loss": d_total,
            "d_norm": d_norm,
            "d_real": real_total,
            "d_fake": fake_total,
            "saturated": saturated / state.gan_microbatches,
        }
    )
    return record


def _student_step(state):
    """Clip, step optimizer and scheduler, update EMA, clear gradients."""
    torch.nn.utils.clip_grad_norm_(state.parameters, state.clip)
    state.optimizer.step()
    state.scheduler.step()
    state.ema.update(state.student)
    state.optimizer.zero_grad(set_to_none=True)


def _step(state):
    return gan_update(state) if state.gan_weight else pd_update(state)


def _write_log(path, records):
    if not records:
        return
    with Path(path).open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(_round(record), allow_nan=False) + "\n")


def _round(record):
    return {
        key: round(value, 6) if isinstance(value, float) else value
        for key, value in record.items()
    }


def _read_history(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def save_checkpoint(path, state, *, history, extra=None):
    """Atomic checkpoint with every state a paired continuation needs."""
    payload = {
        "schema": SCHEMA,
        "global_step": state.step,
        "student": state.student.state_dict(),
        "ema": state.ema.shadow.state_dict(),
        "teacher": state.teacher.state_dict(),
        "optimizer": state.optimizer.state_dict(),
        "scheduler": state.scheduler.state_dict(),
        "discriminator": None,
        "d_optimizer": None,
        "rng": {
            "pd": state.pd_rng.get_state(),
            "gan": state.gan_rng.get_state(),
        },
        "sampler": {
            "pd": state.pd_sampler.state(),
            "gan": state.gan_sampler.state(),
        },
        "teacher_grid": state.teacher_grid,
        "student_grid": state.student_grid,
        "history": history,
        "config": state.config,
        "extra": {**state.extra, **(extra or {})},
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if state.discriminator is not None:
        payload["discriminator"] = state.discriminator.state_dict()
        payload["d_optimizer"] = state.d_optimizer.state_dict()
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return payload


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def clone_module(module, state_dict):
    clone = copy.deepcopy(module)
    clone.load_state_dict(state_dict, strict=True)
    return clone


def restore_state(payload, config, target, architecture, alphas, train_images):
    """Rebuild a TrainState exactly where its checkpoint stopped."""
    extra = payload["extra"]
    teacher = clone_module(architecture, payload["teacher"])
    student = clone_module(architecture, payload["student"])
    state = TrainState(
        config,
        target,
        teacher,
        student,
        alphas,
        payload["teacher_grid"],
        train_images,
        seed=extra["seed"],
        warmup_updates=extra["warmup_updates"],
    )
    state.init_sha256 = extra.get("init_sha256")
    state.ema.shadow.load_state_dict(payload["ema"])
    state.optimizer.load_state_dict(payload["optimizer"])
    state.scheduler.load_state_dict(payload["scheduler"])
    if payload["discriminator"] is not None:
        state.enable_gan(extra["gan_weight"])
        state.discriminator.load_state_dict(payload["discriminator"])
        state.d_optimizer.load_state_dict(payload["d_optimizer"])
    state.pd_rng.set_state(payload["rng"]["pd"])
    state.gan_rng.set_state(payload["rng"]["gan"])
    state.pd_sampler.load(payload["sampler"]["pd"])
    state.gan_sampler.load(payload["sampler"]["gan"])
    state.step = int(payload["global_step"])
    return state


def train_loop(state, validator, folder, updates, eval_every, extra):
    """Train to ``updates`` with periodic EMA validation and checkpoints."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    log_path, val_path = folder / "log.jsonl", folder / "validation.jsonl"
    history = _read_history(val_path)
    if state.config.get("resume"):
        for path in (log_path, val_path):
            if path.exists():
                kept = [
                    row
                    for row in _read_history(path)
                    if row["step"] <= state.step
                ]
                path.write_text("")
                _write_log(path, kept)
        history = _read_history(val_path)

    def evaluate():
        nonlocal history
        record = validator(state.ema.shadow, state.alphas, state.student_grid)
        record["step"] = state.step
        history = sorted(
            [h for h in history if h["step"] != state.step] + [record],
            key=lambda item: item["step"],
        )
        val_path.write_text(
            "".join(json.dumps(_round(h)) + "\n" for h in history)
        )
        print(
            f"step {state.step}: FID {record['fid']:.3f} "
            f"P {record['precision']:.3f} R {record['recall']:.3f}",
            flush=True,
        )

    def checkpoint():
        current = folder / "checkpoint.pt"
        save_checkpoint(current, state, history=history, extra=extra)
        if state.step in state.config.get("keep_updates", []):
            target = folder / f"checkpoint-{state.step}.pt"
            temporary = target.with_suffix(".pt.tmp")
            shutil.copyfile(current, temporary)
            temporary.replace(target)

    started = time.perf_counter()
    if state.step % eval_every == 0 and not any(
        h["step"] == state.step for h in history
    ):
        evaluate()
    checkpoint()
    pending = []
    while state.step < updates:
        synchronize(state.target)
        start = time.perf_counter()
        record = _step(state)
        synchronize(state.target)
        seconds = time.perf_counter() - start
        state.step += 1
        record.update(
            {
                "step": state.step,
                "seconds": seconds,
                "lr": state.scheduler.get_last_lr()[0],
            }
        )
        state.peak_memory = max(
            state.peak_memory, peak_memory(state.target) or 0
        )
        pending.append(record)
        if len(pending) >= 10:
            _write_log(log_path, pending)
            pending = []
        if state.step % eval_every == 0 or state.step == updates:
            _write_log(log_path, pending)
            pending = []
            evaluate()
            checkpoint()
            save_json(
                folder / "progress.json",
                {
                    "step": state.step,
                    "target": updates,
                    "seconds_since_start": time.perf_counter() - started,
                    "peak_memory_bytes": state.peak_memory,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
    _write_log(log_path, pending)
    return history


def _now():
    return datetime.now(timezone.utc).isoformat()


def _readme(folder, text):
    if not (folder / "README.md").exists():
        (folder / "README.md").write_text(
            f"# {text}\n\n"
            "Log, validation history and checkpoint of one run.\n",
            encoding="utf-8",
        )


def _guarded(config, out, body):
    save_json(out / "config.json", config)
    try:
        body(config, out)
    except Exception as error:
        save_json(
            out / "run.json",
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
        )
        raise
    save_json(
        out / "run.json",
        {"status": "complete", "completed_at_utc": _now()},
    )


def _setup(config, out):
    target = device(config.get("device", "auto"))
    torch.set_num_threads(4)
    save_json(out / "environment.json", environment(target))
    print(f"Training device: {target}", flush=True)
    base, scheduler = load_teacher(config, target)
    alphas = scheduler.alphas_cumprod.to(target)
    return (
        target,
        base,
        alphas,
        load_images("train"),
        Validator(config, target),
    )


def _training_output(config):
    out = ROOT / config["output"]
    if not config.get("resume"):
        return reserve_output(out)
    original = json.loads((out / "config.json").read_text())
    ignore = {"resume", "device", "output"}
    for key in (original.keys() | config.keys()) - ignore:
        if original.get(key) != config.get(key):
            raise ValueError(f"Cannot resume with changed {key}.")
    if not list(out.glob("**/checkpoint.pt")):
        raise ValueError("No checkpoint available for resume.")
    return out


def run_progressive(config):
    """Train 32->16->8->4 students; each EMA becomes the next teacher."""
    out = _training_output(config)
    _guarded(config, out, _progressive)


def _progressive(config, out):
    target, base, alphas, train_images, validator = _setup(config, out)
    teacher, teacher_grid = base, time_grid(config["teacher_steps"])
    stages, folder, state = {}, out, None
    for steps in config["student_steps"]:
        if len(teacher_grid) - 1 != 2 * steps:
            raise ValueError("Student steps must halve the teacher grid.")
        folder = out / f"stage-{steps}"
        folder.mkdir(exist_ok=True)
        _readme(folder, f"Progressive stage: {steps}-step student")
        target_updates = config["updates_per_stage"]
        checkpoint = folder / "checkpoint.pt"
        state = None
        if config.get("resume") and checkpoint.exists():
            payload = read_checkpoint(checkpoint)
            if payload["extra"].get("target_updates") == target_updates:
                state = restore_state(
                    payload, config, target, base, alphas, train_images
                )
        if state is None:
            state = TrainState(
                config,
                target,
                teacher,
                initialize_student(teacher),
                alphas,
                teacher_grid,
                train_images,
                seed=config["seed"],
                warmup_updates=config["warmup_updates"],
            )
        if state.step < target_updates:
            print(
                f"Stage {steps}: {len(state.pairs)} transition pairs, "
                f"{state.step}/{target_updates} updates done",
                flush=True,
            )
            history = train_loop(
                state,
                validator,
                folder,
                target_updates,
                config["evaluation_every_updates"],
                {"kind": "progressive", "target_updates": target_updates},
            )
        else:
            history = payload["history"]
        stages[str(steps)] = {
            "updates": state.step,
            "teacher_grid": state.teacher_grid,
            "student_grid": state.student_grid,
            "last_validation": history[-1] if history else None,
            "seconds_per_update": _seconds_per_update(folder / "log.jsonl"),
        }
        teacher, teacher_grid = state.ema.shadow, state.student_grid
    common = (out / "checkpoint-common.pt").resolve()
    shutil.copyfile(folder / "checkpoint.pt", common)
    save_json(
        out / "common.json",
        {
            "path": str(
                common.relative_to(ROOT)
                if common.is_relative_to(ROOT)
                else common
            ),
            "sha256": sha256(common),
            "global_step": state.step,
            "student_grid": state.student_grid,
            "teacher_grid": state.teacher_grid,
            "stages": stages,
        },
    )


def _seconds_per_update(log_path):
    seconds = [r["seconds"] for r in _read_history(log_path)]
    if not seconds:
        return None
    return {"mean": float(np.mean(seconds)), "total": float(np.sum(seconds))}


def run_continuation(config):
    """Continue the common checkpoint with or without the GAN term."""
    out = _training_output(config)
    _guarded(config, out, _continuation)


def validate_common(payload, config):
    """Reject partial, incompatible or already adversarial starting states."""
    extra = payload["extra"]
    grid = time_grid(config["teacher_steps"])
    final_steps = config["student_steps"][-1]
    teacher = grid[:: config["teacher_steps"] // (2 * final_steps)]
    if (
        extra["kind"] != "progressive"
        or extra["seed"] != config["seed"]
        or extra["gan_weight"] != 0
        or payload["discriminator"] is not None
        or payload["teacher_grid"] != teacher
        or payload["student_grid"] != teacher[::2]
        or payload["global_step"] != extra["target_updates"]
        or payload["global_step"] != config["updates_per_stage"]
    ):
        raise ValueError("Incompatible common checkpoint.")
    for key in (
        "model_id",
        "revision",
        "dataset_revision",
        "ema_decay",
        "pd_microbatch",
        "effective_batch_size",
        "student_lr",
    ):
        if payload["config"][key] != config[key]:
            raise ValueError(f"Common checkpoint differs in {key}.")


def _continuation(config, out):
    target, base, alphas, train_images, validator = _setup(config, out)
    init = ROOT / config["init"]
    payload = read_checkpoint(init)
    if sha256(init) != config["init_sha256"]:
        raise ValueError("Common checkpoint changed since registration.")
    validate_common(payload, config)
    branch = out / "checkpoint.pt"
    if config.get("resume") and branch.exists():
        state = restore_state(
            read_checkpoint(branch), config, target, base, alphas, train_images
        )
        if state.init_sha256 != config["init_sha256"]:
            raise ValueError("Resumed branch starts from another checkpoint.")
    else:
        state = restore_state(
            payload, config, target, base, alphas, train_images
        )
        if state.step != config["init_global_step"]:
            raise ValueError("Unexpected common checkpoint step.")
        state.step = 0
        # The inherited schedule stays constant after warmup. Preserve
        # its counter and the optimizer moments in every continuation.
        if config["gan_weight"]:
            state.enable_gan(config["gan_weight"])
        state.init_sha256 = config["init_sha256"]
    print(
        f"Continuation lambda={config['gan_weight']} from step "
        f"{config['init_global_step']}: {state.step}/"
        f"{config['continuation_updates']} updates done",
        flush=True,
    )
    extra = {
        "kind": "continuation",
        "target_updates": config["continuation_updates"],
        "init_sha256": config["init_sha256"],
        "warmup_updates": payload["extra"]["warmup_updates"],
    }
    history = train_loop(
        state,
        validator,
        out,
        config["continuation_updates"],
        config["evaluation_every_updates"],
        extra,
    )
    save_json(
        out / "final.json",
        {
            "updates": state.step,
            "gan_weight": config["gan_weight"],
            "init_sha256": config["init_sha256"],
            "checkpoint_sha256": sha256(out / "checkpoint.pt"),
            "last_validation": history[-1] if history else None,
            "seconds_per_update": _seconds_per_update(out / "log.jsonl"),
            "peak_memory_bytes": state.peak_memory,
        },
    )


def run_pilot(config):
    """Time PD and GAN updates; technical measurement, not training."""
    output = ROOT / config["output"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    target = device(config.get("device", "auto"))
    torch.set_num_threads(4)
    base, scheduler = load_teacher(config, target)
    alphas = scheduler.alphas_cumprod.to(target)
    teacher_grid = time_grid(config["teacher_steps"])[
        :: config["pilot_divisor"]
    ]
    train_images = load_images("train")
    results = {"device": str(target), "environment": environment(target)}
    for label, weight in (("pd", 0.0), ("gan", config["pilot_gan_weight"])):
        state = TrainState(
            config,
            target,
            base,
            initialize_student(base),
            alphas,
            teacher_grid,
            train_images,
            seed=config["seed"],
        )
        if weight:
            state.enable_gan(weight)
        times, records = [], []
        for iteration in range(config["pilot_updates"]):
            synchronize(target)
            start = time.perf_counter()
            record = _step(state)
            synchronize(target)
            elapsed = time.perf_counter() - start
            state.peak_memory = max(
                state.peak_memory, peak_memory(target) or 0
            )
            if iteration >= config["pilot_warmup"]:
                times.append(elapsed)
                records.append(record)
        results[label] = {
            "seconds_per_update": {
                "median": float(np.median(times)),
                "mean": float(np.mean(times)),
                "min": float(np.min(times)),
                "max": float(np.max(times)),
            },
            "pd_grad_norm_mean": float(
                np.mean([r["pd_norm"] for r in records])
            ),
            "pd_grad_norm_max": float(np.max([r["pd_norm"] for r in records])),
            "pd_loss_mean": float(np.mean([r["pd_loss"] for r in records])),
            "gan_grad_norm_mean": _mean(records, "gan_norm"),
            "gan_loss_mean": _mean(records, "gan_loss"),
            "d_loss_mean": _mean(records, "d_loss"),
            "saturated_mean": _mean(records, "saturated"),
            "peak_memory_bytes": state.peak_memory,
            "updates_measured": len(times),
        }
        del state
    results["config"] = config
    save_json(output, results)
    print(json.dumps(results, indent=2), flush=True)


def _mean(records, key):
    values = [record[key] for record in records if record[key] is not None]
    return float(np.mean(values)) if values else None
