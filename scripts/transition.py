"""Illustrate the very last 2:1 transition using actual EMA checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from diffdistill.baseline import to_uint8
from diffdistill.diffusion import sample, time_grid
from diffdistill.models import load_teacher
from diffdistill.runtime import ROOT, device, save_json, sha256
from diffdistill.training import clone_module, read_checkpoint


@torch.inference_mode()
def example(root, noise, output, indices, target):
    """Feed the same noisy state to the frozen 8-step model and student C."""
    folder = root / "seed17-progressive"
    checkpoint = folder / "checkpoint-common.pt"
    identity = json.loads((folder / "common.json").read_text())
    if sha256(checkpoint) != identity["sha256"]:
        raise ValueError("Common checkpoint was modified.")
    payload = read_checkpoint(checkpoint)
    base, scheduler = load_teacher(payload["config"], target)
    teacher = clone_module(base, payload["teacher"]).eval().to(target)
    student = clone_module(base, payload["ema"]).eval().to(target)
    grid = time_grid(32)[::4]
    if payload["teacher_grid"] != grid or payload["student_grid"] != grid[::2]:
        raise ValueError("Incompatible sampling grids.")
    alphas = scheduler.alphas_cumprod.to(target)
    z = torch.load(noise, map_location="cpu", weights_only=True)
    z = z[indices].to(target)
    x = sample(teacher, alphas, z, grid[:-2])
    middle = sample(teacher, alphas, x, grid[-3:-1])
    end = sample(teacher, alphas, middle, grid[-2:])
    direct = sample(student, alphas, x, grid[-3::2])
    pixels = to_uint8(torch.stack([x, middle, end, direct]))
    canvas = Image.new("RGB", (134, 34 * len(indices) - 2), "white")
    for col, batch in enumerate(pixels):
        for row, value in enumerate(batch):
            tile = Image.fromarray(value.permute(1, 2, 0).cpu().numpy())
            canvas.paste(tile, (col * 34, row * 34))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.resize(
        (canvas.width * 8, canvas.height * 8), Image.Resampling.NEAREST
    ).save(output)
    save_json(
        output.with_suffix(".json"),
        dict(
            device=str(target),
            indices=indices,
            teacher_grid=grid,
            columns=["shared x226", "teacher x97", "teacher x0", "student x0"],
            noise_sha256=sha256(noise),
            checkpoint_sha256=identity["sha256"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--noise", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--indices", nargs="+", type=int, default=[13])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "tmp/transition.png"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    example(
        args.root,
        args.noise or args.root / "final/noise.pt",
        args.output,
        args.indices,
        device(args.device),
    )
