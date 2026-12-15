"""Compare matched CIFAR generations from published grids or live weights."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def names(seed):
    return [
        ("Teacher / 32", "teacher-32"),
        ("Teacher / 4", "teacher-4"),
        ("Common / 4", f"seed{seed}-C"),
        ("PD / 4", f"seed{seed}-lambda0"),
        ("GAN 0.001", f"seed{seed}-lambda0.001"),
        ("GAN 0.01", f"seed{seed}-lambda0.01"),
        ("GAN 0.1", f"seed{seed}-lambda0.1"),
    ]


def saved_images(folder, indices):
    """Recover original pixels from the first 64 samples (8 by 8)."""
    with Image.open(folder / "samples.png") as image:
        grid = image.resize((274, 274), Image.Resampling.NEAREST)
    images = []
    for index in indices:
        y, x = divmod(index, 8)
        x, y = 2 + x * 34, 2 + y * 34
        images.append(grid.crop((x, y, x + 32, y + 32)))
    return images


def comparison(rows, indices, scale=4):
    size, margin, gap = 32 * scale, 176, 6
    width = margin + len(indices) * (size + gap)
    canvas = Image.new("RGB", (width, 46 + len(rows) * (size + gap)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=22)
    for col, index in enumerate(indices):
        x = margin + col * (size + gap)
        draw.text(
            (x + size // 2, 24), f"#{index}", "#375761", font=font, anchor="mm"
        )
    for row, (label, images) in enumerate(rows):
        y = 46 + row * (size + gap)
        draw.text((8, y + size // 2), label, "#163044", font=font, anchor="lm")
        for col, img in enumerate(images):
            x = margin + col * (size + gap)
            canvas.paste(
                img.resize((size, size), Image.Resampling.NEAREST), (x, y)
            )
    return canvas


def download_release(root: Path) -> Path:
    """Fetch the seed-17 checkpoints without replacing local experiments."""
    from torch.hub import download_url_to_file

    from diffdistill.runtime import sha256

    url = (
        "https://github.com/CriminalSparrow/generative_cv_3_semester"
        "/releases/download/hw2-seed17-v1"
    )
    summary = json.loads((root / "final/summary.json").read_text())
    noise = root / "final/noise.pt"
    files = [("test-noise.pt", noise, summary["provenance"]["noise_sha256"])]
    for _, name in names(17):
        if name.startswith("teacher-"):
            continue
        model = summary["models"][name]["identity"]
        path = (
            root / "seed17-progressive/checkpoint-common.pt"
            if name == "seed17-C"
            else root / name / "checkpoint.pt"
        )
        files.append((name + ".pt", path, model["checkpoint_sha256"]))
    for asset, path, digest in files:
        if path.exists():
            if sha256(path) != digest:
                raise ValueError(f"Refusing to replace unrelated {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(f"{url}/{asset}", str(path), hash_prefix=digest)
    return noise


def generate(root, args):
    """Run the original teacher and EMA students with identical noise."""
    import torch

    from diffdistill.baseline import to_uint8
    from diffdistill.diffusion import sample, time_grid
    from diffdistill.evaluation import load_model
    from diffdistill.models import load_teacher
    from diffdistill.runtime import device, seeded_noise, sha256

    config = json.loads((ROOT / "configs/stage2.json").read_text())
    target = device(args.device)
    print("Sampling on", target, flush=True)
    base, scheduler = load_teacher(config, target)
    alphas = scheduler.alphas_cumprod.to(target)
    if args.noise:
        source = json.loads((root / "final/summary.json").read_text())
        if sha256(args.noise) != source["provenance"]["noise_sha256"]:
            raise ValueError("Unexpected evaluation noise file.")
        z = torch.load(args.noise, map_location="cpu", weights_only=True)
    else:
        z = seeded_noise(max(args.indices) + 1, args.noise_seed)
    z = z[args.indices].to(target)
    rows = []
    with torch.inference_mode():
        for label, name in names(args.seed):
            folder = root / "final" / name
            identity = json.loads((folder / "metrics.json").read_text())[
                "identity"
            ]
            spec = {"kind": identity["kind"], "steps": 4}
            if identity["kind"] == "checkpoint":
                path = Path(identity["checkpoint"])
                actual = root / path.parent.name / path.name
                spec["path"] = str(actual.resolve())
                model, source = load_model(spec, base, target)
                if (
                    source["checkpoint_sha256"]
                    != identity["checkpoint_sha256"]
                ):
                    raise ValueError(f"Wrong checkpoint for {name}")
            else:
                model = base
            grid = time_grid(32)[:: 1 if name == "teacher-32" else 8]
            pixels = to_uint8(sample(model, alphas, z, grid))
            images = pixels.permute(0, 2, 3, 1).cpu().numpy()
            rows.append((label, [Image.fromarray(x) for x in images]))
            print(label, len(grid) - 1, "NFE", flush=True)
            del model
    return rows, str(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--seed", type=int, choices=(17, 42, 73), default=17)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Get seed 17 weights and noise from GitHub (3.7 GB) for --live",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--noise", type=Path)
    parser.add_argument("--noise-seed", type=int, default=20261103)
    parser.add_argument(
        "--indices", type=int, nargs="+", default=[0, 1, 8, 13, 25, 28, 34, 62]
    )
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/demo.png")
    args = parser.parse_args()
    if min(args.indices) < 0 or max(args.indices) >= (
        10000 if args.live else 64
    ):
        parser.error("Index outside the available sample set.")
    if args.noise and not args.live:
        parser.error("--noise requires --live.")
    root = args.root
    if args.download:
        if not args.live or args.seed != 17 or args.noise:
            parser.error("--download requires --live, seed 17 and no --noise")
        args.noise = download_release(root)
    if args.live:
        rows, source = generate(root, args)
    else:
        source = "saved"
        rows = [
            (label, saved_images(root / "final" / name, args.indices))
            for label, name in names(args.seed)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    comparison(rows, args.indices).save(args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": source,
                "training_seed": args.seed,
                "indices": args.indices,
                "noise_seed": args.noise_seed
                if args.live and not args.noise
                else None,
                "fixed_test_file": bool(args.noise),
            },
            indent=2,
        )
        + "\n"
    )
    print(args.output)


if __name__ == "__main__":
    main()
