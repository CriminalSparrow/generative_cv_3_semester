"""Continue selected 1k checkpoints to 3k without editing the source."""

import argparse
import gc
import json
import shutil
from pathlib import Path

import torch

from diffdistill import evaluation, training
from diffdistill.runtime import ROOT, save_json, sha256

BRANCHES = (
    "seed17-lambda0",
    "seed17-lambda0.001",
    "seed17-lambda0.01",
    "seed17-lambda0.1",
    "seed42-lambda0",
    "seed73-lambda0",
)


def read(path):
    return json.loads(path.read_text())


def extend(root, output, name, device="auto"):
    """Resume optimizer, EMA and streams. Score on the original noise."""
    source = root / name
    folder = output / name
    config = read(source / "config.json")
    previous = read(source / "final.json")
    primary = read(root / "final/summary.json")
    start = primary["models"][name]
    noise = root / "final/noise.pt"
    noise_hash = primary["provenance"]["noise_sha256"]
    digest = sha256(source / "checkpoint.pt")
    if not (
        read(source / "run.json")["status"] == "complete"
        and previous["updates"] == config["continuation_updates"] == 1000
        and previous["init_sha256"] == config["init_sha256"]
        and digest == previous["checkpoint_sha256"]
        and digest == start["identity"]["checkpoint_sha256"]
        and noise_hash == sha256(noise)
    ):
        raise ValueError(f"Source artifacts do not match for {name}")
    folder.mkdir(parents=True, exist_ok=False)
    config.update(
        device=device,
        continuation_updates=3000,
        output=str(folder),
        resume=True,
    )
    (folder / "README.md").write_text(
        "# Extended training\n\nUpdates 1–1000 copied, 1001–3000 resumed.\n"
    )
    for filename in ("checkpoint.pt", "log.jsonl", "validation.jsonl"):
        shutil.copyfile(source / filename, folder / filename)
    save_json(folder / "config.json", config)
    save_json(
        folder / "source.json",
        dict(
            start_step=1000,
            source_sha256=digest,
            init_sha256=config["init_sha256"],
            source=name,
        ),
    )
    training.run_continuation(config)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = dict(
        name=name,
        kind="checkpoint",
        steps=4,
        weights="ema",
        path=str(folder / "checkpoint.pt"),
    )
    test = folder / "test"
    evaluation.run(
        dict(
            config,
            output=str(test),
            models=[model],
            test_noise_file=str(noise),
            test_noise_sha256=noise_hash,
        )
    )
    end = read(test / "summary.json")["models"][name]
    delta = {k: end[k] - start[k] for k in ("fid", "precision", "recall")}
    save_json(
        folder / "comparison.json",
        dict(
            name=name,
            start=start,
            end=end,
            delta=delta,
            noise_sha256=noise_hash,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--output", type=Path, default=Path("runs/extended"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--branches", nargs="+", choices=BRANCHES)
    args = parser.parse_args()
    for name in args.branches or BRANCHES:
        extend(ROOT / args.root, ROOT / args.output, name, args.device)


if __name__ == "__main__":
    main()
