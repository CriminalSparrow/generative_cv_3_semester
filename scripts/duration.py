"""Isolate the duration of PD using two checkpoints on one trajectory."""

import argparse
import json
from pathlib import Path

from verify_stage2 import verify_duration

from diffdistill.evaluation import run
from diffdistill.runtime import ROOT, save_json, sha256
from diffdistill.training import run_continuation


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--output", type=Path, default=Path("runs/duration"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = read(ROOT / "configs/stage2.json")
    parent = args.root / "seed17-progressive"
    init = parent / "checkpoint-common.pt"
    digest = read(parent / "common.json")["sha256"]
    final = args.root / "final"
    noise = final / "noise.pt"
    expected = read(final / "summary.json")["provenance"]["noise_sha256"]
    if sha256(init) != digest or sha256(noise) != expected:
        parser.error("The parent checkpoint or noise file has changed.")
    train = args.output / "train"
    config.update(
        device=args.device,
        seed=17,
        gan_weight=0.0,
        init=str(init),
        init_sha256=digest,
        init_global_step=config["updates_per_stage"],
        continuation_updates=3000,
        keep_updates=[1000],
        resume=False,
        output=str(train),
    )
    run_continuation(config)
    models = []
    for step, file in [(1000, "checkpoint-1000.pt"), (3000, "checkpoint.pt")]:
        models.append(
            dict(
                name=f"pd-{step}",
                kind="checkpoint",
                steps=4,
                path=str(train / file),
                weights="ema",
            )
        )
    run(
        dict(
            config,
            output=str(args.output / "test"),
            test_noise_file=str(noise),
            test_noise_sha256=expected,
            models=models,
        )
    )
    summary = verify_duration(
        args.output, digest, read(final / "summary.json")
    )
    save_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
