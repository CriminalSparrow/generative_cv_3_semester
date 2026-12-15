"""Additional controls for the teacher and intermediate EMA checkpoints."""

import argparse
import json
from pathlib import Path

from diffdistill.evaluation import run
from diffdistill.runtime import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, choices=(17, 42, 73), default=17)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/stage2.json").read_text())
    seed = args.seed
    if args.root.is_absolute() and args.root.is_relative_to(ROOT):
        args.root = args.root.relative_to(ROOT)
    items = []
    for steps in (16, 8):
        if args.teacher:
            items.append(
                dict(name=f"teacher-{steps}", kind="teacher", steps=steps)
            )
        else:
            stage = args.root / f"seed{seed}-progressive" / f"stage-{steps}"
            progress = json.loads((stage / "progress.json").read_text())
            if progress["step"] != config["updates_per_stage"]:
                raise ValueError(f"Training is incomplete for {steps} steps")
            items.append(
                dict(
                    name=f"seed{seed}-PD-{steps}",
                    kind="checkpoint",
                    steps=steps,
                    path=str(stage / "checkpoint.pt"),
                )
            )
    destination = "controls" if args.teacher else "intermediate"
    if not args.teacher and seed != config["training_seeds"][0]:
        destination += f"-{seed}"
    run(
        dict(
            config,
            device=args.device,
            output=str(args.root / destination),
            models=items,
        )
    )


if __name__ == "__main__":
    main()
