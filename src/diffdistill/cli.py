"""Run project commands from the repository root."""

import argparse
import json
from pathlib import Path

STAGE2 = "train", "pilot", "evaluate"


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "command",
        choices=["prepare", "baseline", "fid", "train", "pilot", "evaluate"],
    )
    value.add_argument("--config")
    value.add_argument("--num-samples", type=int)
    value.add_argument("--batch-size", type=int)
    value.add_argument("--output")
    value.add_argument(
        "--device", help="auto (CUDA > MPS > CPU), cuda[:index], mps or cpu"
    )
    value.add_argument(
        "--metric-device", help="Override --device for FID feature extraction"
    )
    value.add_argument("--seed", type=int, help="Stage-2 training seed")
    value.add_argument(
        "--mode", choices=["progressive", "continuation"], help="Stage-2 run"
    )
    value.add_argument(
        "--gan-weight", type=float, help="lambda of a continuation branch"
    )
    value.add_argument(
        "--init", help="Common checkpoint, relative to the repository root"
    )
    value.add_argument(
        "--resume", action="store_true", help="Continue a checkpointed run"
    )
    value.add_argument(
        "--updates", type=int, help="Override updates of this run"
    )
    value.add_argument("--pd-microbatch", type=int)
    value.add_argument("--gan-microbatch", type=int)
    value.add_argument("--evaluation-every", type=int)
    return value


def main():
    args = parser().parse_args()
    default = "stage2" if args.command in STAGE2 else "baseline"
    path = Path(args.config or f"configs/{default}.json")
    config = json.loads(path.read_text())
    if args.command in STAGE2:
        stage2(args, config)
        return
    for key in ("num_samples", "batch_size", "output", "device"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if config["num_samples"] < config["timing_batch_size"]:
        config["timing_batch_size"] = config["num_samples"]
    if args.command == "prepare":
        from diffdistill.prepare import prepare

        prepare(config)
    elif args.command == "baseline":
        from diffdistill.baseline import run

        run(config)
    else:
        from diffdistill.metrics import evaluate

        metric_device = args.metric_device or config.get("device", "auto")
        evaluate(config["output"], "data/cifar10-test", metric_device)


def run_name(seed, gan_weight):
    weight = f"{gan_weight:g}"
    return f"seed{seed}-lambda{weight}"


def stage2(args, config):
    from diffdistill.runtime import ROOT, sha256

    for key in ("device", "output"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config["seed"] = (
        args.seed if args.seed is not None else config["training_seeds"][0]
    )
    if args.pd_microbatch is not None:
        config["pd_microbatch"] = args.pd_microbatch
    if args.gan_microbatch is not None:
        config["gan_microbatch"] = args.gan_microbatch
    if args.evaluation_every is not None:
        config["evaluation_every_updates"] = args.evaluation_every
    config["resume"] = args.resume
    if args.command == "pilot":
        from diffdistill.training import run_pilot

        if args.updates is not None:
            config["pilot_updates"] = args.updates

        config.setdefault("output", "results/stage2/pilot.json")
        run_pilot(config)
    elif args.command == "train":
        from diffdistill import training

        if args.mode == "progressive":
            if args.updates is not None:
                config["updates_per_stage"] = args.updates
            config.setdefault(
                "output", f"results/stage2/seed{config['seed']}-progressive"
            )
            training.run_progressive(config)
        else:
            if args.gan_weight is None or args.init is None:
                raise SystemExit("Continuation needs --gan-weight and --init.")
            if args.updates is not None:
                config["continuation_updates"] = args.updates
            config["gan_weight"] = args.gan_weight
            init = ROOT / args.init
            config["init"] = args.init
            config["init_sha256"] = sha256(init)
            config["init_global_step"] = training.read_checkpoint(init)[
                "global_step"
            ]
            config.setdefault(
                "output",
                f"results/stage2/{run_name(config['seed'], args.gan_weight)}",
            )
            training.run_continuation(config)
    else:
        from diffdistill.evaluation import run as evaluate

        config.setdefault("output", "results/stage2/final")
        config["models"] = final_models(config)
        evaluate(config)


def final_models(config):
    """Teacher, 4-step control, common checkpoint and every branch."""
    models = [
        {"name": "teacher-32", "kind": "teacher", "steps": 32},
        {"name": "teacher-4", "kind": "teacher", "steps": 4},
    ]
    for seed in config["training_seeds"]:
        progressive = f"results/stage2/seed{seed}-progressive"
        models.append(
            {
                "name": f"seed{seed}-C",
                "kind": "checkpoint",
                "path": f"{progressive}/checkpoint-common.pt",
                "steps": 4,
            }
        )
        for weight in config["gan_weights"]:
            models.append(
                {
                    "name": run_name(seed, weight),
                    "kind": "checkpoint",
                    "path": (
                        f"results/stage2/{run_name(seed, weight)}"
                        "/checkpoint.pt"
                    ),
                    "steps": 4,
                }
            )
    return models


if __name__ == "__main__":
    main()
