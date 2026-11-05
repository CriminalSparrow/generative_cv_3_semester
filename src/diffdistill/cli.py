"""Run project commands from the repository root."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "baseline", "fid"])
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output")
    parser.add_argument(
        "--device", help="auto (CUDA > MPS > CPU), cuda[:index], mps or cpu"
    )
    parser.add_argument(
        "--metric-device", help="Override --device for FID feature extraction"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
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


if __name__ == "__main__":
    main()
