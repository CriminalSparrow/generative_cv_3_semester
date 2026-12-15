"""Orchestrate stage 2 on independent GPUs or a single local device.

Use a fresh output tree. In each seed a single parent is shared by all
continuations. Train/evaluate jobs are separate processes so that a large
checkpoint or an Inception cache cannot leak into the next job.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

from diffdistill.cli import final_models, run_name
from diffdistill.runtime import ROOT, device, save_json, sha256


def load(path):
    return json.loads(path.read_text())


def child(command, gpu, log):
    """Each subprocess sees one GPU. Its actual model is logged by PyTorch."""
    env = dict(os.environ)
    if gpu is not None:
        visible = env.get("CUDA_VISIBLE_DEVICES")
        index = visible.split(",")[gpu] if visible else str(gpu)
        env["CUDA_VISIBLE_DEVICES"] = index
    env.update(OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3")
    print(log.stem, "GPU", gpu, flush=True)
    with log.open("a") as stream:
        subprocess.run(
            [sys.executable, "-u", *command],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def pool_run(tasks, gpus, run):
    """Assign a free device to the next job until all jobs have finished."""
    slots = Queue()
    for gpu in gpus:
        slots.put(gpu)

    def worker(job):
        gpu = slots.get()
        try:
            run(job, gpu)
        finally:
            slots.put(gpu)

    errors = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = [executor.submit(worker, job) for job in tasks]
        for future in futures:
            if error := future.exception():
                errors.append(error)
    if errors:
        raise ExceptionGroup(
            "Failed jobs. Inspect logs and use --resume.", errors
        )


def complete(folder):
    status = folder / "run.json"
    return status.exists() and load(status)["status"] == "complete"


def archive_interrupted(folder):
    """Preserve a failed run that stopped before the first checkpoint."""
    if not (folder / "run.json").is_file() or complete(folder):
        raise ValueError(f"Refusing to move unrecognized output: {folder}")
    archive = tempfile.mkdtemp(prefix="interrupted-", dir=folder.parent)
    folder.rename(Path(archive) / folder.name)


def train(config, root, logs, gpus, resume):
    def job(item, gpu):
        seed, weight = item
        parent = root / f"seed{seed}-progressive"
        args = ["-m", "diffdistill.cli", "train", "--seed", str(seed)]
        if weight is None:
            folder = parent
            args += ["--mode", "progressive"]
        else:
            folder = root / run_name(seed, weight)
            args += [
                "--mode",
                "continuation",
                "--gan-weight",
                str(weight),
                "--init",
                str(parent / "checkpoint-common.pt"),
            ]
        if resume and complete(folder):
            return
        if resume and folder.exists():
            if any(folder.glob("**/checkpoint.pt")):
                args.append("--resume")
            else:
                archive_interrupted(folder)
        args += ["--output", str(folder)]
        child(args, gpu, logs / f"{folder.name}.log")

    seeds = config["training_seeds"]
    pool_run([(seed, None) for seed in seeds], gpus, job)
    # Schedule expensive jobs first to reduce idle time near the end.
    tasks = [
        (seed, weight)
        for weight in sorted(config["gan_weights"], reverse=True)
        for seed in seeds
    ]
    pool_run(tasks, gpus, job)


def models(config, root):
    items = final_models(config)
    for model in items:
        if "path" in model:
            suffix = Path(model["path"]).relative_to("results/stage2")
            model["path"] = str(root / suffix)
    return items


def evaluate_one(config, root, name):
    from diffdistill.evaluation import run

    items = {spec["name"]: spec for spec in models(config, root)}
    folder = root / "shards" / name
    run(dict(config, output=str(folder), models=[items[name]]))


def gather(config, root, parts):
    """Collect a disjoint set of evaluation shards with identical inputs."""
    final = root / "final"
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite {final}")
    staging = root / ".final-pending"
    if staging.exists():
        raise FileExistsError(f"Check incomplete output at {staging}")
    staging.mkdir()
    specs = models(config, root)
    expected = {m["name"]: m for m in specs}
    merged = {}
    environment = noise = test = None
    for part in parts:
        if not complete(part):
            raise ValueError(f"Unfinished evaluation: {part}")
        info = load(part / "summary.json")
        env = load(part / "environment.json")
        current = info["provenance"]["noise_sha256"]
        if current != sha256(part / "noise.pt"):
            raise ValueError("Noise file changed after evaluation")
        if noise is not None and (noise != current or env != environment):
            raise ValueError("Different evaluation inputs or environments")
        noise, environment = current, env
        reference = info["provenance"].get("test_pixels_sha256")
        if reference is not None and test not in (None, reference):
            raise ValueError("Test sets differ")
        test = reference or test
        for name, row in info["models"].items():
            if name in merged or name not in expected:
                raise ValueError(f"Unexpected duplicate or model: {name}")
            src = part / name
            metrics = load(src / "metrics.json")
            if metrics.get("noise_sha256", noise) != noise:
                raise ValueError("Model used a different noise tensor")
            metrics["noise_sha256"] = noise
            metrics["sampling_includes"] = (
                "DDIM, uint8 conversion and CPU transfer"
            )
            dest = staging / name
            dest.mkdir()
            for file in ("README.md", "samples.png", "features-images.json"):
                if (src / file).exists():
                    (dest / file).write_bytes((src / file).read_bytes())
            save_json(dest / "metrics.json", metrics)
            merged[name] = row
    if merged.keys() != expected.keys() or not test:
        raise ValueError("Incomplete model set or missing test provenance")
    save_json(
        staging / "config.json", dict(config, models=specs, output=str(final))
    )
    save_json(staging / "environment.json", environment)
    save_json(
        staging / "summary.json",
        {
            "provenance": {"noise_sha256": noise, "test_pixels_sha256": test},
            "device": environment["device"],
            "models": merged,
        },
    )
    save_json(staging / "run.json", {"status": "complete"})
    (staging / "README.md").write_text(
        "# Сравнение на CIFAR-10 test\n\n"
        "Сводка и отдельные измерения на одном наборе из 10 000 шумов.\n"
    )

    shutil.copyfile(parts[0] / "noise.pt", staging / "noise.pt")
    staging.rename(final)


def prepare_reference(folder, gpus):
    """Cache the real split once before concurrent readers start."""
    child(
        [
            "-c",
            "from diffdistill.metrics import features;"
            f"features({str(folder)!r}, 'auto')",
        ],
        gpus[0],
        folder.parent / f"{folder.name}-cache.log",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-one")
    parser.add_argument("--only-evaluate", action="store_true")
    args = parser.parse_args()
    config = load(ROOT / "configs/stage2.json")
    os.chdir(ROOT)
    root = args.root.resolve()
    if root.is_relative_to(ROOT):
        root = root.relative_to(ROOT)
    if args.eval_one:
        evaluate_one(config, root, args.eval_one)
        return
    if root.exists() and not (args.resume or args.only_evaluate):
        parser.error("Choose a fresh directory or pass --resume.")
    if args.resume and complete(root / "final"):
        print("Final evaluation already complete.")
        return
    if args.gpus:
        if len(set(args.gpus)) != len(args.gpus):
            parser.error("Each GPU may only be assigned once.")
        for gpu in args.gpus:
            device(f"cuda:{gpu}")
    gpus = args.gpus or [None]
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not args.only_evaluate:
        prepare_reference(ROOT / "data/cifar10-val", gpus)
        train(config, root, logs, gpus, args.resume)
    prepare_reference(ROOT / "data/cifar10-test", gpus)
    names = [spec["name"] for spec in models(config, root)]

    def evaluate(name, gpu):
        shard = root / "shards" / name
        if args.resume and complete(shard):
            return
        if args.resume and shard.exists():
            archive_interrupted(shard)
        child(
            [__file__, "--root", str(root), "--eval-one", name],
            gpu,
            logs / f"test-{name}.log",
        )

    pool_run(names, gpus, evaluate)
    gather(config, root, [root / "shards" / name for name in names])


if __name__ == "__main__":
    main()
