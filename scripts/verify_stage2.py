"""Audit published stage-2 logs, provenance and metrics without model files.

This checks internal consistency, not a fresh FID computation. All group
values follow training-seed order. A paired difference is GAN minus PD.
"""

import argparse
import hashlib
import json
import math
import re
import statistics as stats
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GRID = [round(999 * (31 - i) / 31) for i in range(32)] + [-1]
TIMING = "timing_median_ms_per_image"
TEST = (
    "fid",
    "precision",
    "recall",
    TIMING,
    "timing_images_per_second",
    "sampling_ms_per_image",
    "near_duplicate_fraction_fake",
    "nn_distance_fake",
)
GAN = (
    "gan_loss",
    "gan_norm",
    "d_loss",
    "d_norm",
    "d_real",
    "d_fake",
    "saturated",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(record, **fields):
    for key, expected in fields.items():
        require(key in record and record[key] == expected, f"Unexpected {key}")


def digest(value):
    require(re.fullmatch("[a-f0-9]{64}", value), "Invalid SHA-256")
    return value


def read(path):
    """Reject nonstandard JSON numbers, including NaN from training logs."""

    def number(token):
        value = float(token)
        require(math.isfinite(value), f"Non-finite number in {path}")
        return value

    def decode(content):
        return json.loads(content, parse_float=number, parse_constant=number)

    content = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [decode(line) for line in content.splitlines()]
    return decode(content)


def close(actual, expected, field):
    require(
        math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9),
        f"Inconsistent {field}",
    )


def check_scores(row, k):
    match(row, knn_k=k)
    require(row["fid"] >= 0, "Invalid FID")
    for key in ("precision", "recall"):
        require(0 <= row[key] <= 1, f"Invalid {key}")


def check_run(folder, protocol, hardware):
    match(read(folder / "run.json"), status="complete")
    config = read(folder / "config.json")
    match(config, **protocol)
    match(read(folder / "environment.json"), **hardware)
    return config


def training(folder, result, config, nfe, weight=None):
    """Validate one stage and return the PD pair sequence and diagnostics."""
    steps = config[
        "updates_per_stage" if weight is None else "continuation_updates"
    ]
    progress = read(folder / "progress.json")
    match(progress, step=steps, target=steps)
    match(result, updates=steps)
    log = read(folder / "log.jsonl")
    require(len(log) == steps, f"Missing updates in {folder}")
    for i, row in enumerate(log, 1):
        match(row, step=i)
        pair = row["pair"]
        require(type(pair) is int and 0 <= pair < nfe, f"Invalid pair #{i}")
        require(row["seconds"] > 0, "Invalid update duration")
        for key in ("pd_loss", "pd_norm", "g_norm", "lr"):
            require(row[key] >= 0, f"Invalid {key} at step {i}")
        if weight:
            require(
                all(type(row[key]) in (int, float) for key in GAN),
                "Missing GAN measurements",
            )
            require(0 <= row["saturated"] <= 1, "Invalid saturation")
            require(
                min(row["d_loss"], row["gan_norm"], row["d_norm"]) >= 0,
                "Invalid discriminator loss or gradient norm",
            )
        else:
            require(all(row[key] is None for key in GAN), "GAN in PD run")

    total = math.fsum(r["seconds"] for r in log)
    times = result["seconds_per_update"]
    close(times["total"], total, "training seconds")
    close(times["mean"], total / steps, "seconds_per_update")
    val = read(folder / "validation.jsonl")
    schedule = list(range(0, steps, config["evaluation_every_updates"]))
    require(
        [r["step"] for r in val] == [*schedule, steps],
        f"Missing validation steps in {folder}",
    )
    for row in val:
        match(
            row,
            generated=config["validation_generated_samples"],
            reference=config["validation_reference_samples"],
        )
        check_scores(row, config["diversity_knn_k"])
        require(0 <= row["near_duplicate_fraction"] <= 1, "Invalid duplicates")
    last = result["last_validation"]
    # train_loop rounds JSONL to six places but preserves raw final scores.
    require(
        val[-1] == {k: round(v, 6) for k, v in last.items()},
        f"Final validation mismatch in {folder}",
    )
    check_scores(last, config["diversity_knn_k"])
    metrics = {
        "training_seconds": total,
        "seconds_per_update": total / steps,
        "peak_memory_bytes": progress["peak_memory_bytes"],
        "g_norm_max": max(r["g_norm"] for r in log),
        "clip_fraction": sum(r["g_norm"] > config["grad_clip"] for r in log)
        / steps,
        **{f"validation_{k}": last[k] for k in ("fid", "precision", "recall")},
    }
    mean_fields = ["pd_loss", "pd_norm"]
    if weight:
        mean_fields += [
            "gan_loss",
            "d_loss",
            "d_norm",
            "gan_norm",
            "saturated",
        ]
        metrics["saturated_max"] = max(r["saturated"] for r in log)
    for key in mean_fields:
        metrics[key + "_mean"] = stats.fmean(r[key] for r in log)
    return [r["pair"] for r in log], metrics


def checkpoints(root, protocol, hardware):
    """Bind each student to one completed run and a shared parent per seed."""
    seen = set()
    prefix = Path(
        read(root / "final/config.json").get("output", "results/stage2/final")
    ).parent
    for seed in protocol["training_seeds"]:
        folder = root / f"seed{seed}-progressive"
        config = check_run(folder, protocol, hardware)
        match(config, seed=seed)
        common = read(folder / "common.json")
        path = str(prefix / folder.name / "checkpoint-common.pt")
        match(
            common,
            path=path,
            global_step=protocol["updates_per_stage"],
            teacher_grid=GRID[::4],
            student_grid=GRID[::8],
        )
        parent = digest(common["sha256"])
        require(parent not in seen, "Reused parent across training seeds")
        seen.add(parent)
        for nfe in protocol["student_steps"]:
            stage = common["stages"][str(nfe)]
            match(
                stage,
                teacher_grid=GRID[:: 16 // nfe],
                student_grid=GRID[:: 32 // nfe],
            )
            _, data = training(folder / f"stage-{nfe}", stage, config, nfe)
        identity = dict(
            kind="checkpoint",
            seed=seed,
            weights="ema",
            init_sha256=None,
            checkpoint=path,
            checkpoint_sha256=parent,
            global_step=common["global_step"],
            gan_weight=0,
        )
        yield f"seed{seed}-C", "C", identity, data
        for weight in protocol["gan_weights"]:
            group = f"lambda{weight:g}"
            name = f"seed{seed}-{group}"
            branch = root / name
            config = check_run(branch, protocol, hardware)
            match(
                config,
                seed=seed,
                gan_weight=weight,
                init=path,
                init_sha256=parent,
                init_global_step=common["global_step"],
            )
            result = read(branch / "final.json")
            match(result, gan_weight=weight, init_sha256=parent)
            pairs, data = training(branch, result, config, 4, weight)
            match(result, peak_memory_bytes=data["peak_memory_bytes"])
            if weight == 0:
                reference = pairs
            require(pairs == reference, f"Unpaired PD trajectory in {name}")
            sha = digest(result["checkpoint_sha256"])
            require(sha not in seen, f"Reused checkpoint in {name}")
            seen.add(sha)
            yield (
                name,
                group,
                dict(
                    identity,
                    init_sha256=parent,
                    gan_weight=weight,
                    global_step=result["updates"],
                    checkpoint=str(prefix / name / "checkpoint.pt"),
                    checkpoint_sha256=sha,
                ),
                data,
            )


def timing(row, config):
    count = config["final_generated_samples"]
    batch = config["timing_batch_size"]
    raw = row["batch_durations_seconds"]
    repeats = row["timing_repeats_seconds"]
    match(row, timing_batch_size=batch)
    require(
        len(raw) == math.ceil(count / config["final_batch_size"]),
        "Missing generation times",
    )
    require(len(repeats) == config["timing_repeats"], "Missing repeats")
    require(min(*raw, *repeats) > 0, "Non-positive duration")
    total, median = math.fsum(raw), stats.median(repeats)
    close(row["sampling_seconds"], total, "sampling_seconds")
    close(row["sampling_ms_per_image"], 1000 * total / count, "sampling time")
    close(row[TIMING], 1000 * median / batch, TIMING)
    close(row["timing_images_per_second"], batch / median, "throughput")


def evaluate(folder, config, summary, spec, identity, noise):
    name, steps = spec["name"], spec["steps"]
    count = config["final_generated_samples"]
    row = read(folder / "metrics.json")
    match(
        row,
        name=name,
        status="complete",
        device=summary["device"],
        num_samples=count,
        fid_generated_count=count,
        fid_reference_count=count,
        fid_reference=f"cifar10-test-{count}",
        seed=config["test_seed"],
        noise_sha256=noise,
        timesteps=GRID[:: 32 // steps],
        nfe_per_image=steps,
    )
    match(row["identity"], **identity)
    match(row["generated_images"], count=count)
    for key in ("images_sha256", "pixels_sha256"):
        digest(row["generated_images"][key])
    protocol = row["fid_feature_protocol"]
    match(
        protocol,
        extractor="inception-v3-compat",
        features=2048,
        weights_sha256=digest(row["inception_weights_sha256"]),
        dtype="float32",
        device=row["device"],
    )
    check_scores(row, config["diversity_knn_k"])
    timing(row, config)
    for kind in ("fake", "real"):
        require(row[f"nn_distance_{kind}"] >= 0, "Invalid image distance")
        require(
            0 <= row[f"near_duplicate_fraction_{kind}"] <= 1,
            "Invalid near-duplicate fraction",
        )
    match(
        summary["models"][name],
        **{
            k: row[k]
            for k in (*TEST, "nn_distance_real", "nfe_per_image", "identity")
        },
    )
    with Image.open(folder / "samples.png") as image:
        require(image.format == "PNG" and image.mode == "RGB", "Bad samples")
        image.verify()
    return row


def describe(values):
    return {
        "values": values,
        "mean": stats.fmean(values),
        "std": stats.stdev(values) if len(values) > 1 else None,
    }


def aggregate(records):
    """Use paired deltas, but apply H2's FID threshold to group means."""
    groups = {}
    for group, rows in records.items():
        groups[group] = {
            key: describe([r[key] for r in rows]) for key in rows[0]
        }
    paired = {}
    control = groups["lambda0"]
    for name, branch in groups.items():
        if not name.startswith("lambda") or name == "lambda0":
            continue
        delta = {}
        for key, base in control.items():
            pairs = zip(branch[key]["values"], base["values"], strict=True)
            delta[key] = describe([a - b for a, b in pairs])
        baseline = control["fid"]["mean"]
        reduction = (
            100 * (1 - branch["fid"]["mean"] / baseline) if baseline else None
        )
        delta["fid_reduction_pct"] = reduction
        delta["meets_numeric_thresholds"] = (
            reduction is not None
            and reduction >= 5 - 1e-10
            and delta["validation_recall"]["mean"] >= -0.02 - 1e-10
        )
        paired[name] = delta
    return {"groups": groups, "paired_vs_pd": paired}


def check_intermediate(root, protocol, hardware, baseline, provenance):
    """Check optional 16/8-step ablations against the main experiment."""
    prefix = Path(read(root / "final/config.json")["output"]).parent
    first, *others = protocol["training_seeds"]
    panels = {"controls": first, "intermediate": first}
    panels.update({f"intermediate-{seed}": seed for seed in others})
    controls = {}
    for part, seed in panels.items():
        folder = root / part
        if not folder.exists():
            continue
        cfg = check_run(folder, protocol, hardware)
        summary = read(folder / "summary.json")
        match(summary, device=hardware["device"])
        match(summary["provenance"], **provenance)
        expected = set()
        for nfe in (16, 8):
            if part == "controls":
                name = f"teacher-{nfe}"
                identity = dict(kind="teacher", weights="frozen")
            else:
                name = f"seed{seed}-PD-{nfe}"
                path = prefix / f"seed{seed}-progressive" / f"stage-{nfe}"
                identity = dict(
                    kind="checkpoint",
                    weights="ema",
                    seed=seed,
                    checkpoint=str(path / "checkpoint.pt"),
                    init_sha256=None,
                    gan_weight=0,
                    global_step=protocol["updates_per_stage"],
                )
            expected.add(name)
            spec = {"steps": nfe, "name": name, "kind": identity["kind"]}
            if "checkpoint" in identity:
                spec["path"] = identity["checkpoint"]
            require(spec in cfg["models"], f"Unexpected control {name}")
            row = evaluate(
                folder / name,
                cfg,
                summary,
                spec,
                identity,
                provenance["noise_sha256"],
            )
            group = name
            if part != "controls":
                digest(row["identity"]["checkpoint_sha256"])
                group = f"PD-{nfe}"
            measured = {k: row[k] for k in TEST}
            measured["speedup_vs_teacher"] = baseline[TIMING] / row[TIMING]
            measured["seed"] = seed if part != "controls" else None
            controls.setdefault(group, []).append(measured)
            for key in ("fid_feature_protocol", "sampler", "timing_excludes"):
                require(row[key] == baseline[key], f"{name} changed {key}")
        require(set(summary["models"]) == expected, "Bad controls")
    result = {}
    for group, rows in controls.items():
        result[group] = {
            k: describe([row[k] for row in rows])
            for k in (*TEST, "speedup_vs_teacher")
        }
        result[group]["seeds"] = [r["seed"] for r in rows if r["seed"]]
    return result


def verify_local_files(root):
    """Verify actual private weights and noise with the public digests."""
    root = Path(root)
    prefix = Path(read(root / "final/config.json")["output"]).parent
    checked = {}
    for folder in [root / "final", *root.glob("intermediate*")]:
        summary = read(folder / "summary.json")
        for model in summary["models"].values():
            source = model["identity"]
            if source["kind"] == "checkpoint":
                suffix = Path(source["checkpoint"]).relative_to(prefix)
                require(".." not in suffix.parts, "Invalid checkpoint path")
                checked[root / suffix] = source["checkpoint_sha256"]
    info = read(root / "final/summary.json")
    checked[root / "final/noise.pt"] = info["provenance"]["noise_sha256"]
    for path, digest in checked.items():
        with path.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").hexdigest()
        require(value == digest, f"Mismatch in {path}")
    return len(checked)


def verify_duration(folder, parent, primary):
    """Verify two saved EMA states from one independent PD continuation."""
    folder = Path(folder)
    train, test = folder / "train", folder / "test"
    hardware = {
        k: read(train / "environment.json")[k] for k in ("device", "gpu")
    }
    protocol = read(ROOT / "configs/stage2.json")
    overrides = ("device", "status", "continuation_updates")
    expected = {k: v for k, v in protocol.items() if k not in overrides}
    expected.update(
        seed=17,
        gan_weight=0,
        init_sha256=parent,
        continuation_updates=3000,
        init_global_step=protocol["updates_per_stage"],
    )
    config = check_run(train, expected, hardware)
    result = read(train / "final.json")
    match(result, init_sha256=parent, gan_weight=0)
    training(train, result, config, 4, weight=0)
    test_config = check_run(test, expected, hardware)
    summary = read(test / "summary.json")
    match(summary, device=hardware["device"])
    provenance = primary["provenance"]
    match(
        summary["provenance"],
        **{k: provenance[k] for k in ("noise_sha256", "test_pixels_sha256")},
    )
    scores = {}
    specs = {m["name"]: m for m in test_config["models"]}
    require(
        set(specs) == set(summary["models"]) == {"pd-1000", "pd-3000"},
        "Invalid duration checkpoints",
    )
    for step in (1000, 3000):
        name = f"pd-{step}"
        spec = specs[name]
        match(spec, kind="checkpoint", steps=4)
        identity = dict(
            kind="checkpoint",
            weights="ema",
            init_sha256=parent,
            global_step=step,
            gan_weight=0,
            seed=17,
            checkpoint=spec["path"],
        )
        row = evaluate(
            test / name,
            config,
            summary,
            spec,
            identity,
            provenance["noise_sha256"],
        )
        digest(row["identity"]["checkpoint_sha256"])
        if step == 3000:
            match(
                row["identity"], checkpoint_sha256=result["checkpoint_sha256"]
            )
        scores[step] = row
    out = dict(
        summary,
        seed=17,
        gan_weight=0,
        init_sha256=parent,
        validation=read(train / "validation.jsonl"),
        delta_3000_minus_1000={
            k: scores[3000][k] - scores[1000][k]
            for k in ("fid", "precision", "recall")
        },
    )
    if (folder / "summary.json").is_file():
        require(
            read(folder / "summary.json") == out, "Duration summary mismatch"
        )
    return out


def verify_extended(root, folder):
    """Audit resumed branches independently of the primary estimates."""
    root, folder = Path(root), Path(folder)
    base = read(root / "final/summary.json")
    noise = base["provenance"]["noise_sha256"]
    reference = {}
    results = {}
    for branch in sorted(folder.glob("seed*-lambda*")):
        name = branch.name
        source = root / name
        prior = read(source / "final.json")
        start = base["models"][name]
        match(
            read(branch / "source.json"),
            source=name,
            start_step=1000,
            source_sha256=prior["checkpoint_sha256"],
            init_sha256=prior["init_sha256"],
        )
        config = read(source / "config.json")
        for key in ("output", "device"):
            config.pop(key)
        config.update(continuation_updates=3000, resume=True)
        env = read(branch / "environment.json")
        actual = check_run(branch, config, {"device": env["device"]})
        final = read(branch / "final.json")
        weight = config["gan_weight"]
        match(final, init_sha256=prior["init_sha256"], gan_weight=weight)
        pairs, _ = training(branch, final, actual, 4, weight=weight)
        require(
            pairs == reference.setdefault(config["seed"], pairs),
            f"Extended PD transitions differ for {name}",
        )
        for file in ("log.jsonl", "validation.jsonl"):
            prefix = read(source / file)
            require(
                read(branch / file)[: len(prefix)] == prefix,
                f"Changed original {file} in {name}",
            )
        comparison = read(branch / "comparison.json")
        match(comparison, name=name, start=start, noise_sha256=noise)
        end = comparison["end"]
        identity = dict(
            start["identity"],
            global_step=3000,
            checkpoint=str(Path(actual["output"]) / "checkpoint.pt"),
            checkpoint_sha256=digest(final["checkpoint_sha256"]),
        )
        test = branch / "test"
        if (test / name).is_dir():
            test = test / name
        row = evaluate(
            test,
            config,
            {"device": env["device"], "models": {name: end}},
            dict(name=name, steps=4),
            identity,
            noise,
        )
        original = read(root / "final" / name / "metrics.json")
        match(
            row, inception_weights_sha256=original["inception_weights_sha256"]
        )
        for field in ("fid", "precision", "recall"):
            close(
                comparison["delta"][field],
                row[field] - start[field],
                f"{name} {field}",
            )
        results[name] = comparison
    require(results, "No completed extensions")
    return results


def verify(root=ROOT / "results/stage2"):
    """Verify a portable public tree and return group statistics."""
    root = Path(root)
    config = read(ROOT / "configs/stage2.json")
    match(
        config,
        training_seeds=[17, 42, 73],
        gan_weights=[0, 0.001, 0.01, 0.1],
        teacher_steps=32,
        student_steps=[16, 8, 4],
    )
    protocol = {
        k: v
        for k, v in config.items()
        if not k.startswith(("pilot_", "planned_"))
        and k not in ("status", "device")
    }
    final = root / "final"
    env = read(final / "environment.json")
    hardware = {k: env[k] for k in ("device", "gpu")}
    require(env["device"] and env["device"] != "auto", "No actual device")
    if env["device"].startswith("cuda"):
        require(env["gpu"], "Missing GPU model")
    evaluated = check_run(final, protocol, hardware)
    summary = read(final / "summary.json")
    match(summary, device=env["device"])
    test = read(ROOT / "results/data-test.json")
    match(
        test,
        count=config["final_generated_samples"],
        revision=config["dataset_revision"],
    )
    match(
        summary["provenance"], test_pixels_sha256=digest(test["pixels_sha256"])
    )
    noise = digest(summary["provenance"]["noise_sha256"])
    teacher = {"kind": "teacher", "weights": "frozen"}
    runs = [(name, name, teacher, {}) for name in ("teacher-32", "teacher-4")]
    runs.extend(checkpoints(root, protocol, hardware))
    specs = {s["name"]: s for s in evaluated["models"]}
    require(
        set(specs) == {run[0] for run in runs} == set(summary["models"])
        and len(specs) == len(evaluated["models"]),
        "Model list mismatch",
    )
    records = {}
    for name, group, identity, data in runs:
        spec = specs[name]
        match(
            spec,
            steps=32 if name == "teacher-32" else 4,
            kind=identity["kind"],
        )
        if data:
            match(spec, path=identity["checkpoint"])
        row = evaluate(final / name, config, summary, spec, identity, noise)
        if name == "teacher-32":
            baseline = row
            previous = read(ROOT / "results/baseline/metrics.json")
            match(
                row,
                inception_weights_sha256=previous["inception_weights_sha256"],
            )
        close(
            row["nn_distance_real"],
            baseline["nn_distance_real"],
            "reference distance",
        )
        for key in (
            "fid_feature_protocol",
            "fid_features",
            "fid_protocol",
            "sampler",
            "timing_excludes",
            "near_duplicate_fraction_real",
        ):
            require(row[key] == baseline[key], f"{name} changed {key}")
        data.update({k: row[k] for k in TEST})
        data["speedup_vs_teacher"] = baseline[TIMING] / row[TIMING]
        records.setdefault(group, []).append(data)
    controls = {}
    if (root / "controls").exists() or any(root.glob("intermediate*")):
        controls = check_intermediate(
            root,
            protocol,
            hardware,
            baseline,
            {
                k: summary["provenance"][k]
                for k in ("noise_sha256", "test_pixels_sha256")
            },
        )
    if (root / "duration").exists():
        parent = read(root / "seed17-progressive/common.json")
        verify_duration(root / "duration", parent["sha256"], summary)
    return {
        **hardware,
        "seeds": config["training_seeds"],
        "gan_weights": config["gan_weights"],
        "noise_sha256": noise,
        "updates_per_stage": config["updates_per_stage"],
        "continuation_updates": config["continuation_updates"],
        "controls": controls,
        **aggregate(records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--extended", type=Path)
    parser.add_argument(
        "--local-files",
        action="store_true",
        help="Also check saved weights and test noise",
    )
    args = parser.parse_args()
    try:
        report = verify(args.root)
        extra = args.extended or args.root / "extended"
        if args.extended or extra.is_dir():
            count = len(verify_extended(args.root, extra))
            print(f"Extended runs OK: {count}")
        if args.local_files:
            count = verify_local_files(args.root)
            print(f"SHA-256 OK for {count} private files")
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"Stage 2 OK: {len(report['seeds'])} seeds, "
        f"{len(report['groups'])} groups, {report['device']}"
    )


if __name__ == "__main__":
    main()
