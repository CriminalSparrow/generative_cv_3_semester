"""Verify public submission artifacts; optionally check local private notes."""

import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    """Use runtime checks that remain active under ``python -O``."""
    if not condition:
        raise ValueError(message)


def load_json(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def positive_integer(value, name):
    require(type(value) is int and value > 0, f"Invalid {name}: {value}")
    return value


def finite_number(value, name, *, allow_zero=False):
    valid = (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and (value >= 0 if allow_zero else value > 0)
    )
    require(valid, f"Invalid {name}: {value}")
    return value


def check_close(actual, expected, name):
    finite_number(actual, name)
    require(
        math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9),
        f"Inconsistent {name}: {actual} != {expected}",
    )


def verify_metrics(root):
    """Cross-check stored configuration, timings, counts and provenance."""
    metrics = load_json(root, "results/baseline/metrics.json")
    config = load_json(root, "results/baseline/config.json")
    require(metrics["status"] == "complete", "Baseline is not complete")
    finite_number(metrics["fid"], "FID", allow_zero=True)
    require(metrics["config"] == config, "Metrics/config snapshot mismatch")
    count = positive_integer(config["num_samples"], "num_samples")
    batch = positive_integer(config["batch_size"], "batch_size")
    steps = positive_integer(config["teacher_steps"], "teacher_steps")
    require(count >= 2, "FID requires at least two generated images")
    require(
        metrics["fid_generated_count"] == metrics["num_samples"] == count,
        "Generated count does not match config",
    )
    require(metrics["seed"] == config["seed"], "Noise seed mismatch")
    test = load_json(root, "results/data-test.json")
    train = load_json(root, "results/data-train.json")
    require(
        metrics["fid_reference_count"] == test["count"],
        "FID reference count does not match the dataset manifest",
    )
    require(
        config["dataset_revision"] == test["revision"] == train["revision"],
        "Dataset revisions do not match the baseline config",
    )
    require(
        config["fid_reference"] == f"cifar10-test-{test['count']}",
        "Unexpected FID reference protocol",
    )
    assets = load_json(root, "results/assets.json")
    require(
        assets["model_id"] == config["model_id"]
        and assets["revision"] == config["revision"],
        "Teacher revision does not match the baseline config",
    )
    grid = metrics["timesteps"]
    require(
        len(grid) == steps + 1 and metrics["nfe_per_image"] == steps,
        "NFE/grid length does not match config",
    )
    require(
        all(type(t) is int for t in grid)
        and grid[0] == 999
        and grid[-1] == -1
        and all(a > b for a, b in zip(grid[:-1], grid[1:])),
        "Invalid descending DDIM time grid",
    )
    batches = math.ceil(count / batch)
    require(
        metrics["forward_calls_generation"] == batches * steps,
        "Batched forward count does not match NFE and batch count",
    )
    durations = metrics["batch_durations_seconds"]
    require(len(durations) == batches, "Missing generation batch timings")
    for duration in durations:
        finite_number(duration, "batch duration")
    total = math.fsum(durations)
    check_close(metrics["sampling_seconds"], total, "sampling_seconds")
    check_close(
        metrics["sampling_ms_per_image"],
        1000 * total / count,
        "sampling_ms_per_image",
    )
    timing_batch = min(
        count,
        positive_integer(config["timing_batch_size"], "timing_batch_size"),
    )
    require(
        metrics["timing_batch_size"] == timing_batch,
        "Timing batch size does not match config",
    )
    repeated = metrics["timing_repeats_seconds"]
    repeats = positive_integer(config["timing_repeats"], "timing_repeats")
    require(len(repeated) == repeats, "Missing repeated timings")
    for duration in repeated:
        finite_number(duration, "repeat duration")
    median = statistics.median(repeated)
    check_close(
        metrics["timing_median_ms_per_image"],
        1000 * median / timing_batch,
        "timing_median_ms_per_image",
    )
    check_close(
        metrics["timing_images_per_second"],
        timing_batch / median,
        "timing_images_per_second",
    )
    return metrics


def verify(root=ROOT, *, include_private=False):
    """Validate public artifacts without requiring downloaded assets or Git."""
    root = Path(root).resolve()
    required = [
        "README.md",
        "requirements-lock.txt",
        "reports/stage1_report.pdf",
        "results/assets.json",
        "results/data-train.json",
        "results/data-test.json",
        "results/split.json",
        "results/baseline/metrics.json",
        "results/baseline/config.json",
        "results/baseline/architecture.json",
        "results/baseline/environment.json",
        "results/baseline/samples.png",
        "docs/method.md",
        "docs/experiments.md",
    ]
    owned_dirs = [
        "src",
        "src/diffdistill",
        "configs",
        "docs",
        "docs/references",
        "scripts",
        "tests",
        "data",
        "models",
        "results",
        "results/baseline",
        "reports",
    ]
    if include_private:
        required.append("private/defense/guide.md")
        owned_dirs.extend(["private", "private/defense"])
    for name in required:
        require((root / name).is_file(), f"Missing {name}")
    for name in owned_dirs:
        require(
            (root / name / "README.md").is_file(), f"Missing {name}/README"
        )
    metrics = verify_metrics(root)
    arch = load_json(root, "results/baseline/architecture.json")
    for key in (
        "teacher_frozen",
        "student_trainable",
        "state_dict_equal",
        "independent_storage",
    ):
        require(arch[key] is True, f"Architecture check failed: {key}")
    pdf = PdfReader(root / "reports/stage1_report.pdf")
    require(4 <= len(pdf.pages) <= 6, f"Report has {len(pdf.pages)} pages")
    text = "\n".join(page.extract_text() for page in pdf.pages)
    require(f"{metrics['fid']:.3f}" in text, "PDF/JSON FID mismatch")
    require("Progressive" in text and "GAN" in text, "Report content missing")
    require("\ufffd" not in text, "Broken font extraction")
    # A public git archive legitimately has no .git and no private directory.
    if (root / ".git").exists():
        tracked = subprocess.check_output(
            ["git", "ls-files", "private/"], cwd=root, text=True
        )
        require(not tracked, "Private materials accidentally tracked")
        if include_private:
            ignored = subprocess.run(
                ["git", "check-ignore", "private/defense/guide.md"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            require(
                ignored.returncode == 0,
                "Private materials are not excluded by Git",
            )
    elif include_private:
        rules = (root / ".gitignore").read_text().splitlines()
        require(
            "private/" in rules or "/private/" in rules,
            "Archive has no private/ ignore rule",
        )
    return {"pages": len(pdf.pages), "fid": metrics["fid"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-private",
        action="store_true",
        help="Also require the local ignored defense notes",
    )
    args = parser.parse_args()
    try:
        result = verify(include_private=args.include_private)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Submission invalid: {error}\n")
    print(f"Submission OK: {result['pages']} pages, FID={result['fid']:.3f}")


if __name__ == "__main__":
    main()
