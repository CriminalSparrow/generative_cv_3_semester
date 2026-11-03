"""Check required artifacts and actual measured-baseline consistency."""

import json
import subprocess
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def main():
    required = [
        "README.md",
        "requirements-lock.txt",
        "reports/stage1_report.pdf",
        "results/assets.json",
        "results/data-train.json",
        "results/data-test.json",
        "results/split.json",
        "results/baseline/metrics.json",
        "results/baseline/architecture.json",
        "results/baseline/environment.json",
        "results/baseline/samples.png",
        "private/defense/guide.md",
        "docs/method.md",
        "docs/experiments.md",
    ]
    for name in required:
        assert (ROOT / name).is_file(), f"Missing {name}"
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
        "private",
        "private/defense",
    ]
    for name in owned_dirs:
        assert (ROOT / name / "README.md").is_file(), name
    metrics = json.loads((ROOT / "results/baseline/metrics.json").read_text())
    assert metrics["status"] == "complete"
    assert 0 < metrics["fid"] < 1000
    assert metrics["fid_generated_count"] == metrics["num_samples"] == 2048
    assert metrics["fid_reference_count"] == 10000
    assert metrics["nfe_per_image"] == len(metrics["timesteps"]) - 1 == 32
    assert metrics["forward_calls_generation"] == 64 * 32
    assert len(metrics["timing_repeats_seconds"]) == 3
    assert metrics["sampling_seconds"] > 0
    arch = json.loads(
        (ROOT / "results/baseline/architecture.json").read_text()
    )
    for key in (
        "teacher_frozen",
        "student_trainable",
        "state_dict_equal",
        "independent_storage",
    ):
        assert arch[key] is True, key
    pdf = PdfReader(ROOT / "reports/stage1_report.pdf")
    assert 4 <= len(pdf.pages) <= 6, f"Report has {len(pdf.pages)} pages"
    text = "\n".join(page.extract_text() for page in pdf.pages)
    assert f"{metrics['fid']:.3f}" in text
    assert "Progressive" in text and "GAN" in text
    assert "\ufffd" not in text, "Broken font extraction"
    ignored = subprocess.run(
        ["git", "check-ignore", "private/defense/guide.md"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "private/defense/guide.md" in ignored.stdout
    tracked_private = subprocess.check_output(
        ["git", "ls-files", "private/"], cwd=ROOT, text=True
    )
    assert not tracked_private, "Private materials accidentally tracked"
    print(f"Submission OK: {len(pdf.pages)} pages, FID={metrics['fid']:.3f}")


if __name__ == "__main__":
    main()
