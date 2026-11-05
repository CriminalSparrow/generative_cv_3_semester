"""Regression checks for public archives and inconsistent result metadata."""

import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_submission.py"
SPEC = importlib.util.spec_from_file_location("submission_verifier", SCRIPT)
VERIFIER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFIER)


@pytest.fixture(scope="module")
def public_archive():
    if (ROOT / ".git").exists():
        return subprocess.check_output(
            ["git", "archive", "--format=tar", "HEAD"], cwd=ROOT
        )
    # The test suite must also run after distribution as a public archive.
    stream = io.BytesIO()
    roots = [
        "README.md",
        "requirements-lock.txt",
        ".gitignore",
        "src",
        "docs",
        "configs",
        "scripts",
        "tests",
        "reports",
        "results",
        "data/README.md",
        "models/README.md",
    ]
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name in roots:
            path = ROOT / name
            paths = path.rglob("*") if path.is_dir() else [path]
            for item in paths:
                if (
                    item.is_file()
                    and "__pycache__" not in item.parts
                    and "images" not in item.parts
                    and item.suffix not in (".npy", ".pt")
                ):
                    archive.add(item, arcname=str(item.relative_to(ROOT)))
    return stream.getvalue()


@pytest.fixture
def public_tree(tmp_path, public_archive):
    with tarfile.open(fileobj=io.BytesIO(public_archive)) as archive:
        archive.extractall(tmp_path, filter="data")
    # Exercise the current verifier even before it has been committed.
    (tmp_path / "scripts/verify_submission.py").write_bytes(
        SCRIPT.read_bytes()
    )
    return tmp_path


def change_metrics(root, **changes):
    path = root / "results/baseline/metrics.json"
    metrics = json.loads(path.read_text())
    metrics.update(changes)
    path.write_text(json.dumps(metrics))


def test_public_archive_is_verifiable_without_local_assets(public_tree):
    assert not (public_tree / ".git").exists()
    assert not (public_tree / "private").exists()
    assert not (public_tree / "models/teacher").exists()
    assert not (public_tree / "data/cifar10-test").exists()
    process = subprocess.run(
        [sys.executable, "scripts/verify_submission.py"],
        cwd=public_tree,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "Submission OK" in process.stdout


def test_private_notes_are_an_explicit_optional_check(public_tree):
    with pytest.raises(ValueError, match="private/defense/guide.md"):
        VERIFIER.verify(public_tree, include_private=True)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fid": float("nan")}, "Invalid FID"),
        ({"fid": float("inf")}, "Invalid FID"),
        ({"fid": -1}, "Invalid FID"),
        ({"fid_generated_count": 32}, "Generated count"),
        ({"fid_reference_count": 32}, "reference count"),
        ({"forward_calls_generation": 32}, "forward count"),
        ({"nfe_per_image": 4}, "NFE/grid"),
        ({"sampling_seconds": 1}, "sampling_seconds"),
        ({"timing_median_ms_per_image": 1}, "median_ms_per_image"),
        ({"timing_images_per_second": 1}, "images_per_second"),
        ({"timing_repeats_seconds": [1]}, "Missing repeated timings"),
        ({"batch_durations_seconds": [1]}, "Missing generation"),
    ],
)
def test_inconsistent_measurements_rejected(public_tree, changes, message):
    change_metrics(public_tree, **changes)
    with pytest.raises(ValueError, match=message):
        VERIFIER.verify_metrics(public_tree)


def test_zero_fid_is_valid_for_identical_distributions(public_tree):
    change_metrics(public_tree, fid=0.0)
    assert VERIFIER.verify_metrics(public_tree)["fid"] == 0


def test_teacher_revision_mismatch_rejected(public_tree):
    path = public_tree / "results/assets.json"
    assets = json.loads(path.read_text())
    assets["revision"] = "wrong-model-revision"
    path.write_text(json.dumps(assets))
    with pytest.raises(ValueError, match="Teacher revision"):
        VERIFIER.verify_metrics(public_tree)


def test_validation_remains_active_under_python_optimization(public_tree):
    change_metrics(public_tree, status="interrupted")
    process = subprocess.run(
        [sys.executable, "-O", "scripts/verify_submission.py"],
        cwd=public_tree,
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode != 0
    assert "Baseline is not complete" in process.stderr
