"""Regression tests for failures before the first validation checkpoint."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "runner", ROOT / "scripts/run_stage2.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_jobs_finish_independently():
    processed = []

    def job(n, gpu):
        assert gpu == 0
        if n == 1:
            raise OSError("Interrupted")
        processed.append(n)

    with pytest.raises(ExceptionGroup) as errors:
        runner.pool_run(range(5), [0], job)
    assert processed == [0, 2, 3, 4]
    assert isinstance(errors.value.exceptions[0], OSError)


def test_archive_preserves_unfinished_and_rejects_unknown(tmp_path):
    folder = tmp_path / "trial"
    folder.mkdir()
    with pytest.raises(ValueError):
        runner.archive_interrupted(folder)
    status = folder / "run.json"
    status.write_text('{"status":"complete"}')
    with pytest.raises(ValueError):
        runner.archive_interrupted(folder)
    status.write_text('{"status":"initializing"}')
    runner.archive_interrupted(folder)
    assert not folder.exists()
    preserved = list(tmp_path.glob("interrupted-*/trial/run.json"))
    assert len(preserved) == 1
    assert runner.load(preserved[0])["status"] == "initializing"


def test_restart_when_first_validation_crashed(tmp_path, monkeypatch):
    config = {"training_seeds": [17], "gan_weights": [0.0, 0.01]}
    parent = tmp_path / "seed17-progressive"
    parent.mkdir()
    (parent / "run.json").write_text('{"status":"complete"}')
    for branch in ["seed17-lambda0", "seed17-lambda0.01"]:
        folder = tmp_path / branch
        folder.mkdir()
        (folder / "run.json").write_text('{"status":"initializing"}')
    (tmp_path / "seed17-lambda0/checkpoint.pt").touch()
    calls = {}
    monkeypatch.setattr(
        runner, "child", lambda args, gpu, log: calls.update({log.stem: args})
    )
    runner.train(config, tmp_path, tmp_path, [0], resume=True)
    assert set(calls) == {"seed17-lambda0", "seed17-lambda0.01"}
    assert "--resume" in calls["seed17-lambda0"]
    assert "--resume" not in calls["seed17-lambda0.01"]
    for args in calls.values():
        assert args[args.index("--init") + 1] == str(
            parent / "checkpoint-common.pt"
        )
