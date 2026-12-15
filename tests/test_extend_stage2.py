"""Exercise isolated re-use of a completed continuation on a small fixture."""

import importlib.util
import json
from pathlib import Path

import pytest

from diffdistill.runtime import save_json, sha256

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "extend_stage2", ROOT / "scripts/extend_stage2.py"
)
extension = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extension)


@pytest.fixture
def original(tmp_path):
    name = "seed17-lambda0.01"
    root = tmp_path / "baseline"
    source, final = root / name, root / "final"
    source.mkdir(parents=True)
    final.mkdir()
    (source / "checkpoint.pt").write_bytes(b"original")
    for log in ("log.jsonl", "validation.jsonl"):
        (source / log).write_text("{}\n")
    (final / "noise.pt").write_bytes(b"noise")
    digest = sha256(source / "checkpoint.pt")
    save_json(source / "run.json", {"status": "complete"})
    save_json(
        source / "config.json",
        dict(continuation_updates=1000, init_sha256="shared", gan_weight=0.01),
    )
    save_json(
        source / "final.json",
        dict(updates=1000, init_sha256="shared", checkpoint_sha256=digest),
    )
    row = dict(
        identity=dict(checkpoint_sha256=digest),
        fid=1.5,
        precision=0.6,
        recall=0.4,
    )
    save_json(
        final / "summary.json",
        dict(
            provenance=dict(noise_sha256=sha256(final / "noise.pt")),
            models={name: row},
        ),
    )
    return root, tmp_path / "extra", name


@pytest.mark.parametrize(
    "file", ["final/noise.pt", "seed17-lambda0.01/checkpoint.pt"]
)
def test_modified_source_is_rejected(original, file):
    root, out, name = original
    (root / file).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source artifacts"):
        extension.extend(root, out, name)
    assert not out.exists()


def test_extension_keeps_original_untouched(original, monkeypatch):
    root, out, name = original
    folder = out / name

    def train(cfg):
        assert cfg["resume"] and cfg["continuation_updates"] == 3000
        assert cfg["device"] == "cpu" and cfg["gan_weight"] == 0.01
        assert Path(cfg["output"]) == folder
        for file in ("checkpoint.pt", "log.jsonl", "validation.jsonl"):
            assert (folder / file).read_bytes() == (
                root / name / file
            ).read_bytes()
        (folder / "checkpoint.pt").write_bytes(b"extended")

    def evaluate(cfg):
        assert cfg["models"][0]["weights"] == "ema"
        assert cfg["test_noise_sha256"] == sha256(root / "final/noise.pt")
        test = Path(cfg["output"])
        test.mkdir()
        row = dict(fid=1.0, precision=0.6, recall=0.4)
        save_json(test / "summary.json", dict(models={name: row}))

    monkeypatch.setattr(extension.training, "run_continuation", train)
    monkeypatch.setattr(extension.evaluation, "run", evaluate)
    extension.extend(root, out, name, "cpu")
    result = json.loads((folder / "comparison.json").read_text())
    assert result["delta"] == dict(fid=-0.5, precision=0, recall=0)
    assert (root / name / "checkpoint.pt").read_bytes() == b"original"
    with pytest.raises(FileExistsError):
        extension.extend(root, out, name, "cpu")
