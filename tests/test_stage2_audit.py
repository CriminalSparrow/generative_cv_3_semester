"""Tiny public audit tree, with no individual images or model weights."""

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from diffdistill.cli import final_models
from diffdistill.diffusion import time_grid

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "audit", ROOT / "scripts/verify_stage2.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

HW = {"device": "cpu", "gpu": None}
SCORES = {"fid": 10, "precision": 0.6, "recall": 0.5, "knn_k": 3}
GRID = time_grid(32)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(line) + "\n" for line in obj))
    else:
        path.write_text(json.dumps(obj))


def run(folder, config):
    write(folder / "run.json", {"status": "complete"})
    write(folder / "config.json", config)
    write(folder / "environment.json", HW)


def train(folder, nfe, weight=0):
    pd = dict(seconds=1, pd_loss=1, pd_norm=1, g_norm=1, lr=1e-5)
    gan = dict.fromkeys(audit.GAN, 0.1 if weight else None)
    log = [dict(pd, **gan, step=i, pair=i) for i in (1, 2)]
    val = dict(SCORES, generated=8, reference=12, near_duplicate_fraction=0)
    write(folder / "log.jsonl", log)
    write(folder / "validation.jsonl", [dict(val, step=i) for i in (0, 2)])
    write(
        folder / "progress.json", dict(step=2, target=2, peak_memory_bytes=0)
    )
    return dict(
        updates=2,
        teacher_grid=GRID[:: 16 // nfe],
        student_grid=GRID[:: 32 // nfe],
        last_validation=dict(val, step=2),
        seconds_per_update=dict(mean=1, total=2),
    )


def evaluation(folder, spec, identity):
    nfe = spec["steps"]
    row = dict(
        SCORES,
        name=spec["name"],
        device="cpu",
        identity=identity,
        status="complete",
        num_samples=8,
        seed=20261103,
        noise_sha256="1" * 64,
        timesteps=GRID[:: 32 // nfe],
        nfe_per_image=nfe,
        sampler="DDIM",
        sampling_seconds=0.8,
        sampling_ms_per_image=100,
        timing_batch_size=4,
        timing_repeats_seconds=[0.4, 0.1, 0.9],
        timing_median_ms_per_image=100,
        timing_images_per_second=10,
        batch_durations_seconds=[0.4, 0.4],
        timing_excludes="warmup",
        fid_generated_count=8,
        fid_reference_count=8,
        fid_reference="cifar10-test-8",
        fid_features="Inception",
        fid_protocol="RGB",
        nn_distance_fake=2,
        nn_distance_real=1,
        near_duplicate_fraction_fake=0,
        near_duplicate_fraction_real=0,
        inception_weights_sha256="2" * 64,
        fid_feature_protocol=dict(
            extractor="inception-v3-compat",
            features=2048,
            weights_sha256="2" * 64,
            dtype="float32",
            device="cpu",
        ),
        generated_images=dict(
            count=8, images_sha256="3" * 64, pixels_sha256="4" * 64
        ),
    )
    write(folder / "metrics.json", row)
    Image.new("RGB", (16, 16)).save(folder / "samples.png")
    return row


@pytest.fixture
def tree(tmp_path, monkeypatch):
    config = audit.read(ROOT / "configs/stage2.json")
    config.update(
        updates_per_stage=2,
        continuation_updates=2,
        final_batch_size=4,
        timing_batch_size=4,
        final_generated_samples=8,
        validation_generated_samples=8,
        validation_reference_samples=12,
    )
    write(tmp_path / "configs/stage2.json", config)
    write(
        tmp_path / "results/data-test.json",
        dict(
            count=8,
            revision=config["dataset_revision"],
            pixels_sha256="5" * 64,
        ),
    )
    write(
        tmp_path / "results/baseline/metrics.json",
        dict(inception_weights_sha256="2" * 64),
    )
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    root = tmp_path / "results/stage2"
    models = final_models(config)
    run(root / "final", dict(config, models=models))
    summary = dict(
        device="cpu",
        models={},
        provenance=dict(noise_sha256="1" * 64, test_pixels_sha256="5" * 64),
    )
    for i, spec in enumerate(models):
        name = spec["name"]
        identity = dict(kind="teacher", weights="frozen")
        if spec["kind"] == "checkpoint":
            sha = f"{i:064x}"
            seed = int(name.split("-")[0][4:])
            folder = tmp_path / Path(spec["path"]).parent
            if name.endswith("-C"):
                parent, path, weight = sha, spec["path"], 0
                run(folder, dict(config, seed=seed))
                stages = {
                    str(n): train(folder / f"stage-{n}", n) for n in (16, 8, 4)
                }
                write(
                    folder / "common.json",
                    dict(
                        path=path,
                        sha256=sha,
                        global_step=2,
                        student_grid=GRID[::8],
                        teacher_grid=GRID[::4],
                        stages=stages,
                    ),
                )
            else:
                weight = float(name.split("lambda")[1])
                run(
                    folder,
                    dict(
                        config,
                        seed=seed,
                        gan_weight=weight,
                        init=path,
                        init_sha256=parent,
                        init_global_step=2,
                    ),
                )
                write(
                    folder / "final.json",
                    dict(
                        train(folder, 4, weight),
                        gan_weight=weight,
                        init_sha256=parent,
                        checkpoint_sha256=sha,
                        peak_memory_bytes=0,
                    ),
                )
            identity = dict(
                kind="checkpoint",
                weights="ema",
                checkpoint=spec["path"],
                checkpoint_sha256=sha,
                init_sha256=parent if not name.endswith("-C") else None,
                global_step=2,
                seed=seed,
                gan_weight=weight,
            )
        summary["models"][name] = evaluation(
            root / "final" / name, spec, identity
        )
    write(root / "final/summary.json", summary)
    return root


def test_metadata_only_archive(tree):
    report = audit.verify(tree)
    groups = report["groups"]
    assert len(groups) == 7
    assert groups["teacher-32"]["fid"]["std"] is None
    assert groups["lambda0.01"]["fid"]["values"] == [10, 10, 10]
    assert report["paired_vs_pd"]["lambda0.01"]["fid_reduction_pct"] == 0


@pytest.mark.parametrize(
    ("file", "key", "value"),
    [
        ("seed42-lambda0.1/config.json", "init_sha256", "f" * 64),
        ("seed17-lambda0.01/log.jsonl", "pair", 0),
        ("seed17-lambda0.01/log.jsonl", "step", 2),
        ("seed73-lambda0.001/log.jsonl", "gan_norm", float("nan")),
        ("seed73-progressive/stage-8/validation.jsonl", "recall", 1.1),
        ("final/seed17-C/metrics.json", "noise_sha256", "b" * 64),
        ("final/seed73-lambda0/metrics.json", "fid_reference_count", 7),
        ("final/teacher-4/metrics.json", "timing_repeats_seconds", [0.3] * 3),
        ("final/teacher-32/metrics.json", "fid", 5.5),
    ],
)
def test_inconsistency_is_rejected(tree, file, key, value):
    path = tree / file
    obj = audit.read(path)
    target = obj[0] if isinstance(obj, list) else obj
    target[key] = value
    write(path, obj)
    with pytest.raises(ValueError):
        audit.verify(tree)


def test_paired_effect_and_thresholds_use_group_means():
    def rows(values, recall):
        return [dict(fid=fid, validation_recall=recall) for fid in values]

    data = audit.aggregate(
        {
            "lambda0": rows([10, 20, 30], 0.5),
            "lambda0.01": rows([11, 18, 28], 0.48),
            "lambda0.1": rows([7, 17, 21], 0.47),
        }
    )
    paired = data["paired_vs_pd"]
    assert paired["lambda0.01"]["fid"]["values"] == [1, -2, -2]
    assert paired["lambda0.01"]["fid"]["std"] == pytest.approx(3**0.5)
    assert paired["lambda0.01"]["fid_reduction_pct"] == pytest.approx(5)
    assert paired["lambda0.01"]["meets_numeric_thresholds"]
    assert not paired["lambda0.1"]["meets_numeric_thresholds"]
