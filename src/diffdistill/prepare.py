"""Prepare pinned teacher and CIFAR-10 mirror with integrity checks."""

import hashlib
import io

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

from diffdistill.runtime import ROOT, save_json, sha256

DATASET_HASHES = {
    "train": (
        "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883"
    ),
    "test": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
}


def prepare(config):
    snapshot_download(
        repo_id=config["model_id"],
        revision=config["revision"],
        local_dir=ROOT / "models" / "teacher",
        allow_patterns=[
            "config.json",
            "diffusion_pytorch_model.safetensors",
            "scheduler_config.json",
            "README.md",
            "model_index.json",
        ],
    )
    snapshot_download(
        repo_id="uoft-cs/cifar10",
        repo_type="dataset",
        revision=config["dataset_revision"],
        local_dir=ROOT / "data" / "mirror",
        allow_patterns=["plain_text/*.parquet", "README.md"],
    )
    for split, count in (("train", 50000), ("test", 10000)):
        path = ROOT / "data" / "mirror" / "plain_text"
        path = path / f"{split}-00000-of-00001.parquet"
        actual_hash = sha256(path)
        if actual_hash != DATASET_HASHES[split]:
            raise ValueError(f"Checksum mismatch for {split}")
        table = pq.read_table(path)
        rows = table["img"].to_pylist()
        labels = np.array(table["label"].to_pylist(), dtype=np.int64)
        images = np.stack(
            [
                np.array(Image.open(io.BytesIO(row["bytes"])).convert("RGB"))
                for row in rows
            ]
        )
        assert images.shape == (count, 32, 32, 3)
        np.savez(
            ROOT / "data" / f"cifar10-{split}.npz",
            images=images,
            labels=labels,
        )
        manifest = {
            "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
            "mirror": "https://huggingface.co/datasets/uoft-cs/cifar10",
            "revision": config["dataset_revision"],
            "parquet_sha256": actual_hash,
            "pixels_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
            "count": count,
            "split": split,
            "license": "unknown in mirror card; no explicit original license",
        }
        save_json(ROOT / "results" / f"data-{split}.json", manifest)
        if split == "test":
            selected = np.arange(count)
            folder = ROOT / "data" / "cifar10-test"
        else:
            generator = np.random.default_rng(17)
            selected = np.concatenate(
                [
                    generator.permutation(np.flatnonzero(labels == cls))[:500]
                    for cls in range(10)
                ]
            )
            train_ids = np.setdiff1d(np.arange(count), selected)
            np.savez(
                ROOT / "data" / "split-indices.npz",
                train=train_ids,
                validation=selected,
            )
            save_json(
                ROOT / "results" / "split.json",
                {
                    "seed": 17,
                    "train": len(train_ids),
                    "validation": len(selected),
                    "per_class_validation": 500,
                    "validation_indices": selected.tolist(),
                    "note": (
                        "Teacher pretrained on all 50000 training images"
                    ),
                },
            )
            folder = ROOT / "data" / "cifar10-val"
        folder.mkdir(exist_ok=True)
        for index in selected:
            Image.fromarray(images[index]).save(folder / f"{index:05d}.png")
        print(f"Prepared {split}: {count} images", flush=True)
    files = {}
    for path in (ROOT / "models" / "teacher").rglob("*"):
        if path.is_file() and ".cache" not in path.parts:
            files[str(path.relative_to(ROOT))] = sha256(path)
    save_json(
        ROOT / "results" / "assets.json",
        {
            "model_id": config["model_id"],
            "revision": config["revision"],
            "checksums": files,
        },
    )
