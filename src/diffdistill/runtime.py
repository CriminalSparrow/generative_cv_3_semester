"""Device policy, deterministic noise and auditable metadata."""

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))


def device(name="auto"):
    """Select CUDA, then MPS, then CPU; honor explicit device requests."""
    if name is None or name == "auto":
        if torch.cuda.is_available():
            name = "cuda:0"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    try:
        target = torch.device(name)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"Invalid device: {name}") from error
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("The requested CUDA device is unavailable.")
        index = 0 if target.index is None else target.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable.")
        return torch.device("cuda", index)
    if target.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("The requested MPS device is unavailable.")
        if target.index not in (None, 0):
            raise ValueError("MPS only supports device index 0.")
        return torch.device("mps")
    if target.type == "cpu":
        if target.index not in (None, 0):
            raise ValueError("Use cpu without a device index.")
        return torch.device("cpu")
    raise ValueError("Supported devices: auto, cuda[:index], mps, cpu.")


def synchronize(target):
    if target.type == "mps":
        torch.mps.synchronize()
    elif target.type == "cuda":
        torch.cuda.synchronize(target)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def serialize(item):
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"Unsupported JSON metadata: {type(item).__name__}")

    content = (
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            default=serialize,
            allow_nan=False,
        )
        + "\n"
    )
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def image_manifest(folder, expected_count=None):
    """Validate RGB 32x32 samples; hash both PNG files and decoded pixels."""
    folder = Path(folder)
    paths = sorted(folder.glob("*.png"))
    if expected_count is not None:
        expected = [f"{index:05d}.png" for index in range(expected_count)]
        if [path.name for path in paths] != expected:
            raise ValueError(f"Incomplete or extra PNG samples in {folder}")
    if not paths:
        raise ValueError(f"No PNG images in {folder}")
    digest = hashlib.sha256()
    pixels = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(sha256(path)))
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (32, 32):
                raise ValueError(f"Expected RGB 32x32 image: {path}")
            pixels.update(image.tobytes())
    return {
        "images_sha256": digest.hexdigest(),
        "count": len(paths),
        "pixels_sha256": pixels.hexdigest(),
    }


def reserve_output(folder):
    """Never mix a new run with complete or interrupted previous artifacts."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(path.name != "README.md" for path in folder.iterdir()):
        raise FileExistsError(
            f"Output {folder} is not empty; use a new --output directory."
        )
    # Exclusive creation also prevents concurrent runs in the same directory.
    with (folder / "run.json").open("x", encoding="utf-8") as stream:
        json.dump({"status": "initializing"}, stream)
    if not (folder / "README.md").exists():
        (folder / "README.md").write_text(
            "# Experiment artifacts\n\n"
            "Configuration, status, metrics and samples of one run.\n",
            encoding="utf-8",
        )
    return folder


def seeded_noise(count, seed):
    """CPU noise so the same seed reproduces the same tensor on any device."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(count, 3, 32, 32, generator=generator)


def fixed_noise(count, seed, path):
    """Generate on CPU so the saved noise is portable across devices."""
    noise = seeded_noise(count, seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(noise, path)
    return noise


def environment(target=None):
    import diffusers
    import torchvision

    target = device() if target is None else torch.device(target)
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "chip": chip,
        "gpu": (
            torch.cuda.get_device_name(target)
            if target.type == "cuda"
            else None
        ),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "diffusers": diffusers.__version__,
        "device": str(target),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_fallback": os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "disabled"),
        "threads": torch.get_num_threads(),
    }
