"""Device policy, deterministic noise and auditable metadata."""

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))


def device(name="mps"):
    """Fail clearly instead of silently changing the requested device."""
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Run on an Apple Silicon Mac.")
    return torch.device(name)


def synchronize(target):
    if target.type == "mps":
        torch.mps.synchronize()
    elif target.type == "cuda":
        torch.cuda.synchronize()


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

    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=serialize)
        + "\n"
    )


def fixed_noise(count, seed, path):
    """Generate on CPU so the saved noise is portable across devices."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(count, 3, 32, 32, generator=generator)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(noise, path)
    return noise


def environment():
    import diffusers
    import torchvision

    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        chip = "unknown"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "chip": chip,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "diffusers": diffusers.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "mps_fallback": os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "disabled"),
        "threads": torch.get_num_threads(),
    }
