"""Build a portable offline review of the 64 matched, published samples."""

import argparse
import base64
import io
import json
from pathlib import Path

from demo import ROOT, names, saved_images
from PIL import Image

LABELS = (
    "Учитель · 32",
    "Учитель · 4",
    "Общая точка C",
    "Без GAN",
    "GAN · 0,001",
    "GAN · 0,01",
    "GAN · 0,1",
)


def sheet(folder):
    """Pack the original pixels without resampling or interpolation."""
    canvas = Image.new("RGB", (256, 256))
    for i, image in enumerate(saved_images(folder, range(64))):
        canvas.paste(image, (32 * (i % 8), 32 * (i // 8)))
    stream = io.BytesIO()
    canvas.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def build(root, output):
    final = root / "final"
    summary = json.loads((final / "summary.json").read_text())
    rows, data = {}, {}
    for seed in (17, 42, 73):
        rows[seed] = []
        for label, (_, name) in zip(LABELS, names(seed), strict=True):
            rows[seed].append(name)
            if name in data:
                continue
            row = summary["models"][name]
            data[name] = dict(
                label=label,
                fid=row["fid"],
                recall=row["recall"],
                precision=row["precision"],
                time=row["timing_median_ms_per_image"],
                pixels=sheet(final / name),
            )
    template = Path(__file__).with_name("gallery.html").read_text()
    payload = json.dumps(dict(rows=rows, data=data), allow_nan=False)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        template.replace("__PAYLOAD__", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/demo.html")
    args = parser.parse_args()
    build(args.root, args.output)
    print(args.output)
