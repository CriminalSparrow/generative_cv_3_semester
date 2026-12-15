"""Recreate the report exhibits from public logs and matched samples."""

import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from demo import saved_images
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/stage2"
FINAL = RUNS / "final"
DEST = RUNS / "figures"
SEEDS = (17, 42, 73)
EXAMPLES = {
    "vehicles": (8, 13, 20, 25, 28, 37, 56, 62),
    "animals": (3, 5, 14, 19, 35, 38, 49, 53),
    "changes": (1, 16, 22, 30, 36, 43, 47, 54),
}
GROUPS = ("lambda0", "lambda0.001", "lambda0.01", "lambda0.1")
LABELS = ("PD", "λ = 0,001", "λ = 0,01", "λ = 0,1")
COLORS = ("#17334C", "#00857D", "#7751B3", "#C95428")
INK = COLORS[0]
MUTED = "#51677A"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A6B8C3",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#DDE6ED",
        "legend.frameon": False,
    }
)


def read(path):
    return json.loads(path.read_text())


def records(folder, file="validation"):
    path = RUNS / folder / f"{file}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def stage(seed, steps):
    return f"seed{seed}-progressive/stage-{steps}"


def mean_curve(folders, key, file="validation"):
    logs = [records(folder, file) for folder in folders]
    steps = [row["step"] for row in logs[0]]
    if any([r["step"] for r in log] != steps for log in logs):
        raise ValueError("Inconsistent update indices")
    values = np.array([[row[key] for row in log] for log in logs])
    return np.array(steps), values.mean(axis=0)


def save(fig, name):
    fig.savefig(DEST / name, facecolor="white", dpi=220, pad_inches=0.05)
    plt.close(fig)


def progressive():
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, nfe in zip(axes, (16, 8, 4)):
        paths = [stage(seed, nfe) for seed in SEEDS]
        for folder in paths:
            rows = records(folder)
            ax.plot(
                [r["step"] for r in rows],
                [r["fid"] for r in rows],
                lw=1,
                color="#92BDBD",
                alpha=0.9,
            )
        x, y = mean_curve(paths, "fid")
        ax.plot(x, y, lw=2.5, color=COLORS[1], marker="o", markersize=5)
        unit = "шага" if nfe == 4 else "шагов"
        ax.set_title(f"{nfe * 2} → {nfe} {unit}")
        ax.set_xticks(x)
        ax.set_xlabel("Обновления")
        ax.margins(x=0.10)
        ax.set_ylim(28, 87)
        for i in (0, -1):
            ax.annotate(
                f"{y[i]:.1f}".replace(".", ","),
                (x[i], y[i]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
                color=INK,
            )
    axes[0].set_ylabel("Проверочный FID")
    fig.subplots_adjust(
        left=0.08, right=0.99, bottom=0.2, top=0.84, wspace=0.13
    )
    save(fig, "progressive.png")


def training_curves():
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    panels = [
        ("pd_loss", "Ошибка дистилляции"),
        ("d_loss", "Ошибка дискриминатора"),
        ("gan_loss", "Потеря GAN у ученика без веса λ"),
        ("gan_norm", "Норма градиента GAN с учётом λ"),
    ]
    for ax, (key, title) in zip(axes.flat, panels):
        for i, name in enumerate(GROUPS):
            if not i and key != "pd_loss":
                continue
            paths = [f"seed{s}-{name}" for s in SEEDS]
            x, y = mean_curve(paths, key, "log")
            window = 100
            y = y.reshape(-1, window).mean(1)
            if key == "gan_norm":
                ax.set_yscale("log")
            ax.plot(
                x[window - 1 :: window],
                y,
                lw=2.1,
                label=LABELS[i],
                color=COLORS[i],
                linestyle=("--" if i == 0 else "-"),
            )
        ax.set_title(title, fontsize=11)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.tick_params(labelsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Обновления ученика")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1),
    )
    fig.subplots_adjust(
        left=0.09, right=0.99, bottom=0.1, top=0.84, hspace=0.53, wspace=0.26
    )
    save(fig, "losses.png")


def deltas(stats):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, metric, title in zip(
        axes, ("fid", "recall"), ("Изменение FID", "Изменение recall")
    ):
        ax.axhline(0, lw=1, color=MUTED)
        for i, name in enumerate(GROUPS[1:], 1):
            values = stats["paired_vs_pd"][name][metric]["values"]
            ax.scatter(
                i + np.array([-0.09, 0, 0.09]),
                values,
                color=COLORS[i],
                s=38,
                zorder=3,
            )
            ax.hlines(
                fmean(values), i - 0.22, i + 0.22, color=INK, lw=2.3, zorder=4
            )
        ax.set_xlim(0.45, 3.55)
        ax.set_xticks([1, 2, 3], ["0,001", "0,01", "0,1"])
        ax.set_xlabel("Вес GAN")
        ax.set_title(title)
        ax.ticklabel_format(axis="y", style="plain")
        ax.margins(y=0.15)
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.2, top=0.84, wspace=0.32
    )
    save(fig, "paired.png")


def tradeoff(stats):
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    teacher = []
    for n in (4, 8, 16, 32):
        folder = RUNS / "controls" if n in (8, 16) else FINAL
        row = read(folder / f"teacher-{n}/metrics.json")
        teacher.append((row["timing_median_ms_per_image"], row["fid"]))
    x, y = zip(*teacher)
    ax.plot(x, y, color=INK, lw=2.2, marker="o", label="Исходный учитель")
    for n, point in zip((4, 8, 16, 32), teacher):
        ax.annotate(str(n), point, xytext=(5, 6), textcoords="offset points")
    points = []
    for n in (4, 8, 16):
        row = (
            stats["groups"]["lambda0"]
            if n == 4
            else stats["controls"][f"PD-{n}"]
        )
        if n != 4 and row["seeds"] != list(SEEDS):
            raise ValueError("Run all intermediate evaluations first")
        points.append(
            (row["timing_median_ms_per_image"]["mean"], row["fid"]["mean"])
        )
    x, y = zip(*points)
    ax.plot(
        x,
        y,
        color=COLORS[1],
        lw=2.2,
        marker="s",
        label="После дистилляции, среднее по 3 запускам",
    )
    for n, point in zip((4, 8, 16), points):
        ax.annotate(
            str(n), point, xytext=(-4, -15), textcoords="offset points"
        )
    ax.set_ylim(0, max(teacher[0][1], max(y)) * 1.14)
    ax.set_xlim(0, max(t[0] for t in teacher) * 1.13)
    ax.set_xlabel("Время на изображение в группе из 32, мс")
    ax.set_ylabel("FID на тесте")
    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.2, top=0.96)
    save(fig, "tradeoff.png")


def tiles(names, indices, target, size=120, gap=5):
    """Enlarge source pixels without interpolating new textures."""
    width = (size + gap) * len(indices) - gap
    height = (size + gap) * len(names) - gap
    canvas = Image.new("RGB", (width, height), "white")
    for row, name in enumerate(names):
        images = saved_images(FINAL / name, indices)
        for col, image in enumerate(images):
            canvas.paste(
                image.resize((size, size), Image.Resampling.NEAREST),
                (col * (size + gap), row * (size + gap)),
            )
    canvas.save(DEST / target)


def build():
    stats = read(RUNS / "statistics.json")
    DEST.mkdir(exist_ok=True)
    (DEST / "README.md").write_text(
        "# Иллюстрации\n\n"
        "Сборка из журналов и первых 64 изображений каждой модели командой "
        "`python scripts/stage2_figures.py`. Индексы начинаются с нуля.\n\n"
        "В vehicles.png, animals.png и changes.png сверху вниз показаны "
        "учитель на 32 и 4 шагах, PD без GAN и три веса GAN по возрастанию. "
        "Индексы заданы в EXAMPLES. В losses.png каждая точка описывает "
        "100 последовательных обновлений.\n\n"
        "Отдельный пример перехода получен на CPU из весов C командой "
        "`python scripts/transition.py --device cpu --output "
        "results/stage2/figures/transition.png`. Для неё нужны веса и "
        "файл тестовых шумов. Исходный вход получен на шаге t = 226 "
        "после шести вызовов восьмишагового учителя. Далее показаны "
        "его промежуточная точка, его выход и прямой выход ученика.\n"
    )
    progressive()
    training_curves()
    deltas(stats)
    tradeoff(stats)
    tiles(
        ["teacher-32", "teacher-4", "seed17-lambda0", "seed17-lambda0.01"],
        [0, 1, 8, 13, 25, 28, 34, 62],
        "matched.png",
    )
    variants = ["teacher-32", "teacher-4"]
    variants.extend(f"seed17-{group}" for group in GROUPS)
    for theme, indices in EXAMPLES.items():
        tiles(variants, indices, f"{theme}.png")
    tiles(["teacher-32", "teacher-4"], [8, 13, 25, 28, 34, 62], "short.png")


if __name__ == "__main__":
    build()
