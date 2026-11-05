"""Build the six-page Russian stage-1 report from measured JSON artifacts."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
BLUE = colors.HexColor("#183E60")
TEAL = colors.HexColor("#087E8B")


def read(name):
    return json.loads((ROOT / name).read_text())


def fonts():
    candidates = [
        (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ),
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
    ]
    for regular, bold in candidates:
        if Path(regular).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont("Body", regular))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            pdfmetrics.registerFontFamily(
                "Body",
                normal="Body",
                bold="Body-Bold",
                italic="Body",
                boldItalic="Body-Bold",
            )
            return
    raise RuntimeError("Install Arial or DejaVu Sans for Cyrillic PDF.")


def build(results="results/baseline", output="reports/stage1_report.pdf"):
    results = ROOT / results
    metrics = read(results / "metrics.json")
    if metrics["status"] != "complete":
        raise RuntimeError("Measured baseline and FID must be complete.")
    env = read(results / "environment.json")
    arch = read(results / "architecture.json")
    config = read(results / "config.json")
    baseline_date = datetime.fromisoformat(metrics["started_at_utc"])
    baseline_date = baseline_date.astimezone(ZoneInfo("Europe/Moscow"))
    fonts()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "BodyRu",
            fontName="Body",
            fontSize=10.2,
            leading=14.4,
            spaceAfter=8,
            textColor=colors.HexColor("#253342"),
        )
    )
    styles.add(
        ParagraphStyle(
            "TitleRu",
            parent=styles["BodyRu"],
            fontName="Body-Bold",
            fontSize=23,
            leading=28,
            spaceAfter=15,
            textColor=BLUE,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionRu",
            parent=styles["BodyRu"],
            fontName="Body-Bold",
            fontSize=14,
            leading=19,
            spaceBefore=6,
            spaceAfter=10,
            textColor=BLUE,
        )
    )
    styles.add(
        ParagraphStyle(
            "SmallRu",
            parent=styles["BodyRu"],
            fontSize=8.4,
            leading=11.5,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "CaptionRu",
            parent=styles["SmallRu"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#576574"),
        )
    )
    story = []

    def p(text, style="BodyRu"):
        story.append(Paragraph(text, styles[style]))

    def title(number, name):
        p(f"ЭТАП 1 / {number:02d}", "SmallRu")
        p(name, "TitleRu")

    def table(rows, widths):
        data = [
            [Paragraph(str(cell), styles["SmallRu"]) for cell in row]
            for row in rows
        ]
        result = Table(
            data,
            colWidths=[width * mm for width in widths],
            hAlign="LEFT",
            repeatRows=1,
        )
        result.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#E7F0F5"),
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.6, TEAL),
                    (
                        "LINEBELOW",
                        (0, 1),
                        (-1, -1),
                        0.3,
                        colors.HexColor("#DCE4EA"),
                    ),
                ]
            )
        )
        story.extend([result, Spacer(1, 9)])

    title(1, "Дистилляция<br/>диффузионных моделей")
    p("Промежуточный отчёт • Progressive Distillation • CIFAR-10 32×32")
    p("Постановка задачи", "SectionRu")
    p(
        "Цель проекта - ускорить безусловную генерацию, заменив 32 шага "
        "DDIM замороженного DDPM-учителя на 4 шага ученика. На этапе 2 "
        "сравниваются обычная дистилляция и продолжение с GAN-loss при "
        "одинаковых числе шагов и начальном чекпоинте. Этот отчёт фиксирует "
        "теорию, подготовленные данные, реально выполненный baseline и план."
    )
    p("Ограничения и реализованный объём", "SectionRu")
    p(
        f"Ресурсы: один локальный {env['chip']}, MPS, FP32. Учитель "
        "полностью заморожен. На этапе 1 обучение не требуется и не "
        "проводилось; подготовлены совместимый ученик, математическая "
        "цель PD и небольшой CNN-дискриминатор. Полный тренировочный цикл "
        "и сравнение обученных учеников запланированы на этап 2."
    )
    table(
        [
            ["Компонент", "Выбор и происхождение"],
            [
                "Датасет",
                "CIFAR-10: 60 000 RGB 32×32; train 50 000 / test "
                "10 000. Источник - Toronto [1], зеркало uoft-cs/cifar10.",
            ],
            [
                "Разбиение",
                "45 000 train / 5 000 validation, по 500 val на "
                "класс, seed 17. Test - отдельный FID-референс. Учитель ранее "
                "видел весь официальный train.",
            ],
            [
                "Предобученные веса",
                "google/ddpm-cifar10-32 [2], Apache-2.0; "
                "совместимая epsilon U-Net, локальный safetensors.",
            ],
            [
                "Лицензия данных",
                "В карточке зеркала unknown; на исходной "
                "странице явная лицензия не указана. Использование учебное, "
                "изображения и веса не включаются в Git.",
            ],
        ],
        [37, 137],
    )
    p(
        "Ревизии данных и модели закреплены. SHA-256 Parquet проверены; "
        "manifests, хеши пикселей и весов сохранены в results/. Начальный "
        "шум генерируется на CPU и сохраняется для сопоставимых прогонов."
    )
    p(
        "Код сдаётся как локальный Git-репозиторий по запросу автора; "
        "публичная ссылка GitHub будет добавлена после переноса.",
        "SmallRu",
    )

    story.append(PageBreak())
    title(2, "Метод и архитектуры")
    p("Два перехода учителя - один переход ученика", "SectionRu")
    p(
        "В Progressive Distillation [3] каждый этап вдвое сокращает число "
        "детерминированных переходов: 32 → 16 → 8 → 4. Для x_t = "
        "alpha_t x_0 + sigma_t epsilon используются alpha_t² = abar_t, "
        "sigma_t² = 1 - abar_t и epsilon-параметризация исходного DDPM."
    )
    p(
        "<b>x0_hat = (x_t - sigma_t epsilon_theta(x_t,t)) / alpha_t</b><br/>"
        "<b>DDIM(t → s) = alpha_s x0_hat + sigma_s epsilon_theta(x_t,t)</b>"
    )
    p(
        "Замороженный учитель вычисляет t → u → s и получает x_s^T. "
        "Одношаговая цель получается решением линейного DDIM-равенства:"
    )
    p(
        "<b>r = sigma_s / sigma_t</b><br/>"
        "<b>x0_target = (x_s^T - r x_t) / (alpha_s - r alpha_t)</b><br/>"
        "<b>L_PD = max(SNR(t), 1) · mean[(x0_student - x0_target)²]</b>"
    )
    p(
        "Градиент через цель остановлен. На clean endpoint s=-1 имеем "
        "alpha=1, sigma=0. Сетка исходного учителя - 32 округлённых узла "
        "linspace(999,0,32) плюс -1; ученик берёт каждый второй узел. "
        "Внутренний x0 не клиппируется, иначе эта формула цели неверна. "
        "Для PNG/FID конечный выход клиппируется и округляется в uint8. "
        "Перед GAN-дискриминатором применяется конечный clamp [-1,1] "
        "без uint8; внутренние переходы остаются без клиппинга."
    )
    p("Инициализация и заморозка", "SectionRu")
    p(
        f"Реально загруженный U-Net: {arch['parameter_count']:,} параметров; "
        "RGB-вход/выход, каналы [128,256,256,256]; ResNet-блоков: "
        "по 2 на down-уровень, по 3 на up-уровень, 2 в middle. "
        "GroupNorm, time embedding и attention на 16×16 и в middle block. "
        "Ученик - независимый deepcopy учителя; значения и формы "
        "state_dict совпадают. Все параметры ученика обучаемы, все "
        "параметры учителя frozen, режим eval; цели под no_grad. Проверены "
        "независимые хранилища параметров. Сокращается NFE, размер U-Net "
        "сохраняется. На следующих уровнях учитель - frozen EMA предыдущего "
        "ученика. Обучающие x_t получаются из train-изображений и шума."
    )
    p("Сравнение с Consistency Distillation", "SectionRu")
    p(
        "CD [4] учит одинаковому чистому предсказанию в разных точках одной "
        "probability-flow ODE-траектории, с boundary condition и EMA-target. "
        "PD последовательно заменяет пары переходов одним. Это разные "
        "цели и организация обучения; в проекте реализованы компоненты "
        "PD, а CD рассматривается теоретически."
    )
    p(
        "Численные тесты проверяют совпадение DDIM с Diffusers при eta=0 "
        "и clip=False, равенство одного шага по цели двум учительским, "
        "NFE, градиенты и независимость моделей.",
        "SmallRu",
    )

    story.append(PageBreak())
    title(3, "Воспроизведённый baseline")
    p(
        "Замороженные веса DDPM [2], детерминированный DDIM eta=0, FP32; "
        f"seed={metrics['seed']}, фиксированные CPU-шумы. Учитель выполнен "
        "на MPS без автоматического CPU fallback."
    )
    table(
        [
            ["Измерение", "Фактический результат"],
            [
                "FID ↓",
                f"{metrics['fid']:.3f}; {metrics['fid_generated_count']} "
                f"generated / {metrics['fid_reference_count']} CIFAR-test; "
                "Inception 2048-D, torch-fidelity 0.3.0",
            ],
            [
                "NFE",
                f"{metrics['nfe_per_image']} на изображение; "
                f"{metrics['forward_calls_generation']} batched forward "
                "для всей выборки (без warmup/тайминга)",
            ],
            [
                "Время генерации",
                f"{metrics['sampling_seconds']:.2f} с на "
                f"{metrics['num_samples']} изображений; "
                f"{metrics['sampling_ms_per_image']:.2f} мс/изображение",
            ],
            [
                "Повторный тайминг",
                f"Median "
                f"{metrics['timing_median_ms_per_image']:.2f} мс/изображение, "
                f"batch={metrics['timing_batch_size']}, 3 повтора; "
                f"{metrics['timing_images_per_second']:.2f} изображений/с",
            ],
        ],
        [40, 134],
    )
    story.append(
        Image(
            str(results / "samples.png"),
            width=89 * mm,
            height=89 * mm,
        )
    )
    p(
        "Первые 64 результата в порядке fixed-noise, без отбора удачных "
        "примеров. Увеличение nearest-neighbor.",
        "CaptionRu",
    )
    p(
        "Визуальная проверка: встречаются узнаваемые транспорт, животные "
        "и природные фоны; видны размытые детали и неоднозначные силуэты. "
        "Это ожидаемые ограничения CIFAR 32×32 и сокращённого DDIM. "
        "Сетка разнообразна визуально, но сама по себе не доказывает "
        "покрытие всех мод. Сопоставлены примеры из карточки учителя [2]."
    )
    p(
        "Интерпретация: опубликованный FID 3.17 относится к другому "
        "DDPM-протоколу, не к нашей сетке и выборке. FID-2048 смещён "
        "относительно FID-50k. Полученное значение служит локальной "
        "точкой отсчёта; улучшение ученика пока не заявляется.",
        "SmallRu",
    )

    story.append(PageBreak())
    title(4, "GAN-продолжение и гипотезы")
    p("ADD как ориентир", "SectionRu")
    p(
        "Adversarial Diffusion Distillation [5] объединяет диффузионного "
        "учителя и состязательный сигнал. Оригинальная схема использует "
        "собственную distillation loss и предобученные признаки "
        "дискриминатора. Выход ученика зашумляется для построения цели "
        "замороженным учителем; stop-gradient на этой цели сохраняет "
        "учительский сигнал, GAN отвечает за реалистичность. Вес потерь "
        "балансирует эти сигналы. Здесь заимствуется идея сочетания; схема "
        "PD + небольшой CNN не объявляется воспроизведением ADD."
    )
    p(
        f"Подготовлен D: {arch['discriminator_parameters']:,} параметров, "
        "Conv 4×4 stride 2, каналы 64/128/256, LeakyReLU, spectral norm, "
        "linear logit; без BatchNorm. Реальные и fake в [-1,1]."
    )
    p(
        "<b>L_D = E relu(1-D(real)) + E relu(1+D(fake.detach()))</b><br/>"
        "<b>L_GAN = -E D(fake)</b><br/>"
        "<b>L_student = L_PD + lambda · L_GAN</b>"
    )
    p(
        "Fake - конечный выход полного 4-шагового ученика из N(0,I). "
        "На D-update fake отсоединяется, D в train; на student-update "
        "D в eval с frozen-параметрами и spectral-norm buffers. Градиент "
        "идёт через D и 4 шага к ученику. Конечный clamp может обнулять "
        "градиент насыщенных пикселей: нормы PD и GAN проверяются "
        "раздельно. Учитель всегда "
        "без градиента. У lambda=0 не выполняются лишние D-updates."
    )
    table(
        [
            ["Конфигурация", "NFE", "Бюджет / назначение"],
            ["Teacher DDIM", "32", "Выполненный baseline этапа 1"],
            [
                "Teacher, сокращённая сетка",
                "4",
                "Без дистилляции; контроль пользы обучения на этапе 2",
            ],
            [
                "PD 32→16→8→4",
                "16/8/4",
                "10 000 updates на уровень, получение общего C",
            ],
            ["C + PD", "4", "lambda=0, ещё 5 000 G-updates"],
            [
                "C + PD + GAN",
                "4",
                "lambda=.001/.01/.1, по 5 000 G-updates; D:G=1:1",
            ],
        ],
        [67, 18, 89],
    )
    p(
        "H1: 4-шаговый PD даст минимум 4× ускорение относительно 32 шагов "
        "при одинаковых условиях. H2: умеренный GAN-вес снизит средний "
        "FID минимум на 5% к lambda=0 без падения recall более 0.02. "
        "H3: большой вес повышает риск потери мод и нестабильности. "
        "Отрицательный результат допустим."
    )
    p(
        "Сетка lambda логарифмическая; абсолютный эффект зависит от "
        "нормировки PD/GAN. Перед серией 100 train/validation pilot-updates "
        "проверят отношение норм градиентов. Любое изменение сетки "
        "фиксируется до основной серии без просмотра test.",
        "SmallRu",
    )

    story.append(PageBreak())
    title(5, "Сопоставимость и оценка")
    p("Продолжения из одной точки", "SectionRu")
    p(
        "Для каждого seed 17/42/73 сохраняется общий 4-шаговый checkpoint C: "
        "student, EMA, optimizer, scheduler, step, RNG и sampler данных. "
        "Все ветви восстанавливают одинаковое состояние C и получают "
        "5 000 student-updates. PD-учитель - один frozen 8-шаговый EMA "
        "предыдущего уровня. Во всех GAN-ветвях данного seed одинаковая "
        "инициализация D. PD-пары, GAN-шум и D используют отдельные "
        "RNG-потоки. Индекс пары переходов выбирается равномерно один "
        "раз на G-update и совпадает во всех microbatch и ветвях."
    )
    p(
        "План optimizer: AdamW; LR ученика 1e-5, D 1e-4; effective batch=64. "
        "Во всех ветвях microbatch=4, accumulation=16; общий режим "
        "проверяется пилотом до основной серии. Он фиксирует число "
        "обновлений spectral-norm buffers в GAN-ветвях. "
        "Сравниваются EMA (decay .999), raw weights сохраняются. Число "
        "updates одинаковое; GPU-время GAN будет больше и учитывается."
    )
    table(
        [
            ["Ось", "Протокол"],
            [
                "Качество",
                "Этап 1: один FID-2048 против test-10000. Этап 2: "
                "финальные 10 000 generated / 10 000 test для всех моделей, "
                "включая новый teacher run; mean/std по 3 training seeds.",
            ],
            [
                "Выбор конфигураций",
                "Каждые 500 updates: FID на 2048 fake "
                "и 5000 validation real. Основная конечная точка update=5000. "
                "Test не используется для выбора lambda/checkpoint.",
            ],
            [
                "Разнообразие",
                "Фиксированные grids; improved precision/recall (k=3). "
                "Validation: 2048 fake / 5000 real, евклидовы шары "
                "до 3-го соседа, без self. Детали в docs/experiments.md. "
                "Дополнительно близкие дубликаты.",
            ],
            [
                "Устойчивость",
                "L_PD, lambda·L_GAN, L_D, real/fake logits, "
                "нормы градиентов, NaN/Inf, память и время. Failed runs "
                "публикуются как failures, не скрываются.",
            ],
            [
                "Скорость",
                "Одна машина, FP32, batch=32, один полный warmup, "
                "3 повтора; sync MPS до/после, median. Исключены загрузка, "
                "noise/transfer, PNG и FID. Для всех учеников NFE=4.",
            ],
        ],
        [37, 137],
    )
    p(
        "FID использует Inception-v3-compat 2048 из torch-fidelity, "
        "вход RGB uint8, штатный resize 299×299. Ковариации и Frechet "
        "вычисляются в float64 на CPU; признаки могут извлекаться на MPS. "
        "Версия и SHA весов метрики записаны. Все модели получают один "
        "набор z в рамках сравнения."
    )
    p(
        "Три повтора времени одного batch не являются тремя FID-прогонами. "
        "При n=3 обучения статистика описательная; выводы должны учитывать "
        "разброс и попарные разности, а не только лучший seed.",
        "SmallRu",
    )

    story.append(PageBreak())
    title(6, "Этап 2, риски и источники")
    p("Следующие шаги", "SectionRu")
    p(
        "1. Измерить 100 PD/GAN training-updates на MPS, проверить память "
        "и градиенты. Реализовать полный training loop, EMA и resume.<br/>"
        "2. Выполнить уровни 32→16→8→4, получить общий C на каждом seed.<br/>"
        "3. Дообучить все lambda-ветви ровно по 5000 student-updates.<br/>"
        "4. Провести единый final FID-10k, тайминг и анализ diversity; "
        "сравнить с teacher-32 и teacher-4 без дистилляции.<br/>"
        "5. Объяснить компромисс FID / резкость / recall / стоимость и "
        "зафиксировать, какие гипотезы подтверждаются."
    )
    p("Бюджет и риски", "SectionRu")
    p(
        "Плановый лимит - 24 GPU-часа на seed, 72 часа на серию. Это "
        "не измеренное время. Пилот определит, помещается ли план; при "
        "необходимости updates сокращаются до основной серии одинаково "
        "для всех ветвей. Граф 4 шагов может потребовать microbatch и "
        "gradient checkpointing. Большой GAN-вес способен вызвать коллапс, "
        "малый - не дать эффекта. NaN означает failure. Сетки t, stopgrad "
        "и одинаковый optimizer-state критичны для корректности. Thermal "
        "throttling влияет на тайминг; FID учебной выборки смещён."
    )
    p("Воспроизводимость", "SectionRu")
    p(
        f"Окружение baseline: Python {env['python']}, PyTorch "
        f"{env['torch']}, torchvision {env['torchvision']}, Diffusers "
        f"{env['diffusers']}. Ревизия учителя: "
        f"{config['revision'][:12]}; данных: "
        f"{config['dataset_revision'][:12]}. Полные ID, SHA-256, сетка t, "
        "конфигурация и сырые времена лежат в JSON. Код оформлен Python-"
        "пакетом; Ruff и pytest проверяют формулы и контракты. PDF "
        "собирается из завершённых метрик; личные материалы исключены "
        "через .gitignore."
    )
    p("Источники", "SectionRu")
    references = [
        (
            "1",
            "Krizhevsky et al. CIFAR-10: данные и описание.",
            "https://www.cs.toronto.edu/~kriz/cifar.html",
        ),
        (
            "2",
            "Ho et al. DDPM (2020); карточка выбранных весов.",
            "https://huggingface.co/google/ddpm-cifar10-32",
        ),
        (
            "3",
            "Salimans, Ho. Progressive Distillation (2022).",
            "https://arxiv.org/abs/2202.00512",
        ),
        (
            "4",
            "Song et al. Consistency Models (2023).",
            "https://arxiv.org/abs/2303.01469",
        ),
        (
            "5",
            "Sauer et al. Adversarial Diffusion Distillation (2023).",
            "https://arxiv.org/abs/2311.17042",
        ),
        (
            "6",
            "Heusel et al. FID / TTUR (2017).",
            "https://arxiv.org/abs/1706.08500",
        ),
    ]
    for number, label, url in references:
        p(
            f'[{number}] {label} <link href="{url}" color="#087E8B">'
            f"{url}</link>",
            "SmallRu",
        )

    def footer(canvas, document):
        canvas.setStrokeColor(colors.HexColor("#DCE4EA"))
        canvas.line(18 * mm, 17 * mm, 192 * mm, 17 * mm)
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.HexColor("#576574"))
        canvas.drawString(
            18 * mm,
            12 * mm,
            f"Generative CV · Этап 1 · Baseline {baseline_date:%d.%m.%Y}",
        )
        canvas.drawRightString(192 * mm, 12 * mm, f"{document.page} / 6")

    output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output),
        pagesize=(210 * mm, 297 * mm),
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=23 * mm,
        title="Дистилляция диффузионных моделей: этап 1",
        author="Generative CV project",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/baseline")
    parser.add_argument("--output", default="reports/stage1_report.pdf")
    args = parser.parse_args()
    build(args.results, args.output)
