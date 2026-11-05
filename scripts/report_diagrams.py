"""Vector architecture diagrams embedded directly into the PDF report."""

import math

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors

INK = colors.HexColor("#21415B")
TEAL = colors.HexColor("#187D88")
PALE = colors.HexColor("#EDF4F7")
GREEN = colors.HexColor("#E9F3EE")
WIDTH = 493


def label(drawing, x, y, text, size=9, bold=False, color=INK):
    drawing.add(
        String(
            x,
            y,
            text,
            fontName="Body-Bold" if bold else "Body",
            fontSize=size,
            textAnchor="middle",
            fillColor=color,
        )
    )


def box(drawing, x, y, width, height, lines, fill=PALE, size=9):
    drawing.add(
        Rect(
            x,
            y,
            width,
            height,
            rx=5,
            ry=5,
            fillColor=fill,
            strokeColor=colors.HexColor("#BCD0DC"),
            strokeWidth=0.8,
        )
    )
    top = y + height / 2 + (len(lines) - 1) * 6 - 3
    for index, text in enumerate(lines):
        label(
            drawing,
            x + width / 2,
            top - 12 * index,
            text,
            size=size,
            bold=index == 0,
        )


def arrow(drawing, points, dashed=False, color=TEAL):
    for start, end in zip(points[:-1], points[1:]):
        drawing.add(
            Line(
                *start,
                *end,
                strokeColor=color,
                strokeWidth=1.1,
                strokeDashArray=[3, 3] if dashed else None,
            )
        )
    start, end = points[-2:]
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    corners = [end[0], end[1]]
    for shift in (-0.45, 0.45):
        corners.extend(
            [
                end[0] - 6 * math.cos(angle + shift),
                end[1] - 6 * math.sin(angle + shift),
            ]
        )
    drawing.add(Polygon(corners, fillColor=color, strokeColor=color))


def unet_diagram():
    drawing = Drawing(WIDTH, 304)
    left, right, width, height = 16, 331, 146, 38
    levels = [225, 169, 113, 57]
    labels = [
        "32×32 · 128 каналов",
        "16×16 · 256 каналов",
        "8×8 · 256 каналов",
        "4×4 · 256 каналов",
    ]
    label(drawing, 89, 286, "Изображение с шумом", bold=True)
    label(drawing, 404, 286, "Предсказанный шум", bold=True)
    label(drawing, 89, 273, "RGB, 32×32", size=8.5)
    label(drawing, 404, 273, "3 канала, 32×32", size=8.5)
    arrow(drawing, [(89, 269), (89, 263)])
    arrow(drawing, [(404, 263), (404, 269)])
    for index, (y, text) in enumerate(zip(levels, labels)):
        detail = " + внимание" if index == 1 else ""
        box(
            drawing,
            left,
            y,
            width,
            height,
            [text, f"2 блока{detail}"],
            size=8.7,
        )
        box(
            drawing,
            right,
            y,
            width,
            height,
            [text, f"3 блока{detail}"],
            fill=GREEN,
            size=8.7,
        )
        arrow(drawing, [(left + width, y + 19), (right, y + 19)], dashed=True)
        if index < 3:
            arrow(drawing, [(89, y), (89, levels[index + 1] + height)])
            arrow(drawing, [(404, levels[index + 1] + height), (404, y)])
    label(drawing, WIDTH / 2, 254, "передача деталей", size=8)
    box(
        drawing,
        177,
        2,
        139,
        37,
        ["Центральный блок", "4×4 · 256 · внимание"],
        size=8.5,
    )
    arrow(drawing, [(89, 57), (89, 20), (177, 20)])
    arrow(drawing, [(316, 20), (404, 20), (404, 57)])
    return drawing


def distillation_diagram():
    drawing = Drawing(WIDTH, 143)
    box(
        drawing,
        5,
        53,
        98,
        46,
        ["Один и тот же вход", "изображение + шум"],
        size=8,
    )
    box(drawing, 136, 88, 96, 44, ["Учитель", "первый шаг"])
    box(drawing, 267, 88, 96, 44, ["Учитель", "второй шаг"])
    box(drawing, 393, 88, 95, 44, ["Результат", "учителя"])
    box(drawing, 201, 9, 113, 44, ["Ученик", "один шаг"], fill=GREEN)
    box(drawing, 393, 9, 95, 44, ["Результат", "ученика"], fill=GREEN)
    arrow(drawing, [(103, 88), (117, 88), (117, 110), (136, 110)])
    arrow(drawing, [(232, 110), (267, 110)])
    arrow(drawing, [(363, 110), (393, 110)])
    arrow(drawing, [(103, 64), (117, 64), (117, 31), (201, 31)])
    arrow(drawing, [(314, 31), (393, 31)])
    arrow(drawing, [(440, 88), (440, 53)], dashed=True)
    label(drawing, 359, 68, "должны совпасть", size=8)
    return drawing


def discriminator_diagram():
    drawing = Drawing(WIDTH, 75)
    nodes = [
        ["Изображение", "32×32×3"],
        ["Свёртка 1", "16×16×64"],
        ["Свёртка 2", "8×8×128"],
        ["Свёртка 3", "4×4×256"],
        ["Оценка D", "одно число"],
    ]
    for index, lines in enumerate(nodes):
        x = index * 101.5
        box(drawing, x, 12, 87, 49, lines, size=8.5)
        if index < 4:
            arrow(drawing, [(x + 87, 36), (x + 101.5, 36)])
    return drawing
