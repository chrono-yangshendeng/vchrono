"""Original, deterministic I2V reference plates. Draw once; pass the same bytes to both engines."""

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
K = 3
random.seed(42)


def polygon(points, colour):
    brush.polygon([(round(K * x), round(K * y)) for x, y in points], colour)


def line(points, colour, width):
    brush.line([(round(K * x), round(K * y)) for x, y in points], colour, width=round(K * width))


def ellipse(x, y, w, h, colour):
    brush.ellipse(tuple(round(K * a) for a in (x - w, y - h, x + w, y + h)), colour)


def ramp(start, end, sky, earth):
    for y in range(start * K, end * K):
        t = (y - start * K) / ((end - start) * K)
        brush.line((0, y, 1280 * K, y), tuple(round(a * (1 - t) + b * t) for a, b in zip(sky, earth)))


def ridge(y, size, colour):
    pts = []
    for x in range(-40, 1340, 32):
        pts.append(
            (x, y + size * (math.sin((x + y) / 98) + math.sin(x / 250) + random.uniform(-0.38, 0.38)))
        )
    polygon(pts + [(1340, 730), (-40, 730)], colour)


def pine(x, y, h):
    for s in (0, 0.17, 0.33):
        w = (s + 0.3) * h * 0.32
        polygon([(x - w, y - h * (0.52 - s)), (x, y - h * (1 - s)), (x + w, y - h * (0.52 - s))], "#102d3c")
    line([(x, y - h * 0.7), (x, y)], "#102d3c", h * 0.055)


def balloon():
    ramp(0, 720, (106, 137, 171), (255, 196, 152))
    ellipse(955, 345, 90, 90, "#fff1c0")
    for x, y in [(155, 289), (965, 385), (1260, 160)]:
        for j in range(15):
            ellipse(
                x + random.gauss(0, 100), y + random.gauss(0, 12), random.randint(30, 140), 7, "#ffddbd"
            )
    for y, size, c in [
        (420, 46, "#ab98a4"),
        (490, 40, "#747d98"),
        (535, 55, "#4c677c"),
        (615, 53, "#29495b"),
        (690, 49, "#102d3c"),
    ]:
        ridge(y, size, c)
    for x in range(0, 1280, 21):
        h = random.randint(60, 125) + 0.26 * abs(x - 640)
        pine(x, 745, h)
    for i in [-1, 1]:
        line([(545 + i * 47, 393), (545 + i * 18, 486)], "#4c3130", 3)
        line([(545 + i * 24, 411), (545 + i * 10, 486)], "#4c3130", 2)
    colours = [
        "#932e3d",
        "#f7dcad",
        "#da493d",
        "#fff0c2",
        "#e95540",
        "#ffd7a2",
        "#c93b34",
        "#edc290",
        "#ab3239",
    ]
    edges = []
    for i in range(10):
        s = math.sin((i / 9 - 0.5) * math.pi)
        curve = []
        for j in range(121):
            a = j / 120 * math.pi
            r = 161 * math.sin(a) ** 0.79 * (1 + 0.2 * math.cos(a)) + 32 * (j / 120) ** 6
            curve.append((545 + s * r, 251 - 169 * math.cos(a)))
        edges.append(curve)
    for i, c in enumerate(colours):
        polygon(edges[i] + edges[i + 1][::-1], c)
    polygon([(508, 408), (582, 408), (574, 430), (518, 430)], "#822f30")
    polygon([(520, 480), (570, 480), (566, 509), (524, 509)], "#975731")
    for y in range(485, 508, 6):
        line([(525, y), (565, y)], "#c48651", 2)
    line([(518, 480), (572, 480)], "#633a2e", 5)


def boat():
    ramp(0, 390, (99, 182, 211), (251, 238, 202))
    for x, y in [(164, 96), (874, 182), (1098, 87)]:
        for j in range(9):
            ellipse(x + random.gauss(0, 70), y + random.gauss(0, 8), random.randint(45, 117), 16, "#fff4de")
    ridge(335, 39, "#80a6ab")
    ridge(372, 30, "#436f7a")
    polygon([(830, 397), (938, 348), (1200, 330), (1280, 315), (1280, 410)], "#234153")
    polygon([(974, 355), (990, 161), (1044, 161), (1060, 355)], "#fff0cc")
    for j in [0, 1, 2]:
        y, w = 170 + j * 67, 28 + j * 5
        polygon([(1017 - w, y), (1017 + w, y), (1020 + w, y + 32), (1014 - w, y + 32)], "#be493e")
    polygon([(992, 155), (992, 119), (1042, 119), (1042, 155)], "#ffe299")
    polygon([(979, 124), (1017, 92), (1055, 124)], "#26384b")
    for x in [992, 1017, 1042]:
        line([(x, 121), (x, 158)], "#22384c", 4)
    line([(978, 158), (1056, 158)], "#19314a", 9)
    ramp(384, 720, (26, 136, 155), (7, 52, 85))
    for i in range(410):
        x, y = random.randrange(1280), random.randrange(388, 720)
        c = random.choice(["#56b3b4", "#23899f", "#124561", "#0a556f"])
        line([(x, y), (x + random.randrange(12, 127), y + 1)], c, random.randrange(1, 5))
    ellipse(1040, 499, 27, 26, "#ffbf28")
    line([(1040, 480), (1040, 448)], "#f9c036", 6)
    ellipse(1040, 448, 7, 7, "#fff4ae")
    line([(998, 517), (1083, 517)], "#a8dfdc", 4)
    ellipse(530, 559, 250, 21, "#103c55")
    polygon([(293, 479), (538, 471), (832, 442), (758, 518), (622, 554), (330, 546)], "#be302c")
    polygon([(313, 501), (796, 469), (759, 518), (622, 554), (330, 546)], "#e94e34")
    polygon(
        [(288, 472), (463, 465), (509, 408), (586, 408), (638, 451), (837, 435), (820, 453), (296, 493)],
        "#ffefcd",
    )
    polygon([(474, 465), (513, 415), (580, 415), (620, 453)], "#143d55")
    line([(538, 411), (528, 461)], "#ffeac7", 6)
    polygon(
        [
            (306, 484),
            (277, 463),
            (235, 467),
            (231, 497),
            (254, 519),
            (255, 554),
            (284, 554),
            (288, 509),
            (317, 507),
        ],
        "#1c3043",
    )
    line([(236, 487), (279, 484)], "#efab67", 5)
    line([(304, 536), (352, 548), (628, 556), (750, 523)], "#ffe7bc", 4)


if __name__ == "__main__":
    for key, draw in (("P11", balloon), ("P12", boat)):
        canvas = Image.new("RGB", (1280 * K, 720 * K))
        brush = ImageDraw.Draw(canvas)
        draw()
        canvas.resize((1280, 720), Image.Resampling.LANCZOS).save(ROOT / f"{key}.png")
