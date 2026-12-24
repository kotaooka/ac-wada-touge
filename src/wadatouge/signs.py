import numpy as np
from PIL import Image, ImageDraw

from .grid import ORIGIN
from .landmarks import box, disc, quad, stand
from .lettering import (
    fitted,
    lines,
    load,
    painted,
    smooth,
    upright,
    weathered,
    write,
)
from .mesh import to_track
from .scenery import cylinder, join, spar, tube
from .street import GAP, line, pipe
from .walls import grain, picture

UP = np.array([0.0, 1.0, 0.0])
WHITE, INK, RED, BLUE = (214, 214, 204), (34, 34, 36), (186, 40, 36), (36, 78, 148)
AMBER, YELLOW = (218, 144, 42), (222, 190, 50)
NUMBERS = tuple(str(n) for n in range(22, 57))


PLAIN_PLATE = {"rust": 0.04, "fade": 0.06, "edge": 0.3, "specks": 0.1}
PLATES = {
    "24": {"w": {"edge": 0.95, "specks": 0.3, "stain": 0.1}, "b": {"tint": ((70, 92, 110), 0.5), "edge": 0.95, "specks": 0.5, "stain": 0.35, "fade": 0.2}},
    "25": {"w": {"tint": ((214, 196, 150), 0.6), "stain": 0.15, "specks": 0.0}, "b": {"tint": ((176, 148, 104), 0.45), "stain": 0.9, "fade": 0.25, "edge": 0.1}},
    "32": {"soft": 0.3, "w": {"tint": ((196, 204, 92), 0.8), "stain": 0.1, "specks": 0.15}},
    "40": {"w": {"tint": ((214, 188, 130), 0.5), "stain": 0.9, "rust": 0.6, "specks": 0.4}},
    "41": {"w": {"tint": ((206, 212, 96), 0.75), "edge": 0.1, "specks": 0.0}},
    "42": {"w": {"edge": 0.8, "specks": 0.9, "stain": 0.3, "rust": 0.2}, "b": {"edge": 0.6, "specks": 0.7, "fade": 0.25}},
    "43": {"w": {"edge": 0.12, "specks": 0.0}, "b": {"edge": 0.12, "specks": 0.15}},
    "51": {"w": {"edge": 0.25, "specks": 0.05}},
    "54": {"b": {"tint": ((150, 226, 250), 0.6), "specks": 0.2}},
}


def worn(image, seed, rust=0.3, fade=0.12, **dirt):
    return weathered(image, seed, rust, fade, **dirt)


def diamond(paint, seed, colour=AMBER, rust=0.25, fade=0.1):
    image = Image.new("RGB", (724, 724), colour)
    draw = ImageDraw.Draw(image)
    draw.polygon([(362, 30), (694, 362), (362, 694), (30, 362)], outline=INK, width=11)
    paint(draw)
    return worn(image.rotate(-45, fillcolor=colour).crop((106, 106, 618, 618)), seed, rust * 0.5, fade, edge=0.3 + rust * 0.4, specks=0.1 + rust * 0.4, stain=rust * 0.4)


def falling(cliff):
    def paint(draw):
        def at(x, y):
            return (362 + x * cliff, y)

        draw.polygon([at(40, 210), at(130, 470), at(-30, 470)], fill=INK)
        draw.line([at(-190, 474), at(130, 474)], fill=INK, width=14)
        for x, y, r in ((0, 250, 13), (-22, 300, 12), (-52, 368, 17), (-96, 440, 19)):
            cx, cy = at(x, y)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=INK)
    return paint


def winding(draw):
    y = np.linspace(560, 250, 60)
    x = 362 + 44 * np.sin((y - 250) / 310 * 2 * np.pi * 1.05)
    draw.line(list(zip(x, y)), fill=INK, width=48, joint="curve")
    draw.polygon([(366, 150), (430, 262), (300, 262)], fill=INK)


def slippery(draw):
    a = np.radians(-9)

    def at(points):
        x, y = (np.array(points, float) - (362, 310)).T
        return list(zip(362 + x * np.cos(a) - y * np.sin(a), 296 + x * np.sin(a) + y * np.cos(a)))

    draw.polygon(at([(306, 240), (418, 240), (440, 312), (440, 372), (284, 372), (284, 312)]), fill=INK)
    draw.polygon(at([(318, 254), (406, 254), (420, 302), (304, 302)]), fill=AMBER)
    for x in (290, 400):
        draw.polygon(at([(x, 368), (x + 34, 368), (x + 34, 398), (x, 398)]), fill=INK)
    t = np.linspace(0, 1, 40)
    for x, reach in ((312, 62), (414, 62)):
        draw.line(list(zip(x - 14 + reach * np.sin(t * 2 * np.pi) * (0.6 + 0.5 * t), 402 + 140 * t)), fill=INK, width=15, joint="curve")


def corrugated(seed=520, size=(2048, 256)):
    wide, high = size
    base = grain(seed, (high, wide), (108, 100, 86), (30, 4), 0.1) * (1 + 0.16 * np.sin(np.arange(wide) / 6.4 * 2 * np.pi))[None, :, None]
    moss = np.clip((np.arange(high) / high - 0.72) / 0.28, 0, 1)[:, None, None] * 0.6
    base = base * (1 - moss) + np.array([58, 68, 38]) * moss
    marks = Image.new("L", (wide, high), 0)
    draw = ImageDraw.Draw(marks)
    rng = np.random.default_rng(seed)
    x = 120
    while x < wide - 160:
        if rng.random() < 0.62:
            for _ in range(int(rng.integers(2, 5))):
                w, h = rng.uniform(46, 90), rng.uniform(110, 190)
                t = np.linspace(0, 2 * np.pi, 50)
                turn = rng.uniform(0, 6)
                r = 1 + 0.12 * np.sin(3 * t + turn)
                cx, cy = x + w / 2, high * 0.56
                draw.line(list(zip(cx + w / 2 * r * np.cos(t), cy + h / 2 * r * np.sin(t))), fill=220, width=7, joint="curve")
                draw.ellipse((cx - w * 0.16, cy - h * 0.1, cx + w * 0.16, cy + h * 0.22), outline=200, width=6)
                x += w * 0.8
        else:
            n = 14
            draw.line(list(zip(x + np.linspace(0, 110, n), high * rng.uniform(0.4, 0.6) + rng.uniform(-34, 34, n))), fill=180, width=5, joint="curve")
            x += 110
        x += rng.uniform(30, 190)
    k = np.asarray(marks).astype(float)[..., None] / 255 * 0.4
    return picture(base * (1 - k) + np.array([168, 190, 200]) * k)


def zigzag(draw):
    draw.line([(452, 520), (452, 372), (292, 340), (292, 262)], fill=INK, width=44, joint="curve")
    draw.polygon([(292, 160), (352, 272), (232, 272)], fill=INK)


def crank(draw):
    draw.line([(452, 540), (452, 420), (280, 372), (280, 262)], fill=INK, width=50, joint="curve")
    draw.polygon([(280, 150), (346, 268), (214, 268)], fill=INK)


def crank_right(draw):
    draw.line([(272, 540), (272, 420), (444, 372), (444, 262)], fill=INK, width=50, joint="curve")
    draw.polygon([(444, 150), (378, 268), (510, 268)], fill=INK)


def jog_right(draw):
    draw.line([(262, 520), (262, 372), (462, 372), (462, 290)], fill=INK, width=44)
    for x, y in ((262, 372), (462, 372)):
        draw.rectangle((x - 22, y - 22, x + 21, y + 21), fill=INK)
    draw.polygon([(462, 196), (406, 296), (518, 296)], fill=INK)


def turn_right(draw):
    draw.line([(286, 560), (286, 296), (436, 296)], fill=INK, width=52, joint="curve")
    draw.polygon([(552, 296), (430, 228), (430, 364)], fill=INK)


def digits(image, font, text, centre, high, ink, gap, pen="maru_b"):
    big = load(str(font), pen, 400)
    shapes = []
    for letter in text:
        mask = Image.new("L", (700, 700), 0)
        ImageDraw.Draw(mask).text((350, 350), letter, font=big, fill=255, anchor="mm")
        mask = mask.crop(mask.getbbox())
        shapes.append(mask.resize((max(round(mask.width * high / mask.height), 1), int(high)), Image.Resampling.LANCZOS))
    x = centre[0] - (sum(m.width for m in shapes) + gap * (len(shapes) - 1)) / 2
    for mask in shapes:
        image.paste(ink, (int(x), int(centre[1] - high / 2)), mask)
        x += mask.width + gap


def pictures(font):
    def blank(dims, back):
        image = Image.new("RGB", dims, back)
        return image, ImageDraw.Draw(image)

    def across(draw, text, at, high, ink, wide=None, pen="road"):
        write(draw, font, text, at, high, ink, pen, "mm", wide)

    def down(draw, text, x, top, bottom, high, ink, pen="road"):
        for i, letter in enumerate(text):
            upright(draw, font, letter, (x, top + (bottom - top) * (i + 0.5) / len(text)), high, ink, pen)

    def small(draw, left, right, rows, ink, text, high=7):
        lines(draw, font, left, right, rows, ink, text, high)

    made = {
        "diamond_rock_r": diamond(falling(1), 500),
        "diamond_rock_l": diamond(falling(-1), 503),
        "diamond_rock_rust": diamond(falling(1), 506, (150, 88, 34), 0.95, 0.3),
        "diamond_winding": diamond(winding, 509, (206, 128, 28), 0.3),
        "diamond_slip": diamond(slippery, 512),
        "diamond_zigzag": diamond(zigzag, 514, (214, 142, 30), 0.3),
        "diamond_crank": diamond(crank, 515, (212, 138, 30), 0.3),
        "diamond_crank_r": diamond(crank_right, 533, (214, 140, 28), 0.25),
        "diamond_jog_r": diamond(jog_right, 541, (232, 136, 26), 0.05, 0.05),
        "diamond_turn_r": diamond(turn_right, 534, (210, 146, 34), 0.3),
        "signback": picture(grain(516, (256, 256), (112, 118, 104), (40, 4), 0.12)),
        "tagwall": corrugated(),
    }

    def closed(draw, k):
        draw.rectangle((0, 0, 1024 * k, 1024 * k), fill=(214, 48, 44))
        draw.ellipse((132 * k, 132 * k, 892 * k, 892 * k), fill=(206, 206, 196))
        draw.line((230 * k, 230 * k, 794 * k, 794 * k), fill=(214, 48, 44), width=78 * k)

    made["round_nopark"] = worn(smooth((1024, 1024), closed, 2), 515, 0.03, 0.04, edge=0.1, specks=0.05, stain=0.12)

    image, draw = blank((512, 512), (208, 206, 194))
    grey = (58, 60, 60)
    write(draw, font, "公園、林業関係車両", (256, 62), 54, grey, "maru_b", "mm", 452)
    write(draw, font, "を除く", (256, 136), 54, grey, "maru_b", "mm", None, 0.1)
    write(draw, font, "4月～11月", (256, 246), 88, grey, "maru_b", "mm", 440, 0.04)
    write(draw, font, "日曜・休日の", (256, 362), 70, grey, "maru_b", "mm", 440)
    write(draw, font, "9－11", (256, 450), 80, grey, "maru_b", "mm", None, 0.2)
    for y in (186, 306):
        draw.line((26, y, 486, y), fill=grey, width=5)
    made["plate_nopark"] = worn(image, 518, 0.12, 0.05, edge=0.45, specks=0.12)

    image, draw = blank((256, 512), (172, 130, 56))
    draw.polygon([(120, 22), (176, 88), (100, 88)], fill=(42, 34, 52))
    draw.line((58, 92, 180, 92), fill=(42, 34, 52), width=5)
    for x, y in ((98, 36), (90, 56), (76, 76)):
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(42, 34, 52))
    painted(image, font, "落石注意", (40, 100, 216, 474), (96, 38, 52), "goth_h", 521, True, 0.03, 0.98, 0.25)
    across(draw, "東京都南多摩西部建設事務所", (128, 492), 15, (70, 54, 50), 216, "maru_b")
    made["rockfall"] = worn(image, 521, 0.3, 0.2, edge=0.5, specks=0.5, stain=0.25)

    image, draw = blank((256, 1024), (206, 204, 192))
    painted(image, font, "落石注意", (24, 40, 232, 990), (178, 46, 44), "maru_b", 524, True, 0.07, 1.04, 0.45, 0.86)
    made["rockfall_white"] = worn(image, 524, 0.12, 0.05, edge=0.5, specks=0.15)

    image, draw = blank((512, 256), (212, 212, 200))
    write(draw, font, "落石注意", (256, 124), 100, (50, 52, 52), "maru_m", "mm", 452, 0.1)
    made["plate_rocks"] = worn(image, 527, 0.06, 0.05, edge=0.5, specks=0.12)

    for name, text, ink in (("mirror_caution", "注意", (34, 34, 52)), ("mirror_curve", "カーブ注意", (34, 62, 140)), ("mirror_check", "左右確認", (34, 62, 140))):
        image, draw = blank((128, 512), (212, 212, 202))
        if name == "mirror_caution":
            draw.polygon([(64, 36), (100, 96), (28, 96)], fill=RED)
            draw.rectangle((54, 94, 74, 140), fill=RED)
            down(draw, text, 64, 180, 484, 112, ink, "goth_h")
        else:
            down(draw, text, 64, 16, 496, 96, ink, "goth_b")
        made[name] = worn(image, 530 + len(text), 0.05, 0.05, edge=0.3)

    for number in NUMBERS:
        dirt = PLATES.get(number, {})
        for tag, back, ink in (("w", (208, 206, 194), (62, 66, 62)), ("b", (74, 132, 196), (212, 208, 186))):
            image, draw = blank((256, 192), back)
            soft = dirt.get("soft", 0.0)
            digits(image, font, number, (128, 98), 96, tuple(int(a * (1 - soft) + b * soft) for a, b in zip(ink, back)), 16)
            for x in (20, 236):
                draw.rounded_rectangle((x - 8, 14, x + 8, 19), 2, fill=(20, 24, 30))
                draw.rounded_rectangle((x - 3, 164, x + 3, 181), 2, fill=(20, 24, 30))
            look = {**PLAIN_PLATE, **dirt.get(tag, {})}
            made[f"plate_{number}{tag}"] = worn(image, 540 + int(number) * 12, **look).resize((256, 256), Image.Resampling.LANCZOS)

    image, draw = blank((256, 512), (204, 212, 44))
    draw.rectangle((176, 20, 240, 440), fill=(206, 46, 60))
    down(draw, "不法投棄監視中", 208, 24, 436, 56, (226, 224, 70), "heavy")
    draw.rounded_rectangle((66, 60, 146, 260), 26, fill=(92, 96, 52))
    draw.ellipse((76, 110, 136, 170), outline=(150, 156, 60), width=8)
    draw.rectangle((100, 260, 114, 440), fill=(92, 96, 52))
    down(draw, "八王子市", 26, 280, 480, 32, (70, 76, 40))
    made["watched"] = worn(image, 560, 0.05)
    image, draw = blank((256, 512), (232, 232, 226))
    draw.rectangle((4, 4, 251, 507), outline=(196, 40, 44), width=10)
    across(draw, "不法投棄", (128, 62), 44, (30, 30, 34), 190)
    down(draw, "監視カメラ作動中", 128, 100, 420, 60, (200, 36, 44), "heavy")
    draw.rectangle((50, 436, 206, 474), outline=(60, 60, 64), width=2)
    for y in (448, 461):
        draw.line((62, y, 194, y), fill=(120, 120, 122), width=3)
    made["camera"] = worn(image, 561, 0.08)
    image, draw = blank((256, 512), (232, 190, 44))
    across(draw, "不法投棄禁止", (128, 60), 34, (196, 40, 40), 220)
    draw.rectangle((40, 104, 216, 204), outline=(196, 40, 40), width=8)
    across(draw, "警告", (128, 154), 64, (196, 40, 40), 150)
    small(draw, 30, 226, (250, 280, 310, 340, 370), (40, 36, 30), ("廃棄物の投棄は法律で", "禁止されています。", "違反すると罰せられる", "ことがあります。", ""), 11)
    across(draw, "八王子市", (128, 450), 22, (40, 36, 30), 120)
    made["warn_yellow"] = worn(image, 562, 0.1)
    image, draw = blank((256, 128), (226, 224, 214))
    across(draw, "陣馬山新ハイキングコース", (128, 32), 17, (40, 40, 44), 236)
    across(draw, "入 口", (128, 86), 50, (40, 40, 44), 150)
    made["trail_entry"] = worn(image, 563, 0.05)

    image, draw = blank((1024, 1024), WHITE)
    draw.rectangle((0, 0, 1024, 1024), outline=BLUE, width=34)
    draw.rectangle((34, 50, 990, 180), fill=BLUE)
    across(draw, "林 道 南 郷 線", (512, 115), 104, WHITE, pen="print")
    across(draw, "通行者の皆様へ", (512, 232), 60, RED, pen="heavy")
    draw.line((290, 270, 734, 270), fill=RED, width=5)
    write(draw, font, "ここは林道です。", (90, 304), 38, INK, "print", "la")
    write(draw, font, "林業関係者以外の通行は原則として禁止です。", (90, 366), 40, RED, "print", "la")
    write(draw, font, "設備等が十分ではないため、通行には次のことに注意して下さい。", (90, 444), 40, INK, "print", "lm", 850)
    for i, text in enumerate(("車のスピードは、時速20km以下としてください。", "ガードレール等の防護柵が設置されていない箇所があります。", "カーブミラーが少なく、見通しも悪いです。", "照明設備はありません。", "急勾配の箇所があり、スリップの危険があります。", "道幅が狭く、すれ違いが困難です。", "通常時でも、落石の危険があります。")):
        write(draw, font, f"{i + 1}．{text}", (120, 504 + 44 * i), 32, (RED if i == 3 else (92, 84, 84)), "print", "lm", 840)
    draw.rectangle((150, 820, 990, 985), fill=(222, 166, 40))
    write(draw, font, "管理者  東京都森林事務所", (200, 846), 56, INK, "print", "la")
    made["nango"] = worn(image, 563, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((512, 256), (196, 112, 70))
    across(draw, "東京都森林事務所", (256, 150), 58, (62, 40, 34), 490, pen="heavy")
    made["office"] = worn(image, 566, 0.1)

    brown, pale = (70, 42, 32), (216, 208, 190)
    bus, top = ("陣馬高原下バス停", "Jinbakogen-shita Bus stop"), ("和田峠・陣場山", "Wada Pass      Mt. Jinba")
    ways = {
        "way_bus_a": (*bus, ((256, "1.9km"),)), "way_pass_a": (*top, ((160, "1.7km"), (360, "2.4km"))),
        "way_bus_b": (*bus, ((256, "3.0km"),)), "way_pass_b": (*top, ((160, "0.6km"), (360, "1.3km"))),
        "way_bus_c": (*bus, ((256, "3.7km"),)), "way_pass_c": ("生藤山・醍醐丸", "Mt.Syoto      Daigomaru", ((160, "5.0km"), (360, "1.6km"))),
        "way_bus_d": (*bus, ((256, "3.7km"),)), "way_pass_d": ("和田バス停", "Wada Bus stop", ()),
        "way_peak": ("陣場山・明王峠", "Mt.Jinba      Myoo Pass", ((160, "0.7km"), (360, "2.6km"))),
    }
    for name, (title, latin, at) in ways.items():
        image, draw = blank((512, 128), brown)
        across(draw, title, (256, 48), 44, pale, 440, "goth_b")
        write(draw, font, latin, (256, 84), 17, pale, "goth_r", "mm")
        for x, text in at:
            across(draw, text, (x, 108), 22, pale, None, "goth_b")
        made[name] = worn(image, 569, 0.1)
    for name, text in (("way_tokyo", "東京都"), ("way_wada", "和田峠")):
        image, draw = blank((128, 512), brown)
        down(draw, text, 64, 40, 472, 96, pale, "goth_b")
        made[name] = worn(image, 572, 0.1)
    grainy = grain(573, (512, 256), (172, 122, 76), (4, 60), 0.09)
    made["way_wood"] = picture(grainy)

    image, draw = blank((256, 512), (224, 184, 42))
    draw.rectangle((0, 0, 255, 511), outline=(206, 206, 196), width=9)
    draw.rectangle((18, 24, 238, 226), fill=(214, 148, 50))
    red = (206, 74, 46)
    fitted(image, font, "不法投棄", (26, 40, 230, 122), red)
    fitted(image, font, "禁", (28, 138, 100, 216), red)
    fitted(image, font, "止", (158, 140, 230, 216), red)
    fitted(image, font, "ごみを投棄すると、", (22, 240, 244, 304), red)
    fitted(image, font, "処罰されます。", (46, 318, 232, 378), red)
    across(draw, "八 王 子 市", (128, 408), 26, INK)
    across(draw, "高尾警察署", (128, 446), 28, INK)
    made["dumping_old"] = worn(image, 590, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((256, 256), (222, 168, 66))
    draw.rectangle((0, 0, 255, 255), outline=(226, 214, 170), width=8)
    fitted(image, font, "ゴミ捨て禁止", (26, 20, 230, 62), RED)
    draw.rounded_rectangle((50, 72, 206, 126), 8, outline=RED, width=6)
    across(draw, "警  告", (128, 99), 42, RED, pen="heavy")
    [write(draw, font, t, (24, 148 + 21 * i), 17, INK, "print", "lm", 212) for i, t in enumerate(("違反者は、廃棄物の処理", "及び清掃に関する法律に", "より、処罰されます。"))]
    across(draw, "八王子市・高尾警察署", (128, 226), 18, INK)
    made["nolitter"] = worn(image, 593, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((512, 512), (204, 206, 204))
    draw.ellipse((70, 70, 442, 442), outline=(96, 100, 110), width=3)
    draw.ellipse((126, 136, 386, 396), fill=(98, 124, 52))
    draw.polygon([(236, 190), (330, 226), (322, 330), (214, 360), (200, 250)], fill=(52, 60, 50))
    draw.ellipse((206, 140, 300, 220), fill=(206, 206, 200), outline=(60, 66, 60), width=4)
    draw.polygon([(212, 190), (160, 214), (216, 214)], fill=(190, 120, 70))
    draw.line((160, 350, 190, 270, 178, 300, 206, 330), fill=(40, 60, 34), width=7)

    def ring(text, start, stop, radius, high, outward=True):
        for i, letter in enumerate(text):
            angle = np.radians(start + (stop - start) * i / (len(text) - 1))
            stamp = Image.new("L", (64, 64), 0)
            ImageDraw.Draw(stamp).text((32, 32), letter, font=load(str(font), "print", high), fill=255, anchor="mm")
            turn = 90 - np.degrees(angle) if outward else 270 - np.degrees(angle)
            stamp = stamp.rotate(-turn, resample=Image.Resampling.BICUBIC)
            image.paste((52, 54, 60), (int(256 + radius * np.cos(angle)) - 32, int(256 - radius * np.sin(angle)) - 32), stamp)

    ring("燃やすまいみんながくる山　歩く山", 172, 18, 158, 34)
    ring("八王子消防署・八王子山火事防止協議会", 196, 352, 158, 24, False)
    made["burning"] = worn(image, 596, 0.12, 0.05, edge=0.3)

    image, draw = blank((1024, 512), (176, 186, 180))
    painted(image, font, "山火事防止", (90, 26, 934, 166), (140, 62, 48), "maru_m", 599, False, 0.05, 0.84, 0.55)
    painted(image, font, "たばこ・たき火に注意", (112, 180, 912, 268), (118, 130, 130), "maru_r", 600, False, 0.03, 0.9, 0.6)
    draw.line([(70, 296), (250, 322), (330, 280), (470, 316), (600, 300), (640, 330), (820, 288), (960, 318)], fill=(116, 62, 46), width=12)
    across(draw, "陣馬山頂", (280, 378), 54, (74, 80, 84))
    across(draw, "八王子消防署・消防団・八王子山火事防止協議会", (512, 462), 40, (64, 68, 70), 900)
    made["wildfire_wide"] = worn(image, 599, 0.75)

    image, draw = blank((256, 1024), (206, 208, 202))
    down(draw, "路肩崩壊のため", 176, 70, 650, 54, (196, 58, 52), "maru_m")
    down(draw, "通行注意", 100, 150, 560, 54, (196, 58, 52), "maru_m")
    down(draw, "東京都南多摩西部建設事務所", 46, 400, 780, 24, (70, 96, 150), "maru_r")
    made["shoulder"] = worn(image, 602, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((256, 512), (190, 146, 44))
    draw.polygon([(116, 24), (162, 96), (78, 96)], fill=(34, 32, 44))
    draw.line((78, 98, 216, 98), fill=(34, 32, 44), width=4)
    down(draw, "落石注意", 124, 108, 474, 88, (118, 50, 58), "goth_h")
    across(draw, "東京都南多摩西部建設事務所", (128, 494), 15, (60, 48, 40), 216, "maru_b")
    flaked = np.asarray(image).astype(float)
    chips = grain(605, (512, 256), (1, 1, 1), (9, 9), 0.5)[..., 0] > 1.28
    chips &= (np.arange(512)[:, None] > 104) & (np.arange(512)[:, None] < 474)
    flaked[chips] = (186, 144, 46)
    made["rockfall_torn"] = worn(Image.fromarray(flaked.astype(np.uint8)), 608, 0.3, 0.1, edge=0.4, specks=0.5)

    image, draw = blank((256, 1024), (206, 206, 194))
    draw.ellipse((62, 60, 194, 192), fill=(112, 128, 168), outline=(186, 112, 100), width=24)
    draw.line((88, 86, 168, 166), fill=(186, 112, 100), width=16)
    down(draw, "駐車禁止", 128, 250, 820, 104, (140, 148, 172), "maru_m")
    down(draw, "高尾警察署", 80, 850, 990, 22, (176, 178, 178))
    made["nopark_faded"] = worn(image, 609, 0.03, 0.1, edge=0.35, specks=0.1)

    image, draw = blank((256, 512), (206, 162, 40))
    down(draw, "大型車通行禁止", 146, 14, 490, 72, (206, 52, 38), "goth_h")
    for x, y in ((214, 40), (58, 300)):
        draw.pieslice((x - 18, y - 18, x + 18, y + 18), 180, 360, fill=(38, 150, 110))
        down(draw, "東京都", x, y + 16, y + 130, 26, INK, "goth_m")
    draw.rectangle((0, 0, 255, 511), outline=(44, 104, 168), width=7)
    made["large"] = worn(image, 611, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((512, 512), (204, 202, 190))
    across(draw, "徐     行", (256, 62), 74, (190, 52, 48), pen="maru_b")
    for i, text in enumerate(("車両通行者へお願い", "この道路は", "ハイカーの利用が", "多いので走行には", "充分注意して下さい")):
        write(draw, font, text, (26, 114 + 68 * i), 50, (74, 78, 78), "maru_r", "la", 466)
    across(draw, "東京都南多摩西部建設事務所", (270, 478), 31, (84, 84, 78), None, "maru_m")
    made["slow"] = worn(image, 614, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((1024, 512), (30, 84, 190))
    draw.rounded_rectangle((10, 12, 1013, 499), 24, outline=WHITE, width=7)
    for text, y, wide in (("和田峠～陣馬高原下の間は", 92, 940), ("連続雨量150mmをこえると", 208, 960), ("通行止になります。", 324, 900)):
        write(draw, font, text, (42, y), 88, WHITE, "maru_m", "lm", wide)
    across(draw, "東京都南多摩西部建設事務所", (620, 438), 48, WHITE, 640, "maru_m")
    made["rain"] = worn(image, 617, 0.04, 0.04, edge=0.2, specks=0.06)

    image, draw = blank((512, 256), (116, 92, 66))
    across(draw, "草木を大切に", (256, 62), 62, (204, 200, 186), 400)
    across(draw, "緑の八王子", (256, 134), 62, (204, 200, 186), 360)
    across(draw, "山の草花や木の芽を採らないでください", (256, 196), 20, (176, 166, 144), 420, "maru_b")
    across(draw, "八王子市", (256, 228), 20, (176, 166, 144), None, "maru_b")
    made["buds"] = worn(image, 620, 0.5)

    for name, patch in (("drum_a", (196, 196, 190)), ("drum_b", None), ("drum_c", (206, 190, 146))):
        image, draw = blank((1024, 512), (24, 25, 28))
        for y in (30, 170, 330, 480):
            draw.line((0, y, 1024, y), fill=(44, 46, 50), width=7)
        if patch:
            draw.rectangle((190, 60, 834, 296), fill=patch)
            painted(image, font, "消火用水", (206, 66, 818, 290), (186, 50, 52), "goth_h", 623, False, 0.03, 0.96, 0.3)
            rng = np.random.default_rng(623)
            for _ in range(20 if name == "drum_a" else 5):
                x, y, r = rng.uniform(200, 824), rng.choice((60, 296)) + rng.uniform(-6, 6), rng.uniform(6, 16)
                draw.ellipse((x - r * 1.5, y - r, x + r * 1.5, y + r), fill=(24, 25, 28))
        else:
            painted(image, font, "消火用水", (190, 60, 834, 296), (186, 188, 190), "goth_h", 624, False, 0.04, 0.96, 0.5)
        for i, text in enumerate(("八王子市消防団", "八王子消防署", "八王子山火事防止協議会")):
            write(draw, font, text, (370, 330 + 46 * i), 30, (150, 152, 152), "print", "la")
        made[name] = worn(image, 626, 0.1)

    image, draw = blank((512, 512), (196, 204, 208))
    across(draw, "保 安 林", (330, 46), 58, INK, pen="print")
    write(draw, font, "水源かん養", (150, 50), 26, INK, "maru_b", "mm", 150)
    small(draw, 110, 430, (92,), (80, 84, 90), ("この森林は、水源を守る保安林です。",), 12)
    draw.line([(200, 130), (240, 108), (300, 118), (350, 150), (390, 140), (388, 176), (330, 190), (270, 178), (228, 200), (196, 190), (200, 130)], fill=(70, 110, 112), width=5, joint="curve")
    draw.line([(228, 200), (206, 280), (222, 340), (262, 290), (300, 196)], fill=(70, 110, 112), width=5, joint="curve")
    draw.line([(330, 200), (300, 260), (262, 360), (300, 366), (330, 290), (388, 214)], fill=(70, 110, 112), width=5, joint="curve")
    small(draw, 50, 462, (392, 416, 440), (96, 100, 106), ("木を伐るとき、土地の形を変えるときは、", "知事の許可が必要です。", "たばこ・たき火の後始末にご協力ください。"), 13)
    across(draw, "東京都", (390, 476), 30, INK)
    made["forest"] = worn(image, 575, 0.2)

    image, draw = blank((512, 512), (126, 56, 34))
    across(draw, "山火事に注意", (262, 110), 84, (220, 204, 176), 470)
    across(draw, "たばこの投げ捨て禁止", (262, 208), 36, (62, 34, 28), 420)
    across(draw, "たき火は完全に消そう", (262, 260), 36, (62, 34, 28), 420)
    across(draw, "燃やすまい みんなの山", (262, 344), 50, (48, 30, 28), 450)
    across(draw, "八王子消防署・八王子市", (262, 424), 30, (48, 30, 28), 360)
    made["wildfire"] = worn(image, 578, 0.8)
    image, draw = blank((512, 256), (196, 206, 214))
    across(draw, "火災に注意", (256, 62), 84, (176, 60, 60))
    for y, text in ((136, "たばこの吸いがらは必ず消しましょう"), (176, "たき火をしたら完全に消しましょう"), (218, "八王子消防署・八王子山火事防止協議会")):
        across(draw, text, (256, y), 24, (112, 136, 170), 420, "maru_b")
    made["wildfire_low"] = worn(image, 581, 0.15)

    image, draw = blank((512, 512), (210, 208, 190))
    draw.rectangle((0, 0, 511, 511), outline=(222, 160, 40), width=14)
    draw.rectangle((14, 14, 498, 240), fill=YELLOW)
    draw.rectangle((34, 30, 478, 122), fill=(232, 130, 60))
    fitted(image, font, "不法投棄禁止！", (46, 38, 466, 114), (214, 52, 38))
    rng = np.random.default_rng(584)
    hues = ((92, 120, 112), (176, 92, 70), (66, 72, 84), (190, 152, 60), (70, 110, 160), (150, 60, 70), (206, 200, 180), (90, 66, 50))
    for x, w, h in ((60, 62, 96), (128, 60, 80), (276, 74, 110), (356, 70, 74)):
        draw.rectangle((x, 250 - h, x + w, 262), fill=hues[int(rng.integers(8))], outline=(60, 56, 50), width=3)
    for _ in range(120):
        x, y, r = rng.uniform(50, 460), rng.uniform(220, 336), rng.uniform(7, 20)
        draw.ellipse((x - r * 1.4, y - r * 0.7, x + r * 1.4, y + r * 0.7), fill=hues[int(rng.integers(8))], outline=(58, 54, 48), width=2)
    draw.rectangle((176, 150, 280, 206), fill=(236, 226, 160), outline=(80, 70, 50), width=3)
    across(draw, "まちを", (228, 166), 25, INK)
    across(draw, "きれいに", (228, 191), 25, INK)
    across(draw, "ここは、不法投棄防止のため、", (256, 368), 36, INK, 450)
    across(draw, "パトロール重点区域です。", (256, 404), 36, INK, 450)
    across(draw, "八王子市資源循環部", (290, 444), 28, INK)
    across(draw, "八王子・高尾警察署", (290, 476), 28, INK)
    made["dumping"] = worn(image, 587, 0.12)
    return made


def sheet(a, b, low, high, look, slant=0.0):
    way = (b - a) / np.linalg.norm(b - a)
    corners = [a + UP * low + way * max(slant, 0), b + UP * low - way * max(-slant, 0), b + UP * high, a + UP * high]
    front = quad(corners, double=False)
    if front[2][0] @ look < 0:
        front = quad([corners[k] for k in (1, 0, 3, 2)], double=False)
    return front


def facing_way(road, s, side, gap, face, origin):
    foot, facing, i = stand(road, s, side, gap, origin)
    way = to_track(np.r_[road.centre[i - 2], 0.0][None], origin)[0] - to_track(np.r_[road.centre[i + 2], 0.0][None], origin)[0]
    way = way * [1, 0, 1] / np.linalg.norm(way[[0, 2]])
    look = facing if face == "road" else (way if face == "down" else -way) + facing * 0.25
    look = look / np.linalg.norm(look)
    return foot, look, np.cross(UP, look)


def hidden(road, rows, spots, ahead=7.0, aside=0.75):
    out = np.zeros(len(spots), bool)
    for row in rows:
        style, _, choice = row["style"].partition("/")
        if not (row["kind"] == "board" or row["kind"] == "trailside" and style in ("panel", "warned", "bent", "waypost", "drums")):
            continue
        faces = [k for k in ("down", "up") if k in choice.split("/")]
        size = [float(k) for k in row["size"].split(";") if k]
        gap = size[3] if len(size) > 3 else size[0] if style in ("warned", "waypost", "drums") and size else 0.8
        foot, look, _ = facing_way(road, row["start"], row["side"], gap, faces[0] if faces else "road", (0.0, 0.0))
        away = np.c_[spots[:, 0], -spots[:, 1]] - foot[[0, 2]]
        along, across = away @ look[[0, 2]], away @ np.array([look[2], -look[0]])
        out |= (along > -0.5) & (along < ahead) & (abs(across) < aside)
    return out


def turned(parts, foot, axis, degrees):
    a = np.radians(degrees)

    def spin(v):
        return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + np.outer(v @ axis, axis) * (1 - np.cos(a))
    return {k: (spin(p - foot) + foot, uv, spin(n), t) for k, (p, uv, n, t) in parts.items()}


def panel(road, s, side, choice, wide=0.6, high=0.6, low=1.0, gap=0.7, lean=0.0, origin=ORIGIN):
    name, face, legs = choice.split("/")
    foot, look, right = facing_way(road, s, side, gap, face, origin)
    a, b = foot - right * wide / 2 + look * 0.05, foot + right * wide / 2 + look * 0.05
    made = {name: sheet(a, b, low, low + high, look)}
    if legs == "none":
        return turned({**made, "steel": box(foot + UP * low + look * 0.02, right, (wide, high, 0.02))}, foot + UP * (low + high / 2), look, lean)
    if legs == "frame":
        posts = [box(foot + right * x * (wide / 2 + 0.035) - UP * 0.5, right, (0.07, low + high + 0.57, 0.07)) for x in (-1, 1)]
        bars = [box(foot + UP * y, right, (wide + 0.14, 0.07, 0.06)) for y in (low - 0.07, low + high)]
        return turned({**made, "wood": join([*posts, *bars, box(foot + UP * low + look * 0.025, right, (wide, high, 0.03))])}, foot, look, lean)
    thick = 0.09 if legs == "wood" else 0.05
    posts = [box(foot + right * x - UP * 0.5 - look * thick / 2, right, (thick, low + high + 0.5, thick)) for x in ((-wide / 2 + 0.06, wide / 2 - 0.06) if wide > 0.55 else (0.0,))]
    back = box(foot + UP * low + look * 0.025, right, (wide, high, 0.03))
    return turned({**made, legs: join([*posts, back])}, foot, look, lean)


def bent(road, s, side, choice, wide=0.45, high=1.4, low=0.2, gap=0.7, slip=0.16, lean=-5.0, origin=ORIGIN):
    name, face = choice.split("/")
    foot, look, right = facing_way(road, s, side, gap, face, origin)
    levels, drift, parts = (low, low + high * 0.36, low + high), (slip, 0.0, 0.0), []
    for k in (0, 1):
        p = np.array([foot + look * 0.05 + right * (x * wide / 2 + drift[k + j]) + UP * levels[k + j] for x, j in ((-1, 0), (1, 0), (1, 1), (-1, 1))])
        v = [1 - (levels[k + j] - low) / high for j in (0, 0, 1, 1)]
        for sign in (1, -1):
            normal = np.tile(look * sign, (4, 1))
            parts.append((p + look * 0.004 * sign, np.c_[[0, 1, 1, 0], v], normal, np.array([[0, 1, 2], [0, 2, 3]])[:, ::sign]))
    posts = [box(foot + right * x * (wide / 2 - 0.04) - UP * 0.4, right, (0.035, high + low + 0.3, 0.035)) for x in (-1, 1)]
    return turned({name: join(parts), "steel": join(posts)}, foot, look, lean)


def drums(road, s, side, choice="", gap=1.4, size=0.44, high=0.88, apart=1.02, origin=ORIGIN):
    foot, look, right = facing_way(road, s, side, gap, "road", origin)
    labels = choice.split("/")
    made = {}
    for i, label in enumerate(labels):
        centre = foot + right * apart * (i - (len(labels) - 1) / 2) - look * 0.12 * (i % 2)
        made.setdefault(f"drum_{label}", []).append(cylinder(centre, size, high, look))
    return {k: join(v) for k, v in made.items()}


def overhead(road, s, side, choice="rain", gap=1.1, wide=3.0, high=0.8, low=4.7, origin=ORIGIN):
    foot, look, right = facing_way(road, s, side, gap, "down", origin)
    _, facing, _ = stand(road, s, side, gap, origin)
    look = look - facing * (look @ facing)
    look = look / np.linalg.norm(look)
    right = np.cross(UP, look)
    inward = right * np.sign(right @ facing)
    centre = foot + inward * (0.9 + wide / 2) + look * 0.14
    a, b = centre - right * wide / 2, centre + right * wide / 2
    mast = tube([foot - UP * 0.6, foot + UP * (low + high + 0.1)], [0.13, 0.11], 14)
    arm = tube([foot + UP * (low + high / 2), centre - look * 0.14 + inward * wide / 2 + UP * (low + high / 2)], [0.055, 0.05], 10)
    back = box(centre + UP * low - look * 0.03, right, (wide, high, 0.04))
    ribs = [box(centre + right * wide * x + UP * low - look * 0.07, right, (0.05, high, 0.05)) for x in (-0.4, -0.13, 0.13, 0.4)]
    return {choice: sheet(a, b, low, low + high, look), "steel": join([mast, arm, back, *ribs])}


def numbered(road, s, side, choice, gap=0.35, high=1.3, lean=7.0, tilt=0.0, origin=ORIGIN):
    foot, _, _ = stand(road, s, side, gap, origin)
    foot, look, right = facing_way(road, s, side, gap, "road", origin)
    number, single = choice.rstrip("wb"), choice[-1] in "wb"
    a, b = foot - right * 0.15, foot + right * 0.15
    made = {f"plate_{number}{choice[-1] if single else 'w'}": sheet(a, b, high, high + 0.22, look)}
    if not single:
        made[f"plate_{number}b"] = sheet(a, b, high - 0.23, high - 0.01, look)
    low = high if single else high - 0.23
    made["steel"] = box(foot + UP * low - look * 0.006, right, (0.3, high + 0.22 - low, 0.008))
    return turned(turned(made, foot + UP * high, look, np.clip(lean, -3.0, 3.0)), foot + UP * high, right, -tilt)


def arrowhead(base, way, front, high, long, thick):
    low, top, tip = base, base + UP * high, base + UP * high / 2 + way * long
    half = front * thick / 2
    sides = [quad([low + half * m, top + half * m, tip + half * m, tip + half * m], double=True) for m in (1, -1)]
    edges = [quad([a - half, a + half, tip + half, tip - half], double=True) for a in (low, top)]
    return join([*sides, *edges])


def waypost(road, s, side, choice="a", gap=1.2, origin=ORIGIN):
    foot, look, right = facing_way(road, s, side, gap, "road", origin)
    i = int(np.argmin(abs(road.s - s)))
    ahead = to_track(np.r_[road.centre[i + 2], 0.0][None], origin)[0] - to_track(np.r_[road.centre[i - 2], 0.0][None], origin)[0]
    downhill = right * np.sign(right @ ahead)
    made, wood = {}, [tube([foot + UP * 0.2, foot + UP * 2.0, foot + UP * 2.06], [0.1, 0.1, 0.07], 14)]
    arms = [(f"way_bus_{choice}", downhill, look, 1.58), (f"way_pass_{choice}", -downhill, look, 1.58)]
    if choice == "c":
        slant = (look - right) / np.sqrt(2)
        arms.append(("way_peak", slant, np.cross(slant, UP), 1.2))
    for name, way, front, low in arms:
        for face, sign in (((name, 1), (name, -1)) if choice == "c" and name == "way_peak" else ((name, 1),)):
            n = front * sign
            made.setdefault(face, []).append(sheet(foot + way * 0.13 + n * 0.03, foot + way * 0.8 + n * 0.03, low + 0.02, low + 0.26, n))
        wood.append(box(foot + way * 0.43 + UP * low, way, (0.78, 0.28, 0.045)))
        wood.append(arrowhead(foot + way * 0.82 + UP * low, way, front, 0.28, 0.13, 0.045))
    made = {k: join(v) for k, v in made.items()}
    made["way_wada" if choice == "c" else "way_tokyo"] = sheet(foot - right * 0.055 + look * 0.105, foot + right * 0.055 + look * 0.105, 0.5, 0.92, look)
    return {**made, "way_wood": join(wood), "concrete": tube([foot - UP * 0.5, foot + UP * 0.22], [0.102, 0.102], 14)}


def barricade(road, s, side, choice="", gap=1.5, wide=1.9, mouth=5.0, turn=0.0, origin=ORIGIN):
    foot, look, right = facing_way(road, s, side, gap, choice or "road", origin)
    bars = []
    top = [foot + right * x * wide / 2 + UP * 1.0 for x in (-1, 1)]
    for x, t in zip((-1, 1), top):
        for z in (-0.28, 0.28):
            bars.append(pipe(np.array([t, foot + right * x * wide / 2 * 1.04 + look * z - UP * 0.06]), 0.022))
        bars.append(pipe(np.array([foot + right * x * wide / 2 * 1.02 + look * z + UP * 0.42 for z in (-0.16, 0.16)]), 0.014))
    bars.append(pipe(np.array(top), 0.022))
    bars += [pipe(np.array([foot + right * x * wide / 2 * 1.03 + look * z + UP * 0.14 for x in (-1, 1)]), 0.016) for z in (-0.25, 0.25)]
    cloth = [sheet(foot - right * 0.62 + d, foot + right * 0.62 + d, 0.52, 1.0, n) for d, n in ((look * 0.05, look), (look * 0.035, -look))]
    posts = [foot + right * x * mouth / 2 + look * 0.45 for x in (-1, 1)]
    bars += [tube([p - UP * 0.5, p + UP * 0.7, p + UP * 0.74], [0.075, 0.075, 0.03], 12) for p in posts]
    f = np.linspace(0, 1, 15)[:, None]
    chain = posts[0] * (1 - f) + posts[1] * f + UP * (0.62 - 0.55 * f * (1 - f))
    made = {"orange": join(bars), "office": join(cloth), "steel": pipe(chain, 0.012)}
    return turned(made, foot, UP, turn) if turn else made


def tagged_wall(road, side, start, end, high=2.0, low=0.42, origin=ORIGIN):
    path, facing, s = line(road, side, start, end, GAP + 0.1, origin)
    u = (s - s[0]) / (s[-1] - s[0])
    path = np.c_[path[:, 0], path[0, 1] + (path[-1, 1] - path[0, 1]) * u + np.max(path[:, 1] - path[0, 1] - (path[-1, 1] - path[0, 1]) * u), path[:, 2]]
    n = len(path)
    k = np.arange(n - 1)
    t = np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]])
    faces = []
    rng = np.random.default_rng(int(start))
    reach = s - s[0]
    knots = np.arange(0, reach[-1] + 3.0, 3.0)
    rise = np.interp(reach, knots, rng.uniform(-0.28, 0.12, len(knots)))
    lean = np.interp(reach, knots, rng.uniform(-0.3, 0.22, len(knots)))
    dent = reach[-1] * 0.58
    rise -= 0.75 * np.clip(1 - np.abs(reach - dent) / 2.2, 0, 1)
    lean += 0.45 * np.clip(1 - np.abs(reach - dent) / 2.2, 0, 1)
    top = UP * (low + high + rise)[:, None] + facing * lean[:, None]
    for sign in (1, -1):
        base = path + facing * 0.03 * sign
        p = np.concatenate([base + UP * (low - 0.9), base + top])
        along = u if (np.cross(UP, facing[0]) @ (path[-1] - path[0])) > 0 else 1 - u
        uv = np.concatenate([np.c_[along, np.ones(n)], np.c_[along, np.zeros(n)]])
        normal = np.tile(facing * sign, (2, 1))
        out = (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * normal[t[:, 0]]).sum(1).mean() > 0
        faces.append((p, uv, normal, t if out else t[:, ::-1]))
    return {"tagwall": join(faces)}


def spout_pair(road, s, side, gap, high, radius, back, lift, origin):
    foot, look, right = facing_way(road, s, side, gap, "road", origin)
    lower = facing_way(road, s, side, gap, "up", origin)[1] - look * 0.25
    lower /= np.linalg.norm(lower)
    top = foot + UP * high - look * 0.04 + right * 0.03
    lean = (top - foot) / np.linalg.norm(top - foot)
    stand = [spar([foot - UP * 0.3, top], radius, 20), spar([top, top - lean * 0.01], [radius, radius * 0.82], 20)]
    axis = look * 0.85 + lower * 0.5 + UP * 0.12
    axis /= np.linalg.norm(axis)
    root = foot - look * back + UP * lift + right * 0.03
    mouth = root + axis * 0.26
    wide = radius * 1.05
    stub = [spar([root - axis * 0.25, mouth], wide, 20), spar([mouth, mouth - axis * 0.01], [wide, wide * 0.8], 20)]
    holes = [disc(top - lean * 0.012, lean, radius * 0.83), disc(mouth - axis * 0.012, axis, wide * 0.81)]
    return {"v_base": join(stand), "steel_old": join(stub), "wire": join(holes)}


def spout(road, s, side, choice="", gap=0.12, high=1.0, radius=0.15, back=0.3, lift=0.95, origin=ORIGIN):
    if choice == "pair":
        return spout_pair(road, s, side, gap, high, radius, back, lift, origin)
    foot, look, _ = facing_way(road, s, side, gap, "road", origin)
    base, elbow = foot - UP * 0.2 + look * radius, foot + UP * high + look * radius
    tip = elbow + (look + UP) * radius * 1.3
    stub = [spar([base, elbow], radius, 20), spar([elbow, tip], radius, 20), spar([tip, tip + (look + UP) * 0.002], [radius, radius * 0.86], 20)]
    return {"v_base": join(stub), "wire": disc(tip - (look + UP) * 0.02, (look + UP) / np.sqrt(2), radius * 0.87)}


def pipe_fence(road, side, start, end, gap=0.9, origin=ORIGIN):
    path, facing, s = line(road, side, start, end, gap, origin)
    at = np.linspace(0, len(path) - 1, round((s[-1] - s[0]) / 2.9) + 1).round().astype(int)
    way = (path[-1] - path[0]) / np.linalg.norm(path[-1] - path[0])
    posts = [box(path[k] - UP * 0.5, way, (0.1, 1.5, 0.1)) for k in at]
    pipes = [pipe(path + facing * 0.08 + UP * z, 0.028, 8) for z in (0.52, 0.86)]
    n, k = len(path), np.arange(len(path) - 1)
    t = np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]])
    faces = []
    for sign in (1, -1):
        base = path + facing * 0.012 * sign
        p = np.concatenate([base + UP * 0.3, base + UP * 0.94])
        normal = np.tile(facing * sign, (2, 1))
        out = (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * normal[t[:, 0]]).sum(1).mean() > 0
        faces.append((p, np.concatenate([np.c_[s / 2, np.ones(n)], np.c_[s / 2, np.zeros(n)]]), normal, t if out else t[:, ::-1]))
    return {"steel": join([*posts, *pipes]), "logwood": join(faces)}


SPOTS = {"panel": panel, "numbered": numbered, "waypost": waypost, "barricade": barricade, "bent": bent, "drums": drums, "overhead": overhead, "spout": spout}
