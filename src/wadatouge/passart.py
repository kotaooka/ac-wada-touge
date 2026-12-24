from itertools import pairwise

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .facades import planks, ribs, squared
from .lettering import lines, noise, step, weathered, write
from .shopfronts import INK, RED, blank, column
from .walls import grain, picture, rusted

BLUE = (38, 80, 124)
CREAM = (220, 212, 194)
NAVY = (44, 56, 128)


def carved(image, letters, depth=0.75):
    a = np.asarray(image, float)
    mask = np.asarray(letters, float) / 255
    soft = np.asarray(letters.filter(ImageFilter.GaussianBlur(1.6)), float) / 255
    light = np.roll(soft, (3, 3), (0, 1)) - soft
    a = a * (1 - mask * depth)[..., None]
    a = a + np.clip(light, 0, 1)[..., None] * 46 * (1 - mask[..., None])
    return picture(a)


def lichen(a, seed, amount=1.0, colour=(176, 176, 158)):
    shape = a.shape[:2]
    field = noise(seed, shape, 16) + 0.35 * noise(seed + 1, shape, 3)
    big = step(field, 1.55, 1.75)
    ring = step(field, 1.35, 1.55) - big
    fine = step(noise(seed + 2, shape, 3) + 0.6 * noise(seed + 3, shape, 20), 1.8, 2.2)
    k = np.clip((big * 0.75 + fine * 0.6) * amount, 0, 1)[..., None]
    a = a * (1 - 0.25 * ring[..., None] * amount)
    return a * (1 - k) + np.array(colour, float) * k


def rock(seed, shape, colour, moss=0.0):
    a = np.ones((*shape, 3)) * np.array(colour, float)
    a *= (1 + 0.09 * noise(seed, shape, 28) + 0.07 * noise(seed + 1, shape, 5) + 0.09 * noise(seed + 2, shape, 0.8))[..., None]
    a[np.abs(noise(seed + 3, shape, (10, 26))) < 0.02] *= 0.72
    stain = step(noise(seed + 4, shape, (40, 14)), 0.1, 1.9)[..., None] * 0.35
    a = a * (1 - stain) + np.array([96, 82, 64]) * stain
    k = step(noise(seed + 5, shape, 14) + 0.5 * noise(seed + 6, shape, 2), 0.7, 1.9)[..., None] * moss
    return a * (1 - k) + np.array([74, 84, 46]) * k


def monument_pictures(font):
    shape = high, wide = 1024, 512
    y, x = np.mgrid[0:high, 0:wide] / np.array([high, wide])[:, None, None]
    face = np.ones((*shape, 3)) * np.array([98, 86, 80.0])
    edge = 0.05 * noise(801, shape, (60, 6)) + 0.018 * noise(802, shape, (14, 2))
    left = 0.3 - 0.12 * np.clip(y - 0.35, 0, 1)
    right = 0.5 + 0.08 * np.clip(y - 0.3, 0, 1) + 0.28 * np.exp(-(((y - 0.8) / 0.07) ** 2))
    pale = step(x + edge - left, -0.025, 0.025) * step(right - x - edge, -0.02, 0.03) * step(0.97 - y, 0, 0.07) * step(y, 0.05, 0.2)
    pale = (pale * (0.86 + 0.08 * noise(803, shape, (40, 8))))[..., None]
    face = face * (1 - pale) + np.array([138, 150, 158]) * pale
    face *= (1 + 0.05 * noise(804, shape, (70, 2)) + 0.05 * noise(805, shape, 1.0) + 0.05 * noise(806, shape, 30))[..., None]
    bleach = (step(noise(807, shape, (50, 3)), 1.2, 2.6) * step(0.34 - x - 0.1 * noise(808, shape, 30), 0, 0.24))[..., None] * 0.35
    face = face * (1 - bleach) + np.array([158, 152, 148]) * bleach
    scratch = (np.abs(noise(809, shape, (9, 22))) < 0.012) & (noise(810, shape, 24) > 0.9)
    face[scratch] = face[scratch] * 0.6 + 78
    letters = Image.new("L", (wide, high), 0)
    draw = ImageDraw.Draw(letters)
    column(draw, font, "和田林道完成記念碑", 268, 150, 830, 82, 255, "chisel")
    column(draw, font, "神奈川県建之", 104, 620, 890, 30, 190, "chisel")
    made = {"stele": carved(picture(face), letters, 0.72)}

    letters = Image.new("L", (512, 1024), 0)
    column(ImageDraw.Draw(letters), font, "大乗妙典石経塔", 236, 245, 1000, 92, 255, "chisel")
    made["sutra"] = carved(picture(lichen(rock(820, (1024, 512), (116, 111, 97), 0.12), 827, 1.1, (152, 151, 136))), letters, 0.5)
    made["granite"] = picture(lichen(rock(840, (512, 512), (84, 80, 70), 0.55), 848, 0.45))
    made["plinth"] = picture(lichen(rock(850, (512, 512), (96, 84, 74), 0.35), 858, 0.55, (178, 172, 146)))
    made["cobble"] = picture(rock(860, (512, 512), (84, 85, 82), 0.35))
    v, u = np.mgrid[0:256, 0:256]
    cord = 0.72 + 0.28 * np.abs(np.sin((v + u * 2) / 256 * 2 * np.pi * 4))
    made["rope"] = picture(grain(870, (256, 256), (190, 152, 104), (2, 8), 0.16) * cord[..., None])
    image, draw = blank((128, 512), (58, 44, 34))
    draw.polygon([(64, 24), (32, 70), (54, 70), (54, 110), (74, 110), (74, 70), (96, 70)], fill=(206, 168, 44))
    draw.rectangle((24, 130, 104, 400), fill=(212, 208, 194))
    column(draw, font, "大乗妙典石経塔", 64, 136, 396, 36, INK, "print")
    made["sutra_post"] = weathered(image, 872, rust=0, edge=0.2, specks=0.1)
    return made


def carved_board(font):
    wide, high = 2085, 348
    shape = high, wide
    v, u = np.mgrid[0:high, 0:wide]
    wood = np.ones((*shape, 3)) * np.array([112, 70, 40.0])
    wood *= (1 + 0.1 * np.sin((v + 22 * noise(900, shape, (30, 240))) / 6.0) + 0.08 * noise(901, shape, (2, 60)))[..., None]

    def layer(text, at, size, room, turn, pen="sign"):
        sheet = Image.new("L", (wide, high), 0)
        write(ImageDraw.Draw(sheet), font, text, at, size, 255, pen, "mm", room, 0.03)
        return sheet.filter(ImageFilter.MaxFilter(7)).rotate(turn, resample=Image.BICUBIC, center=at)

    def rough(sheet, seed, amount):
        k = np.asarray(sheet.filter(ImageFilter.GaussianBlur(0.9)), float) / 255
        return np.clip((k + amount * noise(seed, shape, 3) - 0.5) * 5 + 0.5, 0, 1)[..., None]

    pane = Image.new("L", (wide, high), 0)
    ImageDraw.Draw(pane).polygon([(1338, 92), (1700, 98), (2052, 128), (2060, 330), (1820, 322), (1380, 292), (1352, 250)], fill=255)
    inset = rough(pane.filter(ImageFilter.GaussianBlur(5)), 904, 0.1)
    dots = np.clip(noise(905, shape, 3) * 2.0, -1, 1)[..., None]
    carved = np.array([100, 70, 46.0]) * (1 + 0.3 * dots)
    rim = np.asarray(pane.filter(ImageFilter.GaussianBlur(7)), float)[..., None] / 255
    wood = wood * (1 - inset) + carved * inset
    wood *= 1 - 0.55 * np.clip(1 - abs(rim - 0.5) * 5, 0, 1)
    white = rough(layer("陣馬山和田峠", (680, 138), 170, 1230, -2.0), 902, 0.07)
    paint = np.array([238, 234, 222.0]) * (0.93 + 0.07 * np.clip(noise(906, shape, 4), -1, 1))[..., None]
    wood = wood * (1 - white) + paint * white
    black = rough(layer("峠の茶店", (1700, 214), 150, 560, -5.0), 903, 0.06)
    marks = rough(ImageChops.lighter(layer("「", (1368, 150), 150, None, -5.0), layer("」", (2030, 268), 150, None, -5.0)), 907, 0.05)
    black = np.maximum(black, marks)
    wood = wood * (1 - black) + np.array([22, 18, 16.0]) * black
    edge = np.minimum(np.minimum(v, high - 1 - v), np.minimum(u, wide - 1 - u) * 2) / 26.0
    wood *= np.clip(0.72 + 0.28 * edge, 0.72, 1.0)[..., None]
    small = np.asarray(Image.fromarray(np.clip(wood, 0, 255).astype(np.uint8)).resize((1024, 256), Image.LANCZOS), float)
    return weathered(picture(small), 903, rust=0.0, edge=0.1, specks=0.0, fade=0.02, stain=0.04)


def bays(font):
    brown, glass = (64, 50, 42), (50, 54, 50)

    def bay(seed):
        image = picture(grain(seed, (256, 256), glass, (30, 30), 0.35))
        return image, ImageDraw.Draw(image)

    def sash(draw):
        for area in ((0, 0, 255, 9), (0, 244, 255, 255), (0, 0, 9, 255), (246, 0, 255, 255), (120, 0, 134, 255)):
            draw.rectangle(area, fill=brown)

    def slips(draw, left, right, seed):
        for k, top in enumerate(range(14, 226, 30)):
            draw.rectangle((left, top, right, top + 25), fill=(222, 218, 204))
            write(draw, font, ("おでん", "山菜そば", "きのこそば", "うどん", "甘　酒", "コーヒー", "ビール", "ラムネ")[(k + seed) % 8], (left + 5, top + 13), 17, INK, "marker", "lm", right - left - 50)
            write(draw, font, ("600円", "700円", "500円", "300円")[(k + seed) % 4], (right - 4, top + 13), 14, RED, "marker", "rm", 38)

    made = {}
    image, draw = bay(910)
    draw.polygon([(10, 10), (70, 10), (10, 120)], fill=(84, 92, 92))
    sash(draw)
    draw.rectangle((150, 108, 236, 242), fill=(206, 204, 194), outline=(150, 148, 140), width=3)
    for x in range(158, 232, 8):
        draw.line((x, 120, x, 226), fill=(96, 96, 92), width=3)
    made["tea_bay_a"] = image
    image, draw = bay(912)
    draw.rectangle((14, 60, 116, 240), fill=(222, 218, 204))
    draw.rectangle((14, 60, 116, 96), fill=(190, 46, 42))
    write(draw, font, "山火事注意", (65, 78), 19, (236, 230, 214), "maru_h", "mm", 94)
    for y, text in ((116, "火の用心"), (142, "ゴミは持ち帰る"), (168, "熊に注意"), (194, "草花をとらない")):
        write(draw, font, text, (65, y), 15, INK, "maru_b", "mm", 92)
    write(draw, font, "和田峠", (65, 224), 13, RED, "maru_b")
    sash(draw)
    draw.rectangle((142, 112, 240, 240), fill=(222, 218, 204))
    write(draw, font, "おみやげ", (191, 128), 17, RED, "marker", "mm", 86)
    draw.line((148, 142, 234, 142), fill=RED, width=2)
    for y, text, price in ((160, "山バッジ", "500円"), (184, "手ぬぐい", "800円"), (208, "絵はがき", "200円"), (230, "木の杖", "600円")):
        write(draw, font, text, (147, y), 14, INK, "marker", "lm", 50)
        write(draw, font, price, (236, y), 13, INK, "marker", "rm", 34)
    made["tea_bay_b"] = image
    image, draw = bay(914)
    slips(draw, 14, 114, 0)
    sash(draw)
    draw.rectangle((140, 200, 244, 244), fill=(120, 96, 70))
    made["tea_bay_c"] = image
    image, draw = bay(916)
    slips(draw, 146, 242, 3)
    sash(draw)
    draw.rectangle((12, 190, 116, 244), fill=(112, 88, 62))
    draw.rectangle((26, 120, 60, 190), fill=(168, 164, 150))
    made["tea_bay_d"] = image
    return made


def tea_pictures(font):
    made = {
        "bluewall": picture(rusted(grain(880, (512, 512), BLUE, (40, 6), 0.07), 881, 0.12)),
        "tea_shutter": picture(rusted(ribs((36, 64, 98), 26, 882, depth=0.45), 883, 0.25).transpose(1, 0, 2)),
        "tea_gable": picture(rusted(grain(884, (512, 512), (176, 174, 164), (30, 20), 0.06), 885, 0.2)),
        "tea_side": picture(rusted(grain(886, (512, 512), (156, 138, 112), (50, 20), 0.08), 887, 0.4)),
        "tea_sheet": picture(rusted(ribs((206, 202, 178), 30, 888, depth=0.2), 889, 0.35)),
        "tea_iron": picture(rusted(grain(890, (256, 256), (40, 35, 34), 12, 0.1), 891, 0.35)),
        "tea_log": picture(rusted(planks((122, 104, 84), 7, 892, wear=0.16), 893, 0.2)),
        "tea_plank": picture(planks((126, 112, 94), 5, 894, level=True, wear=0.12) * np.clip(grain(895, (512, 512), (1, 1, 1), (3, 60), 0.14), 0.6, 1.2)),
        "redroof": picture(rusted(ribs((126, 46, 44), 22, 896, depth=0.24), 897, 0.35)),
        "tea_tarp": picture(grain(898, (256, 256), (24, 86, 168), (6, 24), 0.18)),
        "stairwood": picture(planks((134, 118, 92), 2, 899, level=True, wear=0.14)),
        "teasign": carved_board(font),
        **bays(font),
    }
    a = np.array(made["bluewall"].resize((256, 512)), float)
    bare = step(noise(905, (512, 256), (9, 6)) + 0.5 * noise(906, (512, 256), 2), 0.9, 1.1)[..., None] * 0.7
    chip = step(noise(907, (512, 256), (12, 8)) + 0.4 * noise(908, (512, 256), 2), 1.5, 1.7)[..., None]
    a = a * 0.8 * (1 - bare) + np.array([44, 46, 52]) * bare
    made["tea_door"] = picture(a * (1 - chip) + np.array([196, 190, 160]) * chip)

    image, draw = blank((512, 128), (30, 60, 94))
    notes = (
        (6, 120, "ゴミは持ち帰って", (226, 222, 208), ("山にゴミ箱はありません", "各自でお持ち帰りを", "お願いします")), (130, 262, "駐車料金は売店へ", (218, 210, 180), ("駐車される方は", "売店で料金を", "お支払いください")),
        (272, 380, "本日は終了", (222, 220, 214), ("またのお越しを", "お待ちしております", "峠の茶店")), (390, 506, "お　願　い", (214, 212, 202), ("トイレはきれいに", "使いましょう", "和田峠")),
    )
    for k, (x0, x1, text, back, body) in enumerate(notes):
        draw.rectangle((x0, 6, x1, 122), fill=back, outline=(150, 146, 134), width=2)
        write(draw, font, text, ((x0 + x1) / 2, 24), 15, RED if k % 2 else INK, "heavy", "mm", x1 - x0 - 10)
        lines(draw, font, x0 + 7, x1 - 7, (52, 76, 100), INK, body, 8, "maru_b")
    made["tea_notes"] = image

    chalk = (232, 226, 218)
    image, draw = blank((256, 512), (184, 24, 36))
    column(draw, font, "おでん", 128, 20, 226, 84, chalk, "fude")
    for k, letter in enumerate("コーヒー"):
        if letter == "ー":
            draw.rounded_rectangle((122, 256 + 60 * k, 134, 302 + 60 * k), 6, fill=chalk)
        else:
            write(draw, font, letter, (128, 280 + 60 * k), 66, chalk, "fude")
    fold = 0.9 + 0.1 * np.sin(np.arange(256) / 256 * 2 * np.pi * 2.5)
    made["nobori"] = weathered(picture(np.asarray(image, float) * fold[None, :, None]), 920, rust=0, edge=0.1, specks=0, fade=0.06)

    image, draw = blank((256, 512), (220, 220, 214))
    write(draw, font, "警 告", (128, 62), 80, RED, "heavy")
    write(draw, font, "車両乗入禁止", (128, 136), 36, RED, "heavy", "mm", 220)
    lines(draw, font, 28, 228, range(194, 440, 34), INK, ("この先は登山道です。", "車両の乗り入れは", "固く禁止します。", "違反した場合は", "関係法令により", "処罰されることが", "あります。"), 14, "maru_b")
    write(draw, font, "神奈川県", (128, 466), 26, INK, "print")
    draw.rectangle((2, 2, 253, 509), outline=(150, 40, 40), width=5)
    made["tea_warn"] = weathered(image, 923, rust=0.02, edge=0.2, specks=0.04)
    return made


def trail_map(font):
    image, draw = blank((1024, 512), (214, 218, 218))
    grey, rose, indigo = (64, 66, 72), (178, 60, 70), (52, 60, 110)

    def heading(text, x, y, high, ink, wide):
        write(draw, font, text, (x, y), high, ink, "print", "mm", wide)

    draw.ellipse((112, 18, 152, 58), fill=(56, 138, 78))
    write(draw, font, "関東ふれあいの道", (340, 40), 46, (178, 42, 46), "ink", "mm", 360)
    heading("富士見のみち", 172, 92, 24, rose, 170)
    heading("陣馬高原下 ◀ 14.7km ▶ 上川乗", 172, 112, 15, grey, 220)
    lines(draw, font, 24, 320, range(134, 180, 16), grey, ("陣馬高原下から和田峠を越え、", "生藤山・熊倉山の尾根を歩いて", "上川乗へ下る、健脚向きの道です。"), 9)
    image.paste(picture(np.linspace((86, 128, 190), (176, 196, 216), 82)[:, None] * np.ones((82, 134, 1))), (24, 182))
    draw.polygon([(24, 250), (70, 214), (92, 204), (112, 214), (157, 246), (157, 264), (24, 264)], fill=(52, 76, 128))
    draw.polygon([(76, 211), (92, 204), (106, 211), (98, 218), (90, 214), (84, 219)], fill=(224, 228, 234))
    for y, text, note in ((182, "生藤山", "標高990m　富士山の展望"), (220, "熊倉山", "標高966m　静かな尾根道"), (388, "景信山", "標高727m　茶屋あり"), (416, "明王峠", "標高738m　茶屋あり"), (444, "陣場山", "標高855m　白馬の像")):
        draw.rectangle((168, y, 208, y + 18), fill=(62, 60, 142))
        write(draw, font, text, (188, y + 9), 12, (226, 226, 226), "print")
        lines(draw, font, 214, 322, (y + 9,), grey, (note,), 7)
    heading("鳥のみち", 172, 296, 24, rose, 110)
    heading("高尾山口駅 ◀ 19.4km ▶ 陣馬高原下", 172, 318, 15, grey, 220)
    lines(draw, font, 24, 320, range(340, 386, 16), grey, ("高尾山口駅から高尾山、小仏城山、", "景信山、陣馬山をたどり、", "陣馬高原下へ下る尾根歩きの道です。"), 9)
    draw.rectangle((24, 388, 150, 476), fill=(176, 188, 194))
    draw.rectangle((24, 436, 150, 476), fill=(120, 138, 78))
    draw.rectangle((84, 424, 138, 440), fill=(72, 54, 50))
    heading("ごあんない", 478, 92, 26, (52, 66, 140), 130)
    lines(draw, font, 344, 620, range(120, 256, 19), indigo, ("関東ふれあいの道は、", "関東の一都六県をめぐる", "自然歩道です。", "美しい自然や、歴史、", "文化にふれながら", "歩くことができます。", "ごみは持ち帰りましょう。"), 11)
    heading("富士見のみち・鳥のみちルート", 478, 270, 19, rose, 250)
    lines(draw, font, 680, 1000, range(30, 178, 21), grey, ("歩くときのお願い", "・道標を確かめ、登山道を歩きましょう。", "・草花や木を大切にしましょう。", "・ごみは必ず持ち帰りましょう。", "・たばこ、たき火に注意しましょう。", "・熊やハチ、ヘビに注意しましょう。", "・日没前に下山しましょう。"), 11)
    field = noise(944, (180, 290), 22)[..., None]
    land = np.where(field > 0.3, [214, 206, 150], np.where(field > -0.2, [136, 206, 196], [98, 190, 196]))
    image.paste(picture(land * (1 + 0.04 * noise(945, (180, 290), 1.5))[..., None]), (330, 284))
    draw.polygon([(330, 464), (330, 430), (388, 444), (430, 436), (470, 464)], fill=(70, 122, 188))
    image.paste(picture((206 + 8 * noise(946, (262, 316), 3))[..., None] * [0.98, 1.0, 0.98]), (684, 184))
    rng = np.random.default_rng(947)
    paths = ([(344, 296), (440, 360), (520, 400), (610, 420)], [(796, 190), (810, 300), (790, 370), (870, 440)])
    for path in paths:
        for a, b in pairwise(path):
            t = np.linspace(0, 1, 9)[:, None]
            way = np.array(a) * (1 - t) + np.array(b) * t + rng.normal(0, 5, (9, 2)) * np.sin(t * np.pi)
            draw.line([tuple(p) for p in way], fill=(204, 48, 52), width=4, joint="curve")
    draw.rectangle((330, 284, 620, 464), outline=(150, 112, 90), width=2)
    draw.rectangle((684, 184, 1000, 446), outline=(120, 120, 120), width=2)
    draw.rectangle((676, 390, 762, 460), fill=(226, 226, 222), outline=INK, width=2)
    draw.rectangle((676, 390, 762, 404), fill=INK)
    draw.rectangle((730, 410, 736, 452), fill=(140, 84, 50))
    draw.rectangle((716, 418, 752, 426), fill=(96, 52, 38))
    write(draw, font, "環境省・東京都", (900, 484), 26, INK, "print")
    return weathered(image, 948, rust=0.0, edge=0.08, specks=0.02, fade=0.02)


def park_pictures(font):
    made = {"kantomap": trail_map(font)}
    green, red = (60, 132, 96), (190, 40, 44)
    image, draw = blank((1024, 512), (214, 216, 210))
    draw.rectangle((18, 46, 1005, 466), outline=green, width=4)
    draw.rectangle((190, 8, 830, 84), fill=(214, 216, 210))
    write(draw, font, "和田峠駐車場料金／日", (512, 46), 60, NAVY, "heavy", "mm", 600)
    rows = (("中　型　車（マイクロ含む）", "1,500円", NAVY), ("普通・軽自動車", "800円", NAVY), ("普通・軽自動車（年末年始料金）", "1,000円", red), ("オートバイ", "500円", NAVY), ("自　転　車", "200円", NAVY))
    for k, (text, price, ink) in enumerate(rows):
        y = 128 + 76 * k
        if k:
            draw.line((26, y - 38, 998, y - 38), fill=NAVY, width=3)
        write(draw, font, text, (36, y), 48, ink, "heavy", "lm", 640)
        write(draw, font, price, (980, y), 48, ink, "heavy", "rm")
    draw.line((720, 90, 720, 462), fill=NAVY, width=3)
    write(draw, font, "駐車場内における盗難・事故等につきましては一切の責任を負いません", (512, 490), 30, red, "print", "mm", 960)
    made["parkfee"] = weathered(image, 930, rust=0.02, edge=0.4, specks=0.05, stain=0.04)

    image = picture(planks((98, 84, 72), 6, 931, level=True, wear=0.16)).resize((1024, 512))
    draw = ImageDraw.Draw(image)
    write(draw, font, "県立陣馬相模湖自然公園", (512, 62), 84, CREAM, "heavy", "mm", 900)
    write(draw, font, "和田峠有料駐車場", (540, 150), 60, (222, 104, 88), "heavy", "mm", 520)
    for k, text in enumerate(("マイクロバス", "普　通　車", "バイク自転車")):
        write(draw, font, text, (370, 250 + 72 * k), 54, CREAM, "heavy", "lm", 290)
    write(draw, font, "管理者　和田峠茶店", (770, 470), 40, (222, 150, 128), "heavy", "mm", 420)
    draw.rectangle((96, 128, 236, 216), fill=(220, 218, 208))
    write(draw, font, "駐車禁止区域", (166, 148), 20, INK, "print")
    draw.rectangle((676, 196, 1000, 430), fill=(218, 216, 206))
    write(draw, font, "和田峠駐車場料金", (838, 218), 32, (110, 96, 84), "print")
    for k, (text, price) in enumerate((("マイクロ・中型", "1,500円"), ("普　通　車", "800円"), ("オートバイ", "500円"), ("自　転　車", "200円"))):
        write(draw, font, text, (684, 258 + 46 * k), 34, INK, "heavy", "lm", 170)
        write(draw, font, price, (994, 258 + 46 * k), 34, INK, "heavy", "rm", 130)
    made["natpark"] = weathered(image, 932, rust=0, edge=0.2, specks=0.1, fade=0.04)

    image, draw = blank((1024, 512), (216, 216, 210))
    for text, x, ink in (("和田峠", 30, INK), ("有料", 378, RED), ("駐車場", 620, INK)):
        write(draw, font, text, (x, 150), 118, ink, "heavy", "lm")
    write(draw, font, "終日　１回　８００円", (512, 360), 110, INK, "heavy", "mm", 900)
    made["lotboard"] = weathered(image, 934, rust=0.04, edge=0.3, specks=0.05)

    image, draw = blank((256, 512), (212, 214, 206))
    draw.rectangle((8, 8, 247, 100), fill=(220, 206, 92))
    write(draw, font, "トレイルランニング", (128, 38), 26, INK, "heavy", "mm", 224)
    write(draw, font, "を楽しむ方へ", (128, 74), 26, INK, "heavy")
    rules = (("歩く人が優先", "追い越しは歩いて"), ("すれ違いは", "ひと声かけて"), ("登山道を", "外れない"), ("ごみは", "持ち帰る"))
    for k, (x, y) in enumerate(((14, 112), (132, 112), (14, 276), (132, 276))):
        draw.rectangle((x, y, x + 110, y + 150), outline=(150, 150, 146), width=2)
        lines(draw, font, x + 6, x + 104, (y + 16, y + 34), INK, rules[k], 8, "maru_b")
        draw.ellipse((x + 36, y + 52, x + 62, y + 78), fill=((214, 130, 110), (126, 176, 200))[k % 2])
        draw.polygon([(x + 49, y + 78), (x + 30, y + 130), (x + 70, y + 130)], fill=((120, 170, 196), (214, 150, 110))[k % 2])
    lines(draw, font, 16, 240, (448, 470, 492), (52, 100, 72), ("みんなが気持ちよく歩ける山に。", "マナーを守って楽しみましょう。", "東京都"), 10, "maru_b")
    made["trailrun"] = weathered(image, 966, rust=0, edge=0.15, specks=0.03)
    return made | small_boards(font)


def small_boards(font):
    made = {}
    brown, pale, wine = (70, 42, 32), (216, 208, 190), (166, 44, 62)
    for name, text, latin, far in (("way_traverse", "陣場山（まき道）", "Mt.Jinba (Traverse)", "1.1km"), ("way_jinba", "陣場山", "Mt.Jinba", "0.7km")):
        image, draw = blank((512, 128), brown)
        write(draw, font, "関東ふれあいの道", (256, 14), 13, pale, "print")
        write(draw, font, text, (256, 48), 44, pale, "goth_b", "mm", 440)
        write(draw, font, latin, (256, 84), 17, pale, "goth_r")
        write(draw, font, far, (256, 108), 22, pale, "goth_b")
        made[name] = weathered(image, 969, rust=0.02, edge=0.1, specks=0.04)
    image, draw = blank((128, 512), brown)
    column(draw, font, "環境省・東京都", 64, 14, 498, 62, pale, "goth_b")
    made["way_ministry"] = weathered(image, 970, rust=0.02, edge=0.1, specks=0.04)

    image, draw = blank((256, 256), (222, 208, 70))
    draw.rectangle((0, 0, 255, 255), outline=(214, 214, 204), width=26)
    write(draw, font, "車両通行止", (128, 74), 40, (178, 88, 40), "heavy", "mm", 190)
    write(draw, font, "close", (128, 138), 40, (178, 88, 40), "print")
    write(draw, font, "東京都森林事務所", (128, 200), 24, INK, "print", "mm", 196)
    made["hanging"] = weathered(image, 972, rust=0.0, edge=0.15, specks=0.03)
    image, draw = blank((128, 512), (222, 142, 44))
    draw.rectangle((26, 12, 102, 500), fill=(220, 214, 204))
    column(draw, font, "通行止", 64, 18, 190, 50, wine, "print")
    column(draw, font, "台風災害の為", 64, 216, 490, 42, wine, "print")
    made["typhoon"] = weathered(image, 973, rust=0.0, edge=0.15, specks=0.04)
    amber = (222, 138, 34)
    image, draw = blank((512, 512), amber)
    draw.polygon([(256, 14), (498, 256), (256, 498), (14, 256)], outline=INK, width=10)
    write(draw, font, "林道", (256, 206), 130, INK, "heavy")
    write(draw, font, "栃谷線", (256, 320), 84, INK, "heavy")
    made["rindo"] = weathered(image, 974, rust=0.04, edge=0.0, specks=0.04)
    return made


def toilet_pictures(font):
    shape = 512, 1024
    y, x = np.mgrid[0:512, 0:1024]
    groove = np.abs(np.sin((x + 9 * noise(980, shape, (60, 5))) / 1024 * np.pi * 40))
    bark = np.ones((*shape, 3)) * np.array([138, 102, 82.0])
    bark *= (1 + 0.12 * noise(981, shape, (40, 3)) + 0.07 * noise(982, shape, 1.0))[..., None]
    bark *= (0.42 + 0.58 * step(groove, 0.06, 0.42))[..., None]
    bark *= 1 - 0.4 * step(noise(983, shape, (2, 7)), 1.5, 2.0)[..., None]
    dirt = (np.clip(1 - y / 150, 0, 1) * step(noise(984, shape, (50, 8)), -0.5, 1.2))[..., None] * 0.7
    made = {"bark": picture(bark * (1 - dirt) + np.array([52, 46, 40]) * dirt)}
    v, u = (np.mgrid[0:128, 0:256] - np.array([64, 128])[:, None, None]) / np.array([56, 118])[:, None, None]
    a = np.arctan2(v, u)
    r = np.hypot(v, u) * (1 + 0.04 * np.sin(5 * a) + 0.03 * np.sin(9 * a + 1))
    around = np.asarray(made["bark"].crop((384, 60, 640, 188)), float)
    patch = np.where((r < 0.9)[..., None], grain(985, (128, 256), (178, 130, 94), (10, 30), 0.06), np.where((r < 1.0)[..., None], 44, around))
    made["barkpatch"] = picture(patch)

    tan, knob, ink = (134, 112, 78), (176, 174, 168), (40, 66, 150)
    for name in ("wcdoor_a", "wcdoor_b"):
        image, draw = blank((256, 512), (78, 62, 52))
        for area in ((0, 0, 255, 14), (0, 238, 255, 276), (0, 498, 255, 511)):
            draw.rectangle(area, fill=tan)
        if name == "wcdoor_a":
            draw.ellipse((16, 244, 42, 270), fill=knob)
            draw.rectangle((74, 88, 166, 196), fill=(218, 216, 208))
            for k, (text, colour) in enumerate((("ティッシュ以外の物を", RED), ("入れないで下さい", RED), ("汲み取りに支障が出ます", ink), ("ご協力お願いします", ink))):
                column(draw, font, text, 154 - 22 * k, 94, 190, 11, colour, "print")
            for left in (78, 160):
                draw.rectangle((left, 318, left + 12, 420), fill=(156, 152, 142))
            for left in (30, 172):
                for top in range(452, 484, 8):
                    draw.rectangle((left, top, left + 54, top + 4), fill=(44, 34, 30))
        else:
            draw.ellipse((214, 244, 240, 270), fill=knob)
            draw.rectangle((50, 410, 190, 480), fill=(58, 46, 40))
            for left in range(58, 186, 9):
                draw.line((left, 416, left, 474), fill=(112, 100, 88), width=3)
        made[name] = weathered(image, 986, rust=0.05, edge=0.2, specks=0.03)
    image = picture(grain(988, (512, 256), (126, 130, 126), (40, 20), 0.07) * np.linspace(0.55, 1.05, 512)[:, None, None])
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 450, 255, 511), fill=(72, 70, 64))
    draw.rectangle((12, 290, 66, 340), fill=(52, 52, 54))
    draw.rectangle((18, 306, 60, 336), fill=(206, 206, 200))
    draw.polygon([(30, 388), (120, 396), (112, 470), (44, 470)], fill=(212, 212, 206))
    draw.ellipse((24, 372, 126, 412), fill=(228, 228, 222), outline=(150, 150, 146), width=4)
    draw.rectangle((190, 400, 214, 470), fill=(146, 164, 170))
    draw.rectangle((0, 0, 20, 511), fill=(48, 46, 44))
    made["wc_inside"] = image
    image, draw = blank((128, 128), (222, 220, 212))
    draw.ellipse((36, 14, 92, 70), outline=RED, width=8)
    draw.line((46, 24, 82, 60), fill=RED, width=8)
    write(draw, font, "この水は飲めません", (64, 96), 16, RED, "heavy", "mm", 112)
    made["wc_water"] = image
    made["wc_stump"] = picture(rusted(planks((112, 96, 80), 9, 989, wear=0.2), 990, 0.2))
    return made


def pictures(font):
    return {k: squared(v) for part in (monument_pictures, tea_pictures, park_pictures, toilet_pictures) for k, v in part(font).items()}
