import numpy as np
from PIL import Image, ImageDraw

from .lettering import fitted, lines, noise, step, upright, weathered, write
from .lettering import painted as brushed

INK, WHITE, RED = (38, 36, 36), (226, 224, 216), (196, 44, 40)
NAVY, BLUE = (34, 50, 110), (28, 98, 190)


def blank(size, back):
    image = Image.new("RGB", size, back)
    return image, ImageDraw.Draw(image)


def column(draw, font, text, x, top, bottom, high, ink, pen="heavy", wide=None):
    for k, letter in enumerate(text):
        upright(draw, font, letter, (x, top + (bottom - top) * (k + 0.5) / len(text)), high, ink, pen, wide)


def cloth(image, seed, folds=14):
    a = np.asarray(image, float)
    n = a.shape[1]
    x = np.arange(n) / n * 2 * np.pi
    wave = 0.95 + 0.05 * np.sin(x * folds + 0.8 * np.sin(x * 3))
    return weathered(Image.fromarray(np.clip(a * wave[None, :, None], 0, 255).astype(np.uint8)), seed, rust=0, edge=0.12, specks=0.0, stain=0.15, fade=0.04)


def slits(draw, size, count):
    for k in range(1, count):
        x = size[0] * k // count
        draw.line((x, size[1] * 0.12, x, size[1]), fill=(142, 136, 122), width=3)
    for k in range(count * 2):
        x = size[0] * (k + 0.5) / count / 2
        draw.chord((x - size[0] / count / 5, -14, x + size[0] / count / 5, 14), 0, 180, fill=(40, 34, 30))


def merry(draw, x, y, r):
    pen = {"outline": INK, "width": 3}
    draw.ellipse((x - r * 0.55, y - r * 1.2, x + r * 0.55, y - r * 0.2), **pen)
    for e in (-1, 1):
        draw.arc((x + e * r * 0.24 - r * 0.12, y - r * 0.86, x + e * r * 0.24 + r * 0.12, y - r * 0.66), 190, 350, fill=INK, width=3)
        draw.ellipse((x + e * r * 0.6 - r * 0.12, y - r * 0.85, x + e * r * 0.6 + r * 0.12, y - r * 0.5), **pen)
        draw.arc((x + e * r * 0.45 - r * 0.45, y + r * 0.45, x + e * r * 0.45 + r * 0.45, y + r * 1.0), 0, 360, fill=INK, width=3)
    draw.arc((x - r * 0.28, y - r * 0.68, x + r * 0.28, y - r * 0.34), 20, 160, fill=INK, width=4)
    draw.ellipse((x - r * 0.85, y - r * 0.25, x + r * 0.85, y + r * 0.8), **pen)
    draw.line([(x - r * 0.2, y + r * 0.35), (x + r * 0.95, y - r * 0.55)], fill=INK, width=6)
    draw.ellipse((x - r * 0.5, y + r * 0.1, x + r * 0.05, y + r * 0.62), fill=WHITE, outline=INK, width=3)


def curtains(font):
    size = (1024, 256)
    paper = (222, 216, 202)
    left, draw = blank(size, paper)
    merry(draw, 92, 128, 70)
    column(draw, font, "三代目", 178, 46, 140, 28, INK, "ink")
    column(draw, font, "山上屋", 150, 140, 236, 28, INK, "ink")
    for text, x in (("陣", 300), ("馬", 470), ("そ", 628), ("ば", 774)):
        write(draw, font, text, (x, 142), 150, (30, 30, 32), "fat")
    write(draw, font, "十割そば 手打ち", (934, 110), 22, INK, "ink", "mm", 150)
    write(draw, font, "生粉打ち", (934, 160), 36, INK, "ink", "mm", 140)
    slits(draw, size, 7)
    right, draw = blank(size, paper)
    column(draw, font, "手打そば", 96, 40, 216, 40, INK, "ink")
    for k, text in enumerate("三代目山上屋"):
        write(draw, font, text, (238 + 100 * k, 158), 104, (30, 30, 32), "fat")
    draw.rectangle((818, 182, 848, 212), outline=RED, width=4)
    merry(draw, 926, 128, 70)
    slits(draw, size, 7)
    return {"v_noren_soba": cloth(left, 801), "v_noren_shop": cloth(right, 802)}


def guide(font):
    image, draw = blank((512, 512), (18, 104, 208))
    draw.rounded_rectangle((9, 9, 502, 502), 14, outline=(232, 236, 238), width=5)
    white = (232, 236, 238)
    for text, x, wide in (("上野原", 122, 200), ("和田峠", 382, 200)):
        write(draw, font, text, (x, 66), 66, white, "road", "mm", wide)
    write(draw, font, "Uenohara", (122, 134), 46, white, "number", "mm", 196)
    write(draw, font, "Wada Pass", (382, 134), 46, white, "number", "mm", 208)
    draw.line([(204, 480), (206, 424), (216, 370), (246, 310), (292, 258), (350, 222)], fill=white, width=38, joint="curve")
    draw.line([(206, 420), (128, 338)], fill=white, width=27)
    draw.polygon([(410, 198), (326, 190), (356, 266)], fill=white)
    for a, b in (((52, 262), (112, 326)), ((112, 262), (52, 326))):
        draw.line([a, b], fill=white, width=26)
        draw.line([a, b], fill=(206, 40, 50), width=17)
    draw.regular_polygon((264, 286, 54), 6, fill=(18, 104, 208), outline=white, width=5)
    write(draw, font, "521", (264, 286), 50, white, "number")
    return weathered(image, 811, rust=0.02, edge=0.15, specks=0.02, fade=0.03)


def notices(font):
    made = {}
    image, draw = blank((256, 1024), (224, 222, 214))
    for text, x in (("警", 70), ("告", 186)):
        write(draw, font, text, (x, 82), 74, RED, "maru_h")
    column(draw, font, "この先大型車通行不能", 190, 140, 1000, 84, RED, "maru_h", 84)
    draw.ellipse((54, 412, 92, 444), fill=(96, 184, 140))
    draw.rectangle((69, 438, 77, 456), fill=(96, 184, 140))
    column(draw, font, "東京都", 72, 520, 830, 54, INK, "maru_b")
    for seed in range(3):
        rng = np.random.default_rng(seed)
        points = np.cumsum(rng.normal(0, 15, (9, 2)), 0) + [70, 250 + 45 * seed]
        draw.line([tuple(p) for p in points], fill=(74, 72, 70), width=4)
    made["v_warning"] = weathered(image, 812, rust=0.2, edge=0.45, specks=0.06, stain=0.1, fade=0.06)

    image, draw = blank((512, 256), (226, 198, 88))
    write(draw, font, "バス折返し場につき", (260, 46), 42, NAVY, "heavy", "mm", 390)
    fitted(image, font, "駐停車禁止", (28, 84, 484, 178), (192, 92, 106))
    draw.line((26, 190, 484, 184), fill=(192, 80, 94), width=4)
    write(draw, font, "路線バス", (376, 220), 34, NAVY, "heavy", "mm", 180)
    for x, high in ((262, 250), (438, 190)):
        draw.line((x, 10, x + 2, high), fill=(214, 168, 40), width=14)
    write(draw, font, "バス折返し場につき", (260, 46), 42, NAVY, "heavy", "mm", 390)
    fitted(image, font, "駐停車禁止", (28, 84, 484, 178), (190, 84, 98))
    draw.rectangle((3, 3, 508, 252), outline=(176, 172, 158), width=6)
    made["v_nopark"] = weathered(image, 813, rust=0.06, edge=0.35, specks=0.04, stain=0.2, fade=0.1)

    image, draw = blank((256, 512), (222, 220, 206))
    column(draw, font, "バス折返場", 132, 26, 430, 72, (72, 112, 164), "heavy")
    column(draw, font, "駐車禁止", 212, 28, 270, 48, (164, 116, 154), "heavy")
    column(draw, font, "バスがバックします", 64, 46, 300, 25, (96, 134, 176), "heavy")
    column(draw, font, "ご注意下さい", 42, 240, 420, 25, (96, 134, 176), "heavy")
    write(draw, font, "路線バス", (150, 468), 34, (106, 140, 178), "heavy", "mm", 170)
    made["v_busback"] = weathered(image, 814, rust=0.12, edge=0.5, specks=0.06, stain=0.2, fade=0.12)

    image, draw = blank((256, 128), (224, 224, 220))
    for x, colour in ((76, (212, 40, 70)), (180, (34, 92, 200))):
        draw.ellipse((x - 12, 14, x + 12, 38), fill=colour)
        draw.rounded_rectangle((x - 20, 42, x + 20, 80), 8, fill=colour)
        draw.rectangle((x - 14, 78, x - 3, 116), fill=colour)
        draw.rectangle((x + 3, 78, x + 14, 116), fill=colour)
    draw.polygon([(76, 46), (48, 94), (104, 94)], fill=(212, 40, 70))
    draw.rectangle((124, 14, 130, 114), fill=(120, 110, 70))
    made["v_wc"] = weathered(image, 815, rust=0, edge=0.1, specks=0)

    image, draw = blank((256, 1024), (74, 176, 128))
    draw.regular_polygon((128, 92, 56), 12, fill=(38, 70, 62))
    draw.ellipse((96, 60, 160, 124), fill=(74, 176, 128))
    write(draw, font, "防", (128, 92), 40, (38, 70, 62), "maru_b")
    column(draw, font, "その電話、「", 184, 180, 520, 52, INK, "maru_b")
    column(draw, font, "振り込め詐欺", 184, 520, 860, 52, (112, 206, 160), "maru_b")
    column(draw, font, "」", 184, 850, 910, 52, INK, "maru_b")
    column(draw, font, "ではないですか？", 116, 540, 990, 48, INK, "maru_b")
    column(draw, font, "高尾警察署・高尾防犯協会", 52, 400, 960, 34, INK, "maru_m")
    made["v_phone"] = weathered(image, 816, rust=0, edge=0.2, specks=0.03, fade=0.05)

    image, draw = blank((256, 384), (228, 186, 34))
    draw.rectangle((0, 246, 256, 384), fill=(224, 222, 214))
    for text, x, top, bottom, high in (("子供の", 204, 14, 130, 42), ("飛び出し", 138, 60, 238, 42), ("注意！", 70, 106, 238, 46)):
        column(draw, font, text, x, top, bottom, high, INK, "maru_h")
    draw.ellipse((24, 22, 84, 88), fill=(232, 226, 210), outline=INK, width=3)
    draw.chord((22, 14, 86, 72), 180, 360, fill=INK)
    draw.ellipse((176, 176, 236, 226), outline=INK, width=4)
    write(draw, font, "タクシーのご利用は", (128, 272), 24, INK, "print", "mm", 216)
    write(draw, font, "タクシーのりば", (128, 308), 32, INK, "heavy", "mm", 232)
    write(draw, font, "乗務員募集中", (138, 356), 28, INK, "print", "mm", 190)
    made["v_child"] = weathered(image, 817, rust=0.1, edge=0.3, specks=0.05, stain=0.1)

    image, draw = blank((256, 512), (150, 62, 64))
    draw.rectangle((70, 96, 170, 226), fill=(98, 68, 44), outline=(176, 96, 92), width=4)
    draw.ellipse((104, 34, 136, 66), fill=(202, 160, 152))
    column(draw, font, "消火器", 120, 270, 440, 48, (222, 190, 184), "heavy")
    made["v_extinguisher"] = weathered(image, 818, rust=0.15, edge=0.3, specks=0.02, stain=0.1, fade=0.1)

    image, draw = blank((512, 256), (226, 224, 214))
    for text, x, y in (("有料駐車場", 276, 56), ("終日", 98, 128), ("￥800", 338, 128), ("前払", 98, 198), ("前の家", 338, 198)):
        write(draw, font, text, (x, y), 54, (190, 44, 44), "kyo", "mm", None, 0.2)
    made["v_paid"] = weathered(image, 819, rust=0.04, edge=0.2, specks=0.02)

    image, draw = blank((512, 256), (84, 50, 34))
    for k, text in enumerate(("←", "有", "料", "駐", "車", "場")):
        x, y = 26 + 156 * (k % 3), 18 + 114 * (k // 3)
        draw.rectangle((x, y, x + 148, y + 104), fill=(206, 202, 196))
        if k == 0:
            draw.polygon([(x + 30, y + 52), (x + 70, y + 24), (x + 70, y + 42), (x + 118, y + 42), (x + 118, y + 62), (x + 70, y + 62), (x + 70, y + 80)], fill=(168, 74, 104))
        else:
            write(draw, font, text, (x + 74, y + 52), 78, (52, 50, 50) if k < 3 else (182, 84, 116), "kai_b")
    made["v_parking"] = weathered(image, 820, rust=0.12, edge=0.3, specks=0.05, stain=0.15, fade=0.1)

    image, draw = blank((512, 384), (28, 52, 84))
    brushed(image, font, "辻野養魚場", (44, 30, 472, 132), (206, 208, 206), "kai_b", 821, False, 0.04, 0.9, 0.2)
    write(draw, font, "やまめ、ます釣場", (290, 186), 44, (206, 208, 206), "kai_b", "mm", 330)
    write(draw, font, "直進 1km", (250, 312), 54, (206, 208, 206), "kai_b", "mm", 300)
    draw.polygon([(60, 150), (30, 196), (50, 196), (50, 260), (70, 260), (70, 196), (90, 196)], fill=(206, 208, 206))
    made["v_fishfarm"] = weathered(image, 821, rust=0.1, edge=0.25, specks=0.03)
    return made


def boards(font):
    made = {}
    image, draw = blank((1024, 256), (214, 212, 202))
    write(draw, font, "陣馬そば", (200, 140), 66, (66, 64, 62), "goth_b", "mm", 240)
    for k, text in enumerate("山上屋"):
        write(draw, font, text, (452 + 196 * k, 122), 178, (62, 60, 58), "kai_b", "mm", 176)
    worn = np.asarray(image, float)
    k = step(noise(822, worn.shape[:2], (30, 8)), 1.0, 2.2)[..., None] * 0.5
    image = Image.fromarray((worn * (1 - k) + np.array([206, 204, 196]) * k).astype(np.uint8))
    made["v_sign_shop"] = weathered(image, 823, rust=0.16, edge=0.45, specks=0.02, stain=0.06)

    image, draw = blank((1024, 256), (206, 166, 74))
    for text, x in (("化粧品", 62), ("日用品", 130), ("果物", 200), ("菓子", 268)):
        column(draw, font, text, x, 34, 226, 50, (156, 122, 58), "heavy")
    brushed(image, font, "陣馬亭", (322, 48, 770, 212), (98, 76, 48), "goth_h", 824, False, 0.03, 0.92, 0.3)
    draw.polygon([(786, 236), (876, 60), (940, 236)], fill=(206, 186, 138))
    column(draw, font, "ハイカーの", 800, 30, 150, 26, (168, 132, 66), "ink")
    column(draw, font, "みやげ", 960, 40, 190, 34, (168, 132, 66), "ink")
    draw.rectangle((4, 4, 1019, 251), outline=(172, 170, 160), width=14)
    made["v_sign_inn"] = weathered(image, 824, rust=0.1, edge=0.35, specks=0.03, stain=0.5, fade=0.1)

    image, draw = blank((1024, 512), (206, 202, 192))
    draw.rectangle((0, 0, 655, 300), fill=(120, 52, 112))
    for text, x in (("贈答品", 110), ("記念品", 328), ("引出物", 546)):
        draw.rounded_rectangle((x - 102, 16, x + 102, 92), 38, fill=(214, 212, 206))
        write(draw, font, text, (x, 54), 56, (74, 92, 124), "heavy", "mm", 160)
    slant = Image.new("L", image.size, 0)
    fitted(slant, font, "八王子", (30, 134, 290, 214), 255, "goth_h")
    fitted(slant, font, "ハリカ", (310, 112, 620, 224), 255, "goth_h")
    image.paste((220, 218, 210), (0, 0), slant.transform(slant.size, Image.Transform.AFFINE, (1, 0.24, -0.24 * 170, 0, 1, 0), Image.Resampling.BICUBIC))
    draw.rounded_rectangle((10, 238, 645, 292), 26, fill=(210, 204, 206))
    write(draw, font, "八王子郵便局 本局前", (300, 265), 40, (106, 98, 132), "road", "mm", 520)
    for k in range(3):
        x = 4 + 336 * k
        draw.rectangle((x, 308, x + 330, 508), fill=(214, 210, 200))
        draw.rectangle((x, 372, x + 330, 448), fill=(196, 88, 82))
        write(draw, font, ("不動産の金融", "電話の金融", "不動産金融")[k], (x + 165, 340), 42, (64, 62, 60), "heavy", "mm", 290)
        fitted(image, font, ("時計", "めがね", "大")[k], (x + 34, 384, x + (296 if k < 2 else 110), 436), (222, 212, 198))
        write(draw, font, "八王子", (x + 90, 480), 42, (64, 62, 60), "heavy", "mm", 140)
    for x in (662, 846):
        draw.rectangle((x, 140, x + 176, 292), fill=(186, 192, 184))
    draw.rectangle((660, 0, 1024, 136), fill=(84, 72, 60))
    made["v_harika"] = weathered(image, 825, rust=0.1, edge=0.3, specks=0.05, stain=0.12, fade=0.08)

    image, draw = blank((256, 512), (216, 208, 192))
    draw.rectangle((158, 10, 244, 426), fill=(196, 92, 78))
    column(draw, font, "生ビール", 201, 18, 420, 62, (224, 214, 200), "heavy")
    column(draw, font, "陣馬そば", 104, 26, 420, 92, INK, "ink")
    column(draw, font, "山上屋", 34, 190, 390, 50, INK, "ink")
    draw.polygon([(6, 466), (40, 438), (246, 438), (246, 494), (40, 494)], fill=(98, 108, 142))
    write(draw, font, "この先", (148, 466), 42, (206, 204, 200), "heavy", "mm", 150)
    draw.rectangle((2, 2, 253, 509), outline=(88, 66, 48), width=7)
    made["v_soba_tall"] = weathered(image, 826, rust=0.05, edge=0.35, specks=0.04, stain=0.2)

    image, draw = blank((256, 768), (236, 204, 20))
    column(draw, font, "高尾・陣馬", 176, 24, 560, 92, NAVY, "heavy")
    column(draw, font, "スタンプハイク", 66, 66, 570, 66, NAVY, "heavy")
    draw.rectangle((14, 596, 242, 690), fill=NAVY)
    write(draw, font, "開催中", (128, 643), 66, (236, 204, 20), "heavy", "mm", 190)
    write(draw, font, "バス", (128, 728), 32, NAVY, "heavy")
    made["v_flag"] = cloth(image, 827, 3)

    image, draw = blank((256, 1024), (224, 216, 206))
    column(draw, font, "三代目", 130, 40, 250, 54, (150, 74, 92), "ink")
    column(draw, font, "そば山上屋", 128, 280, 980, 118, (140, 50, 72), "ink")
    made["v_nobori"] = cloth(image, 828, 2)

    image, draw = blank((512, 160), (226, 226, 218))
    draw.polygon([(6, 80), (50, 4), (462, 4), (506, 80), (462, 156), (50, 156)], fill=(34, 84, 164))
    draw.polygon([(66, 80), (84, 20), (442, 20), (470, 80), (442, 140), (84, 140)], fill=(206, 208, 206))
    draw.polygon([(24, 80), (58, 20), (68, 20), (50, 80), (68, 140), (58, 140)], fill=(34, 84, 164))
    draw.regular_polygon((122, 80, 50), 6, rotation=30, fill=(34, 84, 164))
    write(draw, font, "521", (122, 80), 46, (214, 216, 214), "number")
    write(draw, font, "陣馬街道", (312, 58), 64, (34, 84, 164), "maru_m", "mm", 252, 0.06)
    write(draw, font, "Jinba-kaido Ave.", (312, 118), 34, (34, 84, 164), "number", "mm", 244)
    made["v_street"] = weathered(image, 829, rust=0.02, edge=0.2, specks=0.02)

    image, draw = blank((256, 384), (222, 222, 218))
    draw.rounded_rectangle((8, 8, 247, 375), 14, outline=(44, 108, 194), width=5)
    draw.ellipse((68, 22, 188, 142), fill=(206, 46, 44))
    draw.ellipse((84, 38, 172, 126), fill=(222, 222, 218))
    draw.line((94, 48, 162, 116), fill=(206, 46, 44), width=15)
    for text, y, high in (("公園・林業関係車両", 188, 22), ("を除く", 214, 22), ("4月 ～ 11月", 244, 24), ("日曜・休日の", 274, 24), ("9 － 11", 300, 24), ("この先700m", 348, 30)):
        write(draw, font, text, (128, y), high, (58, 116, 196), "maru_m", "mm", 200 if high != 22 or "公" in text else 80, 0.0 if "公" in text else 0.12)
    for y in (229, 259):
        draw.line((36, y, 220, y), fill=(44, 108, 194), width=2)
    made["v_ahead"] = weathered(image, 830, rust=0.02, edge=0.12, specks=0.01)

    image, draw = blank((256, 256), (222, 220, 210))
    draw.polygon([(4, 4), (252, 4), (128, 250)], fill=(204, 40, 44))
    write(draw, font, "止まれ", (128, 62), 48, (230, 226, 220), "road", "mm", 132)
    made["v_yield"] = weathered(image, 831, rust=0.04, edge=0.1, specks=0.02)

    image, draw = blank((256, 448), (66, 40, 32))
    for y, texts in ((0, ("明王峠・底沢峠", "3.0km　2.5km")), (112, ("和田峠・陣場山", "3.7km　4.4km"))):
        write(draw, font, texts[0], (128, y + 40), 30, (206, 196, 182), "goth_b", "mm", 232)
        write(draw, font, texts[1], (128, y + 80), 24, (206, 196, 182), "goth_b")
    column(draw, font, "陣馬高原下", 128, 236, 436, 30, (206, 196, 182), "goth_b")
    made["v_way"] = weathered(image, 832, rust=0, edge=0.1, specks=0.02)

    image, draw = blank((512, 64), (34, 152, 128))
    for text, x in (("カラー写真", 136), ("フィルム現像", 372)):
        draw.ellipse((x - 92, 14, x + 92, 50), fill=(126, 48, 50))
        write(draw, font, text, (x, 32), 26, (196, 188, 178), "heavy", "mm", 140)
    made["v_bench_teal"] = weathered(image, 833, rust=0, edge=0.1, specks=0.02)
    image, draw = blank((512, 64), (190, 34, 36))
    for x in (136, 372):
        write(draw, font, "のみもの", (x, 32), 34, (226, 214, 206), "heavy", "mm", 180)
    made["v_bench_red"] = weathered(image, 834, rust=0, edge=0.15, specks=0.02)

    image, draw = blank((128, 768), (166, 190, 198))
    column(draw, font, "昭和63年10月東京都", 64, 30, 738, 52, (36, 40, 44), "goth_m")
    made["v_built"] = weathered(image, 835, rust=0, edge=0.25, specks=0.02)

    image, draw = blank((256, 384), (222, 222, 214))
    draw.ellipse((20, 14, 108, 102), outline=(34, 96, 190), width=14)
    image.paste((222, 222, 214), (0, 0, 1, 1))
    made["v_paper"] = image
    return made


def posters(font):
    made = {}
    image, draw = blank((256, 320), (214, 212, 204))
    for box, colour in (((6, 6, 168, 104), (206, 52, 44)), ((174, 6, 250, 60), (40, 60, 140)), ((6, 108, 168, 196), (222, 220, 212)), ((174, 66, 250, 196), (196, 60, 64)), ((6, 200, 168, 300), (72, 134, 196)), ((174, 200, 250, 300), (60, 84, 150))):
        draw.rectangle(box, fill=colour)
    for x, y in ((40, 56), (212, 110), (122, 242), (212, 244)):
        draw.ellipse((x - 15, y - 20, x + 15, y + 14), fill=(176, 146, 124))
        draw.polygon([(x - 28, y + 44), (x - 12, y + 12), (x + 12, y + 12), (x + 28, y + 44)], fill=(44, 46, 56))
    lines(draw, font, 78, 162, (30, 55, 80), (228, 224, 216), ("交通安全", "運動", "実施中"), 14, "maru_b")
    lines(draw, font, 16, 160, (130, 154, 178), INK, ("飛び出し注意", "夜は反射材を", "つけましょう"), 14, "maru_b")
    made["v_poster"] = weathered(image, 841, rust=0, edge=0.15, specks=0)

    image, draw = blank((384, 512), (128, 196, 204))
    for k, (x, y, colour) in enumerate(((60, 90, (196, 120, 60)), (160, 50, (52, 46, 48)), (270, 50, (206, 198, 184)), (330, 120, (60, 96, 168)), (50, 190, (206, 120, 50)), (334, 210, (202, 190, 70)), (330, 300, (46, 42, 46)), (54, 290, (186, 190, 120)))):
        draw.ellipse((x - 30, y - 15, x + 26, y + 17), fill=colour)
        draw.ellipse((x + 12, y - 28, x + 38, y - 4), fill=colour)
        draw.polygon([(x - 26, y), (x - 58, y + 14), (x - 24, y + 12)], fill=colour)
    write(draw, font, "高尾・陣馬", (192, 190), 56, (214, 78, 106), "road", "mm", 210)
    write(draw, font, "スタンプハイク", (192, 260), 42, (214, 78, 106), "road", "mm", 220)
    for x, hair in ((140, (214, 120, 130)), (250, (92, 122, 190))):
        draw.ellipse((x - 46, 350, x + 46, 450), fill=hair)
        draw.ellipse((x - 34, 372, x + 34, 446), fill=(228, 198, 176))
        draw.chord((x - 54, 330, x + 54, 420), 180, 360, fill=(228, 214, 150))
    draw.rectangle((0, 462, 384, 512), fill=(60, 140, 110))
    lines(draw, font, 14, 370, (476, 497), (226, 230, 224), ("高尾山から陣馬山まで、歩いてスタンプを集めよう", "集めた方には記念品をさしあげます"), 10, "maru_b")
    made["v_stamp"] = weathered(image, 842, rust=0, edge=0.08, specks=0)

    def charted(size, back, paper, title, ink):
        image, draw = blank(size, back)
        w, h = size
        draw.rectangle((w * 0.03, h * 0.1, w * 0.97, h * 0.96), fill=(212, 214, 204))
        land = np.zeros((h, w))
        land += noise(850 + w, (h, w), 22)
        a = np.array(paper, float) * (1 + 0.09 * np.round(land * 2) / 2)[..., None]
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rectangle((w * 0.04, h * 0.14, w * 0.74, h * 0.95), fill=255)
        image.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (0, 0), mask)
        draw = ImageDraw.Draw(image)
        rng = np.random.default_rng(5)
        for _ in range(6):
            p = np.cumsum(rng.normal(0, w * 0.06, (10, 2)), 0) + [w * 0.38, h * 0.5]
            draw.line([tuple(np.clip(q, [w * 0.06, h * 0.17], [w * 0.72, h * 0.93])) for q in p], fill=(196, 122, 96), width=3)
        write(draw, font, title, (w * 0.42, h * 0.055), h * 0.075, ink, "heavy")
        for k in range(4):
            y = h * (0.15 + 0.2 * k)
            draw.rectangle((w * 0.77, y, w * 0.95, y + h * 0.1), fill=tuple(int(c) for c in rng.uniform(60, 150, 3)))
            lines(draw, font, w * 0.77, w * 0.95, (y + h * 0.145,), INK, (("登山道", "バス停", "トイレ", "お食事処")[k],), 11, "maru_b")
        return weathered(image, 851 + w, rust=0, edge=0.12, specks=0.02)

    made["v_map_black"] = charted((512, 448), (30, 30, 34), (164, 206, 168), "陣馬高原下周辺案内マップ", WHITE)
    made["v_map_wood"] = trail_map(font, (768, 448))
    return made


def trail_map(font, size):
    w, h = size
    image, draw = blank(size, (236, 236, 230))
    rng = np.random.default_rng(863)
    red, ink, grey = (176, 62, 52), (52, 52, 56), (104, 104, 104)

    def relief(box, seed, low, high, water):
        x0, y0, x1, y1 = (int(v) for v in box)
        field = noise(seed, (y1 - y0, x1 - x0), 30) + 0.5 * noise(seed + 1, (y1 - y0, x1 - x0), 9)
        bands = np.clip(np.round(field * 3) / 3, -1, 1)[..., None]
        colour = np.array(low, float) * (0.5 - bands / 2) + np.array(high, float) * (0.5 + bands / 2)
        colour[np.abs(field * 3 - np.round(field * 3)) > 0.45] *= 0.86
        colour[field < water] = (120, 186, 222)
        image.paste(Image.fromarray(np.clip(colour, 0, 255).astype(np.uint8)), (x0, y0))

    def wander(box, start, end, count, sway):
        x0, y0, x1, y1 = box
        t = np.linspace(0, 1, count)[:, None]
        path = np.array(start) * (1 - t) + np.array(end) * t + np.cumsum(rng.normal(0, sway, (count, 2)), 0) * np.sin(np.pi * t)
        return [(x0 + (x1 - x0) * x, y0 + (y1 - y0) * y) for x, y in np.clip(path, 0.04, 0.96)]

    def prose(x0, x1, y, count, step):
        for k in range(count):
            end = x1 if k < count - 1 else x0 + (x1 - x0) * rng.uniform(0.3, 0.8)
            x = x0
            while x < end - 3:
                run = rng.uniform(3, 9)
                draw.line((x, y, min(x + run, end), y), fill=grey, width=1)
                x += run + rng.uniform(1.5, 3)
            y += step
        return y

    middle = (w * 0.4, h * 0.6, w * 0.69, h * 0.95)
    side = (w * 0.72, h * 0.4, w * 0.97, h * 0.92)
    relief(middle, 861, (150, 214, 208), (206, 232, 168), -0.42)
    photo = (int(w * 0.13), int(h * 0.36), int(w * 0.26), int(h * 0.53))
    sky = np.linspace(0, 1, photo[3] - photo[1])[:, None, None] * np.array([40.0, 30, 10]) + np.array([96.0, 150, 214])
    image.paste(Image.fromarray(np.clip(np.broadcast_to(sky, (photo[3] - photo[1], photo[2] - photo[0], 3)), 0, 255).astype(np.uint8)), photo[:2])
    draw = ImageDraw.Draw(image)
    px0, py0, px1, py1 = photo
    draw.polygon(((px0, py1), (px0, py1 - 10), (px0 + (px1 - px0) * 0.35, py0 + 16), (px0 + (px1 - px0) * 0.5, py0 + 12), (px0 + (px1 - px0) * 0.65, py0 + 18), (px1, py1 - 14), (px1, py1)), fill=(70, 96, 150))
    draw.polygon(((px0 + (px1 - px0) * 0.35, py0 + 16), (px0 + (px1 - px0) * 0.5, py0 + 12), (px0 + (px1 - px0) * 0.65, py0 + 18), (px0 + (px1 - px0) * 0.5, py0 + 24)), fill=(236, 240, 246))
    draw.rectangle(side, fill=(246, 246, 240), outline=grey)
    for _ in range(9):
        draw.line(wander(side, rng.uniform(0.05, 0.95, 2), rng.uniform(0.05, 0.95, 2), 9, 0.03), fill=(196, 198, 196), width=1)
    draw.line(wander(side, (0.2, 0.9), (0.75, 0.08), 26, 0.03), fill=(214, 70, 60), width=2, joint="curve")
    for start, end in (((0.06, 0.3), (0.94, 0.7)), ((0.5, 0.06), (0.4, 0.94))):
        draw.line(wander(middle, start, end, 20, 0.025), fill=(214, 70, 60), width=2, joint="curve")
    draw.rectangle(middle, outline=(70, 110, 96), width=2)
    draw.ellipse((w * 0.115, h * 0.07, w * 0.115 + h * 0.085, h * 0.155), fill=(74, 142, 92))
    write(draw, font, "関東ふれあいの道", (w * 0.165, h * 0.115), h * 0.075, red, "heavy", "lm")
    write(draw, font, "富士見のみち", (w * 0.25, h * 0.225), h * 0.04, red, "maru_b")
    write(draw, font, "陣馬高原下 ◀ 14.7km ▶ 上川乗", (w * 0.25, h * 0.275), h * 0.028, ink, "maru_b")
    prose(w * 0.13, w * 0.27, h * 0.31, 2, h * 0.02)
    prose(w * 0.28, w * 0.38, h * 0.38, 6, h * 0.02)
    write(draw, font, "鳥のみち", (w * 0.25, h * 0.6), h * 0.04, red, "maru_b")
    write(draw, font, "高尾山口駅 ◀ 19.4km ▶ 陣馬高原下", (w * 0.255, h * 0.65), h * 0.026, ink, "maru_b")
    prose(w * 0.13, w * 0.38, h * 0.69, 3, h * 0.02)
    prose(w * 0.28, w * 0.38, h * 0.78, 7, h * 0.02)
    write(draw, font, "ごあんない", (w * 0.52, h * 0.2), h * 0.04, ink, "maru_b")
    prose(w * 0.4, w * 0.68, h * 0.25, 13, h * 0.021)
    write(draw, font, "富士見のみち・鳥のみちルート", (w * 0.545, h * 0.56), h * 0.034, red, "maru_b")
    prose(w * 0.72, w * 0.97, h * 0.1, 12, h * 0.021)
    write(draw, font, "環境省・東京都", (w * 0.88, h * 0.955), h * 0.036, ink, "maru_b")
    plank = np.array([150.0, 116, 78])
    edge = Image.new("RGB", size, tuple(int(c) for c in plank))
    grain_ = noise(865, (h, w), 5) * 10 + noise(866, (h, w), 60) * 14
    edge = Image.fromarray(np.clip(np.asarray(edge, float) + grain_[..., None], 0, 255).astype(np.uint8))
    edge.paste(image.crop((int(w * 0.1), int(h * 0.04), int(w * 0.985), int(h * 0.985))), (int(w * 0.1), int(h * 0.02)))
    note = Image.new("RGB", (int(w * 0.15), int(h * 0.38)), (232, 232, 214))
    pen = ImageDraw.Draw(note)
    pen.rectangle((2, 2, note.width - 3, int(note.height * 0.14)), fill=(246, 220, 80))
    for k in range(9):
        pen.line((6, note.height * (0.22 + 0.08 * k), note.width - 8, note.height * (0.22 + 0.08 * k)), fill=grey, width=1)
    edge.paste(note, (int(w * 0.005), int(h * 0.6)))
    return weathered(edge, 864, rust=0, edge=0.1, specks=0.02)


def machines(font):
    def goods(draw, box, rows, across, seed, back):
        rng = np.random.default_rng(seed)
        x0, y0, x1, y1 = box
        draw.rectangle(box, fill=back)
        high, wide = (y1 - y0) / rows, (x1 - x0) / across
        paints = ((36, 92, 188), (214, 120, 34), (112, 190, 220), (84, 154, 60), (170, 40, 44), (80, 50, 110), (206, 196, 170), (40, 34, 34))
        for r in range(rows):
            k = 0
            while k < across:
                colour = paints[rng.integers(len(paints))]
                for _ in range(int(rng.integers(2, 5))):
                    if k >= across:
                        break
                    x, y = x0 + wide * k, y0 + high * r
                    draw.rounded_rectangle((x + 2, y + high * 0.16, x + wide - 2, y + high * 0.74), 3, fill=colour)
                    draw.rectangle((x + wide * 0.36, y + high * 0.06, x + wide * 0.64, y + high * 0.17), fill=tuple(min(c + 50, 255) for c in colour))
                    draw.rectangle((x + 3, y + high * 0.36, x + wide - 3, y + high * 0.5), fill=tuple(min(c + 80, 255) for c in colour))
                    k += 1
            y = y0 + high * r + high * 0.78
            draw.rectangle((x0, y, x1, y + high * 0.07), fill=(60, 96, 160))
            draw.rounded_rectangle((x0, y + high * 0.07, x1, y + high * 0.2), 3, fill=(214, 214, 212))
            for j in range(across):
                draw.ellipse((x0 + wide * j + wide * 0.25, y + high * 0.1, x0 + wide * j + wide * 0.75, y + high * 0.17), fill=(90, 92, 94))

    image, draw = blank((512, 1024), (196, 24, 32))
    goods(draw, (20, 52, 404, 466), 3, 14, 3, (186, 214, 224))
    write(draw, font, "のみもの", (212, 28), 30, (230, 224, 220), "heavy", "mm", 150)
    draw.rectangle((430, 110, 474, 360), fill=(90, 170, 60))
    column(draw, font, "警察官立寄所", 452, 130, 350, 32, INK, "heavy")
    draw.pieslice((-80, 690, 592, 1100), 180, 360, fill=(222, 220, 218))
    draw.rectangle((0, 890, 512, 1004), fill=(222, 220, 218))
    draw.ellipse((146, 512, 300, 636), fill=(226, 222, 220))
    for y, text in ((548, "ナニナニ？"), (574, "夜の間に冷やして"), (598, "昼間は電気を使わない")):
        write(draw, font, text, (223, y), 18, RED, "print", "mm", 110)
    draw.ellipse((330, 590, 372, 632), fill=(228, 226, 224))
    draw.rounded_rectangle((322, 622, 384, 728), 20, fill=(228, 226, 224))
    draw.rectangle((378, 498, 434, 524), fill=(52, 58, 54))
    draw.ellipse((382, 534, 470, 622), outline=(230, 110, 116), width=8)
    draw.rectangle((106, 724, 370, 830), fill=(70, 66, 58))
    draw.rectangle((120, 748, 356, 806), fill=(128, 120, 100))
    draw.rectangle((108, 846, 226, 876), fill=(44, 152, 82))
    draw.rounded_rectangle((430, 780, 472, 842), 8, fill=(190, 30, 36))
    made = {"v_machine_red": weathered(image, 861, rust=0.02, edge=0.1, specks=0)}

    image, draw = blank((512, 1024), (222, 223, 224))
    write(draw, font, "陣馬そば 山上屋", (206, 60), 32, INK, "ink", "mm", 190)
    goods(draw, (70, 96, 350, 216), 1, 6, 7, (206, 210, 214))
    draw.rectangle((80, 226, 344, 266), fill=(30, 84, 170))
    write(draw, font, "ALCOHOL DRINK", (212, 246), 30, (230, 232, 234), "number", "mm", 236)
    goods(draw, (70, 280, 350, 500), 2, 6, 8, (206, 210, 214))
    write(draw, font, "陣馬そば", (150, 552), 50, INK, "ink", "mm", 130)
    write(draw, font, "山上屋", (150, 604), 50, INK, "ink", "mm", 120)
    draw.rectangle((96, 660, 350, 790), fill=(52, 50, 50))
    draw.ellipse((106, 680, 206, 780), fill=(222, 222, 220))
    write(draw, font, "酒", (156, 730), 76, INK, "heavy")
    write(draw, font, "20", (280, 712), 46, (226, 226, 224), "number")
    draw.rectangle((100, 820, 380, 910), fill=(74, 72, 68))
    for y in (130, 190, 260, 330, 400):
        draw.rectangle((400, y, 452, y + 40), fill=(46, 46, 48))
    made["v_machine_white"] = weathered(image, 862, rust=0.02, edge=0.12, specks=0)

    image, draw = blank((128, 512), (204, 204, 196))
    draw.rectangle((6, 6, 122, 60), fill=(222, 164, 30))
    write(draw, font, "バスのりば", (64, 33), 26, INK, "heavy", "mm", 104)
    draw.rectangle((6, 64, 122, 104), fill=(34, 84, 164))
    write(draw, font, "路線バス", (64, 84), 24, WHITE, "heavy", "mm", 104)
    draw.rectangle((6, 108, 122, 200), fill=(226, 172, 30))
    write(draw, font, "陣馬高原下", (64, 154), 34, INK, "heavy", "mm", 108)
    draw.rectangle((6, 210, 122, 450), fill=(220, 220, 214))
    for y in range(224, 440, 12):
        for x in range(14, 114, 12):
            draw.rectangle((x, y, x + 7, y + 4), fill=(120, 122, 126))
    made["v_stop"] = weathered(image, 863, rust=0.05, edge=0.2, specks=0.02)
    return made


def painted(font):
    mask = Image.new("L", (256, 768), 0)
    for k, text in enumerate("止まれ"):
        fitted(mask, font, text, (24, 20 + 250 * k, 232, 246 + 250 * k), 255, "road")
    worn = step(noise(871, (768, 256), 2.2) + noise(872, (768, 256), 14), -1.7, -0.6)
    alpha = Image.fromarray((np.asarray(mask, float) * worn).astype(np.uint8))
    image = Image.new("RGBA", (256, 768), (196, 196, 190, 0))
    image.putalpha(alpha)
    return image.resize((256, 512), Image.Resampling.LANCZOS)


def pictures(font):
    made = {**curtains(font), "v_guide": guide(font), **notices(font), **boards(font), **posters(font), **machines(font)}
    del made["v_paper"]
    return made
