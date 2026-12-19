import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from .walls import aged, centred, grain, picture, rusted

N = 512
INK, WHITE, RED = (34, 32, 30), (226, 224, 214), (186, 34, 36)


def squared(image):
    size = tuple(2 ** int(np.ceil(np.log2(n))) for n in image.size)
    return image if size == image.size else image.resize(size, Image.LANCZOS)


def ribs(colour, count, seed, rust=0.0, depth=0.22):
    wave = 1 - depth * 0.5 + depth * np.sin(np.arange(N) / N * 2 * np.pi * count)
    a = grain(seed, (N, N), colour, (40, 3), 0.07) * wave[None, :, None]
    return rusted(a, seed + 7, rust) if rust else a


def seams(colour, count, seed, rust=0.0):
    a = grain(seed, (N, N), colour, (40, 5), 0.06)
    step = N // count
    for k in range(count):
        a[:, k * step : k * step + 4] *= 1.25
        a[:, k * step + 4 : k * step + 9] *= 0.6
    return rusted(a, seed + 7, rust) if rust else a


def tiles(colour, seed, across=8, down=8):
    y, x = np.mgrid[0:N, 0:N] / N
    u, v = (x * across) % 1, (y * down) % 1
    shade = (0.72 + 0.36 * np.sin(np.pi * u) ** 0.7) * (1.05 - 0.45 * np.exp(-v / 0.06))
    each = np.random.default_rng(seed).uniform(0.86, 1.1, (down, across))
    shade *= each[(y * down).astype(int) % down, (x * across).astype(int) % across]
    return grain(seed, (N, N), colour, 5, 0.07) * shade[..., None]


def boulders(colour, seed, across=7):
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(across), np.arange(across)), -1).reshape(-1, 2) + rng.uniform(0.12, 0.88, (across**2, 2))
    spots = np.concatenate([grid + [i * across, j * across] for i in (-1, 0, 1) for j in (-1, 0, 1)]) / across
    y, x = np.mgrid[0:N, 0:N] / N
    d, i = cKDTree(spots * [1.0, 1.15]).query(np.c_[x.ravel(), y.ravel() * 1.15], k=2)
    joint = np.clip((d[:, 1] - d[:, 0]) * across / 0.22, 0, 1).reshape(N, N)
    each = rng.uniform(0.72, 1.14, across**2)[i[:, 0] % across**2].reshape(N, N)
    warm = rng.uniform(-0.05, 0.06, across**2)[i[:, 0] % across**2].reshape(N, N)
    lit = 0.22 + 0.78 * joint**0.6 * (1.04 - 0.1 * np.clip((y * across) % 1, 0, 1))
    a = grain(seed, (N, N), colour, 4, 0.1) * (lit * each)[..., None]
    return a * np.stack([1 + warm, np.ones((N, N)), 1 - warm], -1)


def planks(colour, count, seed, level=False, wear=0.12):
    a = grain(seed, (N, N), colour, (60, 2), wear)
    each = np.random.default_rng(seed).uniform(0.8, 1.16, count)
    a *= each[np.arange(N) * count // N][None, :, None]
    step = N / count
    for k in range(count):
        a[:, int(k * step) : int(k * step) + 4] *= 0.4
    runs = np.clip(grain(seed + 3, (N, N), (1, 1, 1), (40, 40) if level else (50, 4), 0.1 if level else 0.2), 0.5, 1.2)
    a = a * runs
    return a.transpose(1, 0, 2) if level else a


def panes(across, down, frame, glass=(52, 52, 47), solid=0, panel=(96, 84, 66), seed=0):
    image = picture(grain(seed + 300, (N, N), glass, 30, 0.12))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    w, h = N / across, N / down
    for i in range(across):
        for j in range(down):
            box = (i * w, j * h, (i + 1) * w, (j + 1) * h)
            if j >= down - solid:
                draw.rectangle(box, fill=panel)
            elif rng.random() < 0.3:
                draw.rectangle(box, fill=tuple(int(c * rng.uniform(1.15, 1.7)) for c in glass))
            else:
                draw.polygon([(box[0] + w * 0.2, box[3]), (box[0] + w * 0.7, box[1]), (box[0] + w * 0.9, box[1]), (box[0] + w * 0.4, box[3])], fill=tuple(int(c * 1.25) for c in glass))
    for i in range(across + 1):
        draw.rectangle((i * w - 9, 0, i * w + 9, N), fill=frame)
    for j in range(down + 1):
        draw.rectangle((0, j * h - 6, N, j * h + 6), fill=frame)
    return picture(np.asarray(image, float) * np.clip(grain(seed + 5, (N, N), (1, 1, 1), (40, 6), 0.1), 0.7, 1.1))


def lettering(font):
    def canvas(size, back):
        image = Image.new("RGB", size, back)
        return image, ImageDraw.Draw(image)

    def size(n):
        return ImageFont.truetype(font, n)

    def across(parts, dims, back, edge=None):
        image, draw = canvas(dims, back)
        for text, at, high, ink in parts:
            draw.text(at, text, font=size(high), fill=ink, anchor="mm")
        if edge:
            draw.rectangle((4, 4, dims[0] - 5, dims[1] - 5), outline=edge, width=6)
        return image

    def down(columns, dims, back, edge=None):
        image, draw = canvas(dims, back)
        for text, x, top, high, ink in columns:
            for k, letter in enumerate(text):
                centred(draw, (x - high / 2, top + k * high * 1.08, x + high / 2, top + (k + 1) * high * 1.08), letter, size(high), ink)
        if edge:
            draw.rectangle((3, 3, dims[0] - 4, dims[1] - 4), outline=edge, width=5)
        return image

    def curtain(parts):
        image = across(parts, (1024, 256), (214, 208, 192))
        draw = ImageDraw.Draw(image)
        for k in range(1, 8):
            draw.line((k * 128, 40, k * 128, 256), fill=(150, 144, 130), width=3)
        a = np.asarray(image, float) * (0.93 + 0.07 * np.sin(np.arange(1024) / 1024 * 2 * np.pi * 16))[None, :, None]
        return picture(a)

    guide, draw = canvas((512, 512), (24, 84, 170))
    draw.rectangle((8, 8, 503, 503), outline=WHITE, width=6)
    for text, x in (("上野原", 130), ("和田峠", 378)):
        draw.text((x, 76), text, font=size(70), fill=WHITE, anchor="mm")
    for text, x in (("Uenohara", 130), ("Wada Pass", 378)):
        draw.text((x, 142), text, font=size(42), fill=WHITE, anchor="mm")
    draw.line([(205, 490), (205, 410), (270, 290), (360, 232)], fill=WHITE, width=40, joint="curve")
    draw.line([(205, 410), (130, 335)], fill=WHITE, width=30)
    draw.polygon([(412, 196), (330, 206), (376, 270)], fill=WHITE)
    draw.line([(60, 262), (116, 322)], fill=RED, width=20)
    draw.line([(116, 262), (60, 322)], fill=RED, width=20)
    draw.regular_polygon((268, 284, 46), 6, fill=(24, 84, 170), outline=WHITE)
    draw.text((268, 284), "521", font=size(40), fill=WHITE, anchor="mm")

    def map_board(back, paper):
        image, draw = canvas((512, 384), back)
        draw.rectangle((24, 40, 488, 360), fill=(206, 208, 196))
        draw.polygon([(50, 70), (330, 60), (350, 200), (290, 330), (70, 340)], fill=paper)
        rng = np.random.default_rng(4)
        for _ in range(5):
            p = np.cumsum(rng.normal(0, 26, (9, 2)), 0) + [200, 200]
            draw.line([tuple(np.clip(q, 70, 320)) for q in p], fill=(150, 100, 60), width=4)
        for y in range(80, 340, 18):
            draw.line((372, y, 372 + rng.integers(50, 100), y), fill=(90, 90, 88), width=5)
        return image

    def machine(face, low):
        image, draw = canvas((256, 480), face)
        draw.rectangle((18, 24, 206, 250), fill=(196, 214, 222))
        rng = np.random.default_rng(int(sum(face)))
        for row in range(3):
            for k in range(9):
                colour = [(180, 40, 40), (60, 120, 60), (40, 80, 160), (200, 160, 60), (110, 60, 40), (60, 150, 180)][rng.integers(6)]
                draw.rectangle((24 + 20 * k, 38 + 72 * row, 38 + 20 * k, 82 + 72 * row), fill=colour)
        draw.rectangle((8, 270, 248, 470), fill=low)
        draw.rectangle((40, 380, 200, 430), fill=(40, 40, 42))
        draw.rectangle((214, 60, 244, 200), fill=(60, 60, 62))
        return image

    stop, draw = canvas((128, 512), (186, 184, 172))
    draw.rectangle((10, 8, 118, 40), fill=(40, 90, 170))
    draw.rectangle((10, 44, 118, 170), fill=(222, 178, 40))
    draw.text((64, 78), "陣馬高原", font=size(24), fill=INK, anchor="mm")
    draw.text((64, 118), "下", font=size(34), fill=INK, anchor="mm")
    for y in range(190, 500, 14):
        draw.line((18, y, 110, y), fill=(120, 120, 116), width=3)
    wc, draw = canvas((256, 160), (40, 70, 140))
    for x, colour in ((70, WHITE), (186, (226, 120, 130))):
        draw.ellipse((x - 16, 18, x + 16, 50), fill=colour)
        draw.rectangle((x - 24, 56, x + 24, 140), fill=colour)
    made = {
        "v_noren_soba": curtain([("陣", (200, 130), 130, INK), ("馬", (370, 130), 130, INK), ("そ", (540, 130), 120, INK), ("ば", (700, 130), 120, INK)]),
        "v_noren_shop": curtain([("三代目", (330, 130), 110, INK), ("山下屋", (690, 130), 120, INK)]),
        "v_sign_shop": across([("陣馬そば", (200, 130), 72, INK), ("山下屋", (680, 128), 176, INK)], (1024, 256), WHITE, (90, 88, 82)),
        "v_sign_inn": across([("陣", (330, 128), 170, INK), ("馬", (540, 128), 170, INK), ("亭", (750, 128), 170, INK)], (1024, 256), (196, 150, 58), (120, 116, 104)),
        "v_guide": guide,
        "v_warning": down([("この先大型車通行不能", 176, 20, 44, RED), ("警告", 66, 24, 60, RED), ("東京都", 66, 340, 44, INK)], (240, 512), WHITE),
        "v_nopark": across([("バス折返し場につき", (256, 48), 42, INK), ("駐停車禁止", (256, 150), 92, RED), ("西東京バス", (360, 252), 38, INK)], (512, 300), (206, 176, 92), (110, 104, 88)),
        "v_map_black": map_board((26, 26, 28), (150, 186, 140)),
        "v_map_wood": map_board((150, 92, 52), (170, 196, 160)),
        "v_flag": down([("高尾・陣馬", 60, 20, 70, INK), ("スタンプハイク", 150, 40, 58, INK)], (200, 512), (226, 200, 30)),
        "v_street": across([("521", (70, 64), 50, WHITE), ("陣馬街道", (310, 50), 72, WHITE), ("Jinba-kaido Ave.", (310, 104), 34, WHITE)], (512, 128), (24, 84, 170), WHITE),
        "v_soba_tall": down([("陣馬そば", 130, 20, 96, INK), ("山下屋", 46, 250, 58, INK)], (256, 512), (216, 206, 184), (170, 70, 50)),
        "v_machine_red": machine((184, 24, 30), (206, 60, 62)),
        "v_machine_white": machine((214, 214, 210), (222, 222, 218)),
        "v_stop": stop,
        "v_wc": wc,
        "v_paper": across([("おしらせ", (128, 40), 44, INK)], (256, 320), (206, 200, 180)),
    }
    return {k: aged(v, 200 + 3 * i) if v.size[0] == v.size[1] else picture(np.asarray(v, float) * 0.88) for i, (k, v) in enumerate(made.items())}


def pictures(font):
    made = {
        "v_black": planks((40, 33, 29), 14, 401),
        "v_oldwood": planks((92, 76, 62), 12, 402, level=True),
        "v_oldwood_up": planks((78, 64, 53), 14, 403),
        "v_darkwood": planks((54, 43, 36), 12, 404),
        "v_orange": planks((158, 88, 44), 14, 405, level=True, wear=0.07),
        "v_cabin": planks((88, 44, 30), 14, 406, level=True, wear=0.07),
        "v_newwood": planks((156, 102, 60), 12, 407, wear=0.08),
        "v_ply": planks((138, 92, 56), 4, 408, wear=0.1),
        "v_plyold": planks((124, 108, 86), 4, 409, wear=0.12),
        "v_cream": rusted(grain(410, (N, N), (176, 162, 132), (40, 14), 0.07), 411, 0.22),
        "v_stucco": rusted(grain(412, (N, N), (152, 144, 126), (50, 10), 0.08), 413, 0.18),
        "v_whitewall": grain(414, (N, N), (186, 184, 174), (50, 8), 0.05),
        "v_base": grain(416, (N, N), (134, 132, 124), (50, 6), 0.08),
        "v_slab": grain(418, (N, N), (138, 134, 122), (8, 8), 0.09),
        "v_gravel": grain(476, (N, N), (112, 110, 104), 1.4, 0.16),
        "v_asphalt": grain(478, (N, N), (98, 97, 94), (18, 18), 0.05),
        "v_shed": ribs((82, 88, 90), 14, 420),
        "v_kawara": tiles((46, 49, 51), 430),
        "v_kawara_brown": tiles((56, 46, 38), 432),
        "v_kawara_grey": tiles((70, 73, 69), 434),
        "v_tin_red": seams((94, 32, 29), 6, 436, 0.3),
        "v_tin_pink": seams((112, 70, 66), 6, 438),
        "v_tin_grey": seams((104, 108, 110), 8, 440, 0.15),
        "v_tin_white": ribs((146, 147, 142), 12, 442, 0.15),
        "v_tin_brown": ribs((88, 72, 56), 14, 444, 0.9),
        "v_tin_dark": seams((66, 68, 70), 8, 446),
        "v_tin_blue": seams((92, 120, 146), 8, 448),
        "v_tin_navy": seams((46, 68, 104), 8, 450),
        "v_tin_sky": seams((122, 172, 184), 8, 452),
        "v_eaves": planks((70, 54, 42), 10, 454),
        "v_shutter": ribs((158, 158, 150), 26, 456, depth=0.16).transpose(1, 0, 2),
        "v_shutter_dark": ribs((58, 52, 48), 26, 458, depth=0.16).transpose(1, 0, 2),
        "v_rain_doors": planks((94, 88, 80), 8, 460, wear=0.06),
        "v_panels": planks((168, 158, 124), 4, 462, wear=0.04),
        "v_sheet": grain(464, (N, N), (112, 120, 122), (40, 8), 0.06),
        "v_hole": grain(466, (64, 64), (20, 19, 18), 5, 0.1),
        "v_redpave": grain(468, (N, N), (128, 84, 74), 2, 0.14),
        "v_line": rusted(grain(470, (N, N), (164, 164, 157), 2, 0.12), 471, 0.2),
        "v_stone": boulders((142, 134, 116), 474),
        "v_red": Image.new("RGB", (16, 16), (176, 38, 34)),
    }
    glass = {
        "v_glass_wood": panes(4, 3, (62, 46, 36), seed=1),
        "v_glass_low": panes(4, 4, (58, 44, 34), solid=1, seed=2),
        "v_glass_red": panes(6, 2, (92, 56, 46), (92, 96, 92), seed=3),
        "v_glass_alu": panes(2, 1, (150, 150, 144), seed=4),
        "v_door": panes(1, 2, (72, 60, 50), solid=1, panel=(98, 90, 78), seed=5),
        "v_lattice": picture(planks((150, 88, 46), 10, 472) * np.where((np.arange(N) * 20 // N) % 2, 0.35, 1.0)[None, :, None]),
    }
    made = {k: v if isinstance(v, Image.Image) else picture(v) for k, v in made.items()}
    return {k: squared(v) for k, v in {**made, **glass, **lettering(font)}.items()}
