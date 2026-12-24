import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from . import shopfronts
from .walls import grain, picture, rusted

N = 512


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


def zinc(colour, seed):
    flake = np.kron(np.random.default_rng(seed).uniform(0.9, 1.08, (N // 8, N // 8)), np.ones((8, 8)))
    return grain(seed, (N, N), colour, 3, 0.04) * flake[..., None] * grain(seed + 2, (N, N), (1, 1, 1), (60, 3), 0.05)


def stripes(first, second, count, seed):
    band = (np.arange(N) * count // N % 2)[None, :, None]
    a = np.where(band, np.array(second, float), np.array(first, float)) * np.clip(grain(seed, (N, N), (1, 1, 1), (40, 6), 0.08), 0.75, 1.2)
    return rusted(a, seed + 7, 0.12)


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


def pictures(font):
    made = {
        "v_black": planks((40, 33, 29), 14, 401),
        "v_oldwood": planks((92, 76, 62), 12, 402, level=True),
        "v_oldwood_up": planks((78, 64, 53), 14, 403),
        "v_darkwood": planks((54, 43, 36), 12, 404),
        "v_orange": planks((158, 88, 44), 14, 405, level=True, wear=0.07),
        "v_cabin": planks((112, 66, 42), 14, 406, level=True, wear=0.07),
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
        "v_shed": ribs((62, 68, 72), 14, 420),
        "v_kawara": tiles((46, 49, 51), 430),
        "v_kawara_blue": tiles((48, 58, 70), 431),
        "v_brownwood": planks((64, 45, 38), 14, 435, wear=0.09),
        "v_redsiding": planks((112, 70, 56), 18, 437, level=True, wear=0.08),
        "v_rain_dark": planks((72, 62, 54), 8, 439, wear=0.08),
        "v_plastic": ribs((150, 146, 124), 22, 433, 0.12),
        "v_kawara_brown": tiles((56, 46, 38), 432),
        "v_kawara_grey": tiles((70, 73, 69), 434),
        "v_tin_red": seams((94, 32, 29), 6, 436, 0.3),
        "v_tin_pink": seams((112, 70, 66), 6, 438),
        "v_tin_grey": seams((104, 108, 110), 8, 440, 0.15),
        "v_tin_white": ribs((146, 147, 142), 12, 442, 0.15),
        "v_tin_brown": ribs((88, 72, 56), 14, 444, 0.9),
        "v_duct": zinc((150, 156, 158), 510),
        "v_tin_dark": seams((66, 68, 70), 8, 446),
        "v_tin_blue": seams((92, 120, 146), 8, 448),
        "v_tin_navy": seams((46, 68, 104), 8, 450),
        "v_tin_moss": seams((112, 118, 86), 8, 446, 0.15),
        "v_tin_sky": seams((122, 172, 184), 8, 452),
        "v_eaves": planks((70, 54, 42), 10, 454),
        "v_shutter": ribs((158, 158, 150), 26, 456, depth=0.16).transpose(1, 0, 2),
        "v_shutter_dark": ribs((58, 52, 48), 26, 458, depth=0.16).transpose(1, 0, 2),
        "v_rain_doors": planks((94, 88, 80), 8, 460, wear=0.06),
        "v_panels": planks((168, 158, 124), 4, 462, wear=0.04),
        "v_sheet": grain(464, (N, N), (112, 120, 122), (40, 8), 0.06),
        "v_hole": grain(466, (64, 64), (20, 19, 18), 5, 0.1),
        "v_redpave": grain(468, (N, N), (88, 47, 42), 2, 0.14),
        "v_line": rusted(grain(470, (N, N), (164, 164, 157), 2, 0.12), 471, 0.2),
        "v_stone": boulders((142, 134, 116), 474),
        "v_boulder": boulders((126, 124, 114), 476),
        "v_stone_dark": boulders((64, 68, 54), 475),
        "v_shutter_black": ribs((50, 54, 58), 30, 480, depth=0.2).transpose(1, 0, 2),
        "v_shutter_cream": ribs((166, 158, 140), 34, 482, depth=0.2).transpose(1, 0, 2),
        "v_portwood": planks((150, 104, 62), 14, 484, wear=0.1),
        "v_redwood": planks((72, 40, 34), 8, 486, wear=0.07),
        "v_tin_peach": ribs((164, 126, 98), 24, 488, 0.35, 0.16),
        "v_awning": stripes((62, 138, 142), (198, 202, 192), 8, 490),
        "v_bridge": rusted(grain(492, (N, N), (150, 178, 178), (30, 8), 0.06), 493, 0.16),
        "v_redbox": grain(494, (64, 64), (146, 62, 62), 6, 0.06),
        "v_green": rusted(grain(496, (N, N), (126, 150, 104), (40, 10), 0.12), 497, 0.15),
        "v_shingle": tiles((62, 60, 42), 498, 10, 12),
        "v_siding": planks((174, 126, 78), 16, 500, level=True, wear=0.05),
        "v_gatebar": rusted(grain(502, (N, N), (150, 150, 140), (30, 8), 0.07), 503, 0.35),
        "v_mast": grain(504, (N, N), (92, 98, 102), (40, 10), 0.05),
        "v_orangecloth": grain(506, (N, N), (196, 76, 34), (30, 8), 0.12),
        "v_red": Image.new("RGB", (16, 16), (176, 38, 34)),
    }
    glass = {
        "v_glass_wood": panes(4, 3, (62, 46, 36), seed=1),
        "v_glass_low": panes(4, 4, (58, 44, 34), (118, 116, 106), solid=1, seed=2),
        "v_glass_red": panes(6, 2, (92, 56, 46), (92, 96, 92), seed=3),
        "v_glass_alu": panes(2, 1, (150, 150, 144), seed=4),
        "v_door": panes(1, 2, (72, 60, 50), solid=1, panel=(98, 90, 78), seed=5),
        "v_lattice": picture(planks((150, 88, 46), 10, 472) * np.where((np.arange(N) * 20 // N) % 2, 0.35, 1.0)[None, :, None]),
    }
    made = {k: v if isinstance(v, Image.Image) else picture(v) for k, v in made.items()}
    return {k: squared(v) for k, v in {**made, **glass, **shopfronts.pictures(font)}.items()}
