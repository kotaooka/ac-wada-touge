from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import hardware, seat
from .corner import card, cone, merged, rested
from .facades import planks, ribs, squared
from .landmarks import box, quad, stand
from .lettering import noise, smooth, step, weathered, write
from .mesh import to_track
from .scenery import join, tube
from .shopfronts import INK, RED, blank, column
from .street import line, pipe, strip, towards
from .village import CORNER, UP, Ground, building, collect, flat, floor, outline, wall
from .walls import blotch, grain, grimed, mossed, picture

TOWER = (-219.7, 137.0)
TOWER_YARD = ((-222.6, 134.0), (-217.2, 133.4), (-216.2, 139.2), (-221.6, 140.2))
WHITE_HOUSE = {"a": (-88.9, 110.6), "b": (-79.4, 106.2), "deep": 7.2, "high": (5.3, 6.9), "out": 0.45, "walls": "v_whitewall", "roof": "v_tin_brown",
               "holes": (("end_b", 2.3, 1.9, 3.3, 1.3, "v_glass_alu"), ("front", 4.4, 2.4, 3.3, 1.3, "v_glass_alu"), ("front", 1.2, 0.9, 1.2, 0.8, "v_glass_alu"), ("front", 5.0, 1.0, 0.1, 2.0, "v_door"))}
WHITE_PENT = {"a": (-89.2, 110.0), "b": (-79.2, 105.4), "deep": 1.3, "high": (2.6, 2.9), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"}
GARAGE = (3355.0, 3360.6, 0.45)
SHUTTERS = ((0.22, 2.42), (2.86, 2.42))
SHEDS = ((3260.4, 3264.6, 0.3), (3264.9, 3269.1, 0.25), (3269.4, 3273.4, 0.2))
CAMERA = (3229.0, 2.3)
POCKET = (2833.4, 2841.3, 5.4)
TAN_HOUSE = {"a": (-60.9, 97.4), "b": (-52.0, 93.6), "deep": 7.0, "high": (2.9, 4.5), "out": 0.6, "walls": "v_siding", "roof": "v_tin_brown",
             "holes": (("end_a", 0.6, 3.2, 0.15, 1.95, "v_glass_alu"), ("end_a", 4.4, 0.9, 1.1, 0.9, "v_glass_alu"), ("front", 0.9, 2.0, 0.15, 2.0, "v_glass_wood"), ("front", 6.4, 1.2, 0.9, 1.0, "v_glass_alu"))}
TAN_UPPER = {"a": (-59.2, 98.6), "b": (-52.7, 95.8), "deep": 5.2, "high": (5.5, 6.9), "out": 0.55, "walls": "v_siding", "roof": "v_tin_brown",
             "holes": (("end_a", 1.3, 1.6, 3.9, 1.1, "v_glass_alu"), ("front", 2.4, 2.8, 3.3, 1.8, "v_glass_alu"))}
TAN_PORCH = {"a": (-56.2, 93.9), "b": (-53.6, 92.8), "deep": 2.0, "high": (2.45, 3.1), "walls": None, "roof": "v_tin_blue"}


def bubbles(draw, x, y, wide, high, count, fill, edge, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 60)
    for k in range(count):
        cx = x + wide * (k + 0.5) / count
        r = 1 + 0.16 * np.sin(2 * t + rng.uniform(0, 6)) + 0.1 * np.sin(3 * t + rng.uniform(0, 6))
        w, h = wide / count * 0.64, high * rng.uniform(0.42, 0.52)
        shape = list(zip(cx + w * r * np.cos(t), y + h * r * np.sin(t)))
        draw.polygon(shape, fill=fill)
        draw.line(shape, fill=edge, width=6, joint="curve")
        draw.ellipse((cx - w * 0.3, y - h * 0.3, cx + w * 0.16, y + h * 0.1), outline=edge, width=5)
        draw.line([(cx - w * 0.3, y + h * 0.45), (cx + w * 0.4, y + h * 0.3)], fill=edge, width=5)


def scrawl(draw, x, y, wide, high, strokes, ink, width, seed):
    rng = np.random.default_rng(seed)
    for k in range(strokes):
        cx = x + wide * (k + 0.5) / strokes
        p = np.array([cx, y]) + rng.uniform(-1, 1, (6, 2)) * [wide / strokes * 0.6, high * 0.5]
        s = np.linspace(0, 5, 30)
        smooth = np.c_[np.interp(s, range(6), p[:, 0]), np.interp(s, range(6), p[:, 1])]
        draw.line([tuple(q) for q in smooth], fill=ink, width=width, joint="curve")


def hoarding(size=(4096, 256), seed=701):
    wide, high = size
    art = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(art)
    for k, y in enumerate((96, 150)):
        scrawl(draw, 330, y, 620, 60, 16, (196, 208, 196, 210), 9, 3 + k)
    scrawl(draw, 1000, 128, 420, 140, 6, (34, 36, 34, 220), 6, 8)
    scrawl(draw, 1560, 90, 260, 80, 4, (40, 42, 38, 170), 5, 9)
    bubbles(draw, 2330, 130, 250, 190, 3, (214, 166, 30, 235), (38, 34, 24, 240), 11)
    bubbles(draw, 2630, 134, 560, 230, 4, (168, 182, 200, 235), (36, 44, 60, 240), 12)
    scrawl(draw, 3360, 130, 520, 120, 7, (32, 34, 34, 210), 5, 14)
    base = grain(seed, (high, wide), (112, 114, 98), (34, 5), 0.09)
    x, y = np.arange(wide), np.arange(high)
    rib = 1 + 0.2 * np.sin(x / 10.5 * 2 * np.pi)
    a = np.asarray(art, float)
    k = a[..., 3:] / 255 * (0.82 + 0.1 * noise(seed + 1, (high, wide), 2)[..., None])
    base = base * (1 - k) + a[..., :3] * k
    rust = step(noise(seed + 2, (high, wide), (30, 60)) + 0.8 * noise(seed + 3, (high, wide), (14, 4)) + 1.2 * np.exp(-y / 16)[:, None] + 2.4 * np.exp(-x / 90)[None], 1.5, 3.0)[..., None] * 0.75
    base = base * (1 - rust) + np.array([116, 72, 42]) * rust
    moss = (np.clip((y / high - 0.66) / 0.34, 0, 1)[:, None] * step(noise(seed + 4, (high, wide), (12, 30)), -1.4, 0.9))[..., None] * 0.6
    base = base * (1 - moss) + np.array([66, 76, 42]) * moss
    for at in (430, 1500, 2280, 3250):
        base[:, at : at + 4] *= 0.5
    for at, level, w, h in ((1880, 90, 16, 24), (3235, 170, 22, 90)):
        base[level : level + h, at : at + w] = 16
    return picture(base * rib[None, :, None])


def gates(font):
    made = {}
    for name, extra in (("sign_closed", True), ("sign_closed_small", False)):
        image, draw = blank((256, 768) if extra else (256, 1024), (216, 214, 204))
        w, h = image.size
        draw.rectangle((4, 4, w - 5, h - 5), outline=(44, 96, 160), width=8)
        draw.rectangle((20, 20, w - 21, h - 21), outline=RED, width=6)
        draw.ellipse((74, 44, 182, 152), outline=RED, width=15)
        draw.line((94, 66, 162, 132), fill=RED, width=15)
        if extra:
            column(draw, font, "豪雨・豪雪・地震時は", 184, 176, 650, 52, RED)
            column(draw, font, "車両通行止", 86, 240, 650, 82, RED)
        else:
            column(draw, font, "車両通行止", 128, 220, 830, 108, RED)
        write(draw, font, "東京都", (128, h - 66), 44, INK, "heavy", "mm", 150)
        made[name] = weathered(image, 710 + extra, rust=0.05, edge=0.4, specks=0.06, stain=0.15, fade=0.06)

    image, draw = blank((384, 1024), (206, 202, 186))
    for text, x in (("注", 110), ("意", 276)):
        write(draw, font, text, (x, 96), 104, (196, 52, 50), "maru_h")
    for text, x, stop in (("上野原方面へは幅員が", 306, 950), ("狭く２ｔ車以上の通行", 222, 950), ("が困難です", 138, 570)):
        column(draw, font, text, x, 190, stop, 70, (48, 50, 52), "maru_m")
    column(draw, font, "警視庁 高尾警察署", 78, 370, 950, 38, (60, 80, 136), "maru_m")
    column(draw, font, "東京都 南多摩西部建設事務所", 34, 340, 960, 34, (60, 80, 136), "maru_m")
    draw.rectangle((4, 4, 379, 1019), outline=(150, 104, 54), width=14)
    made["sign_narrow"] = weathered(image, 712, rust=0.1, edge=0.4, specks=0.04, stain=0.15)

    image, draw = blank((256, 1024), (222, 222, 218))
    draw.rectangle((0, 0, 255, 1023), outline=(40, 104, 172), width=26)
    write(draw, font, "お知らせ", (128, 92), 50, RED, "heavy", "mm", 190)
    column(draw, font, "和田峠から先", 140, 140, 590, 80, INK, "heavy")
    column(draw, font, "通行止", 150, 600, 960, 130, RED, "heavy")
    column(draw, font, "東京都南多摩西部建設事務所", 60, 440, 960, 34, INK, "print")
    draw.rectangle((196, 180, 224, 560), fill=(206, 206, 206))
    made["sign_notice"] = weathered(image, 713, rust=0.03, edge=0.15, specks=0.02)

    image, draw = blank((256, 768), (230, 150, 34))
    draw.rectangle((5, 5, 250, 762), outline=(214, 220, 80), width=14)
    column(draw, font, "不法投棄", 192, 40, 290, 56, INK, "heavy")
    column(draw, font, "パトロール重点地区", 92, 60, 620, 76, RED, "heavy", 70)
    write(draw, font, "八王子市", (128, 672), 34, INK, "heavy")
    write(draw, font, "高尾警察署", (128, 718), 34, INK, "heavy", "mm", 190)
    made["sign_patrol"] = weathered(image, 714, rust=0.05, edge=0.3, specks=0.03, stain=0.1)

    image, draw = blank((256, 640), (220, 218, 212))
    draw.ellipse((84, 30, 172, 118), fill=(52, 76, 140), outline=(196, 60, 60), width=12)
    draw.line((102, 48, 154, 100), fill=(196, 60, 60), width=11)
    column(draw, font, "駐車禁止", 128, 170, 500, 60, (54, 72, 104), "heavy")
    column(draw, font, "高尾警察署", 40, 450, 620, 24, (54, 72, 104), "print")
    made["sign_nopark"] = weathered(image, 715, rust=0.02, edge=0.2, specks=0.02)

    image, draw = blank((256, 768), (216, 214, 206))
    column(draw, font, "和田峠駐車場売店", 92, 30, 740, 76, (40, 54, 110), "heavy")
    column(draw, font, "陣馬山", 200, 30, 300, 66, (40, 54, 110), "heavy")
    made["sign_kiosk"] = weathered(image, 716, rust=0.1, edge=0.4, specks=0.04, stain=0.15)

    image, draw = blank((256, 1024), (224, 222, 214))
    draw.polygon([(128, 46), (56, 138), (98, 138), (98, 208), (158, 208), (158, 138), (200, 138)], fill=(214, 96, 40))
    for text, y in (("注", 440), ("意", 790)):
        write(draw, font, text, (128, y), 250, (40, 36, 34), "heavy")
    a = np.asarray(weathered(image, 717, rust=0.15, edge=0.2, specks=0.02), float)
    y, x = (np.minimum(np.arange(n), n - 1 - np.arange(n)) / 20 for n in a.shape[:2])
    k = (np.exp(-np.minimum(y[:, None], x[None])) * step(noise(718, a.shape[:2], 12), -1.6, 0.9))[..., None]
    made["sign_caution"] = Image.fromarray(np.clip(a * (1 - k) + np.array([138, 70, 34]) * k, 0, 255).astype(np.uint8))
    made["road_owner"] = card_tag(font)
    made["round_30"] = limit(font)
    made["round_end"] = ending()
    return made


def card_tag(font):
    image, draw = blank((128, 512), (224, 222, 214))
    column(draw, font, "東京都", 64, 30, 480, 100, INK, "heavy")
    return weathered(image, 719, rust=0, edge=0.1, specks=0.02)


def limit(font):
    def paint(draw, k):
        draw.rectangle((0, 0, 512 * k, 512 * k), fill=(196, 44, 46))
        draw.ellipse((80 * k, 80 * k, 432 * k, 432 * k), fill=(224, 224, 218))
        write(draw, font, "30", (256 * k, 256 * k), 232 * k, (40, 92, 170), "number")

    return weathered(smooth((512, 512), paint, 2), 721, rust=0.02, edge=0.05, specks=0.02)


def ending():
    def paint(draw, k):
        draw.rectangle((0, 0, 512 * k, 512 * k), fill=(214, 220, 222))
        draw.line((320 * k, 20 * k, 192 * k, 492 * k), fill=(40, 116, 190), width=88 * k)
        draw.ellipse((4 * k, 4 * k, 506 * k, 506 * k), outline=(150, 170, 186), width=12 * k)

    return weathered(smooth((512, 512), paint, 2), 722, rust=0.02, edge=0.05, specks=0.02)


def open_ground(road):
    edges = [road.left[int(np.argmin(abs(road.s - s)))] for s in np.arange(3187, 3204, 2.0)]
    other = [road.right[int(np.argmin(abs(road.s - s)))] for s in np.arange(3187, 3204, 2.0)]
    edge, out = np.array(edges), np.array(edges) - np.array(other)
    far = edge + out / np.hypot(*out.T)[:, None] * 2.6
    return [{"polygon": np.vstack([edge, far[::-1]])}, {"polygon": np.array(TOWER_YARD) + CORNER}]


def kenchi(across, colour, seed, moss, grime=0.4, size=1024):
    y, x = np.mgrid[0:size, 0:size] / size * across
    u, v = (x + y) % across, (x - y) % across
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    near = np.minimum.reduce([u - iu, 1 - (u - iu), v - iv, 1 - (v - iv)])
    rng = np.random.default_rng(seed)
    shade = rng.uniform(0.86, 1.08, (across, across))[iu % across, iv % across]
    lit = 1 + 0.1 * ((v - iv) - (u - iu))
    face = shade * lit * (0.3 + 0.7 * np.clip(near / 0.07, 0, 1)) * (1 + 0.05 * blotch(seed + 1, 3) + 0.05 * blotch(seed + 2, 18))
    joint = 0.9 * np.clip(1 - near / 0.08, 0, 1)
    return picture(mossed(grimed(np.array(colour, float) * face[..., None], seed + 3, grime, 0.3), seed + 6, moss, where=joint * (0.4 + moss)))


def dry_stone(seed=741, across=13, squash=1.7, size=512):
    rng = np.random.default_rng(seed)
    rows = round(across * squash)
    grid = np.stack(np.meshgrid(np.arange(across), np.arange(rows)), -1).reshape(-1, 2) + rng.uniform(0.1, 0.9, (across * rows, 2))
    spots = np.concatenate([grid + [i * across, j * rows] for i in (-1, 0, 1) for j in (-1, 0, 1)]) / [across, rows]
    y, x = np.mgrid[0:size, 0:size] / size
    d, i = cKDTree(spots * [across, rows]).query(np.c_[x.ravel() * across, y.ravel() * rows], k=2)
    own = i[:, 0] % (across * rows)
    joint = np.clip((d[:, 1] - d[:, 0]) / 0.3, 0, 1).reshape(size, size)
    each = rng.uniform(0.7, 1.15, across * rows)[own].reshape(size, size)
    green = rng.uniform(0.0, 1.0, across * rows)[own].reshape(size, size)
    a = grain(seed + 2, (size, size), (60, 60, 52), 3, 0.12) * ((0.16 + 0.84 * joint**0.7) * each)[..., None]
    cover = (np.clip(green * 1.3 - 0.35 + 0.25 * blotch(seed + 4, 30)[:size, :size], 0, 1) * (0.35 + 0.65 * joint))[..., None] * 0.7
    return picture(a * (1 - cover) + np.array([40.0, 52.0, 28.0]) * (0.55 + 0.45 * joint[..., None]) * cover)


def roll_shutter(seed=751, size=512):
    a = ribs((226, 226, 220), 32, seed, depth=0.26).transpose(1, 0, 2)
    y = np.arange(size)[:, None] / size
    a = a * (1 - 0.18 * np.clip((y - 0.8) / 0.2, 0, 1))[..., None]
    streak = np.clip(grain(seed + 2, (size, size), (1, 1, 1), (60, 3), 0.04), 0.92, 1.05)
    a = a * streak
    a[int(size * 0.955) :] = np.array([150.0, 150.0, 146.0])
    return picture(a)


def pictures(font):
    made = {"v_hoarding": hoarding(), **gates(font)}
    made["v_kenchi"] = kenchi(9, (96, 94, 88), 731, -0.45)
    made["v_kenchi_moss"] = kenchi(9, (58, 54, 46), 735, 0.12, grime=0.6)
    made["v_drystone"] = dry_stone()
    made["v_shutter_white"] = roll_shutter()
    made["v_pink"] = picture(grain(761, (256, 256), (188, 150, 150), (30, 8), 0.06) * np.clip(grain(763, (256, 256), (1, 1, 1), (40, 3), 0.1), 0.8, 1.05))
    made["v_blackboard"] = picture(planks((34, 34, 35), 16, 771, wear=0.08))
    return {name: squared(image) for name, image in made.items()}


def at_road(road, s, side, gap, origin, face="road"):
    foot, inward, i = stand(road, s, side, gap, origin)
    way = to_track(np.r_[road.centre[i + 2], 0][None], origin)[0] - to_track(np.r_[road.centre[i - 2], 0][None], origin)[0]
    way /= np.linalg.norm(way)
    look = inward if face == "road" else (-way if face == "down" else way) + inward * 0.2
    look = look / np.linalg.norm(look)
    return foot, look, np.cross(UP, look), way


def posted(road, s, side, name, wide, high, low, gap, origin, face="up", post="steel", lean=0.0, out=0.0):
    foot, look, right, _ = at_road(road, s, side, gap, origin, face)
    foot = foot + look * out
    made = card(foot, look, right, name, wide, high, low)
    made = merged(made, {post: join([box(foot - look * 0.04 + right * x - UP * 0.4, right, (0.045, low + high + 0.4, 0.045)) for x in ((0.0,) if wide < 0.5 else (-wide * 0.36, wide * 0.36))])})
    if not lean:
        return made
    from .signs import turned
    return turned(made, foot, look, lean)


def draped(path, ground, smooth=2.0):
    if getattr(ground, "dem", None) is None:
        return path
    land = ground.dem.sample(path[:, 0] + ground.origin[0], ground.origin[1] - path[:, 2])
    out = path.copy()
    out[:, 1] = gaussian_filter1d(np.where(np.isfinite(land), land, path[:, 1]), smooth, mode="nearest")
    return out


def tin_fence(road, side, start, end, high=2.0, gap=1.0, origin=None, ground=None):
    path, facing, s = line(road, side, start, end, gap, origin)
    path = draped(path, ground)
    u = 1 - (s - s[0]) / (s[-1] - s[0])
    if (np.cross(UP, facing[0]) @ (path[-1] - path[0])) > 0:
        u = 1 - u
    drop = np.zeros(len(s))
    drop[s > end - 2.6] = 0.22 + 0.16 * np.sin((s[s > end - 2.6] - end) * 4.5)
    drop += 0.5 * np.exp(-(((s - start - 4.6) / 0.9) ** 2))
    top = high - drop + 0.05 * np.sin(s * 0.8)
    n, k = len(path), np.arange(len(path) - 1)
    t = np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]])
    faces = []
    for sign in (1, -1):
        base = path + facing * 0.012 * sign
        p = np.concatenate([base - UP * 0.4, base + UP * top[:, None]])
        uv = np.concatenate([np.c_[u, np.ones(n)], np.c_[u, drop / high]])
        normal = np.tile(facing * sign, (2, 1))
        out = (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * normal[t[:, 0]]).sum(1).mean() > 0
        faces.append((p, uv, normal, t if out else t[:, ::-1]))
    posts = [box(path[q] - facing[q] * 0.08 - UP * 0.4, [1, 0, 0], (0.08, high + 0.2, 0.08)) for q in range(0, n, 5)]
    return {"v_hoarding": join(faces), "v_oldwood_up": join(posts)}


def iron_door(road, s, side, gap=0.5, wide=1.35, high=2.05, origin=None):
    foot, look, right, _ = at_road(road, s, side, gap, origin)
    bars = [box(foot + right * x * wide / 2 - UP * 0.3, right, (0.1, high + 0.4, 0.12)) for x in (-1, 1)] + [box(foot + UP * high, right, (wide + 0.1, 0.1, 0.12))]
    inner = foot + look * 0.03
    for x in (-0.46, 0.0, 0.46):
        bars.append(box(inner + right * x * wide * 0.96 + UP * 0.08, right, (0.045, high - 0.16, 0.045)))
    bars += [box(inner + UP * h, right, (wide - 0.12, 0.045, 0.045)) for h in (0.08, 0.62, 1.16, 1.5, high - 0.14)]
    bars.append(box(inner + look * 0.05 + UP * 1.12 + right * 0.1, right, (0.26, 0.035, 0.035)))
    a, b = foot - right * wide * 0.47, foot + right * wide * 0.47
    mesh = quad([a + UP * 0.1, b + UP * 0.1, b + UP * (high - 0.1), a + UP * (high - 0.1)], uv=[(0, 3), (2, 3), (2, 0), (0, 0)])
    return {"steel": join(bars), "chain": mesh}


def swing_gate(road, side, start, end, gap=0.42, high=1.45, origin=None, ground=None):
    path, facing, _ = line(road, side, start, end, gap, origin)
    a, b = path[0], path[-1]
    land = draped(path, ground, 0.01)[[0, -1], 1]
    level = max(a[1], b[1], *land)
    a, b = a * [1, 0, 1] + UP * level, b * [1, 0, 1] + UP * level
    legs = [box(p * [1, 0, 1] + UP * (z - 0.5), [1, 0, 0], (0.09, level - z + high + 0.55, 0.09)) for p, z in zip((a, b), land, strict=True)]
    way = (b - a) / np.linalg.norm(b - a)
    long = np.linalg.norm(b - a)
    inward = facing.mean(0)
    parts = [box((a + b) / 2 + UP * h, way, (long, *size)) for h, size in ((0.2, (0.06, 0.05)), (0.74, (0.2, 0.04)), (high, (0.06, 0.05)))]
    parts += [box(a + way * x + UP * 0.2, way, (0.035 if 0 < k < 24 else 0.07, high - 0.16, 0.03)) for k, x in enumerate(np.linspace(0, long, 25))]
    made = {"v_gatebar": join(parts + legs)}
    boards = []
    for f, name, wide, tall in ((0.36, "sign_closed_small", 0.36, 1.35), (0.72, "sign_closed", 0.5, 1.4)):
        foot = a + (b - a) * f + inward * 0.06
        boards.append(card(foot, inward, np.cross(UP, inward), name, wide, tall, 0.18, "paint_blue"))
    return merged(made, *boards)


class Sunk:
    def __init__(self, ground, drop):
        self.ground, self.drop, self.origin = ground, drop, ground.origin

    def level(self, points):
        return self.ground.level(points) - self.drop


def tower(ground):
    foot = ground.put([TOWER])[0]
    levels = [0.0, 4.4, 4.41, 9.0, 9.01, 13.0, 13.01, 17.0, 17.01, 21.0, 24.0]
    widths = [0.46, 0.46, 0.42, 0.42, 0.37, 0.37, 0.32, 0.32, 0.26, 0.24, 0.1]
    made = {"v_mast": [tube([foot + UP * (h - (1 if h == 0 else 0)) for h in levels], widths, 14)], "steel": []}
    made["v_mast"] += [tube([foot + UP * (h - 0.12), foot + UP * (h - 0.12), foot + UP * (h + 0.12), foot + UP * (h + 0.12)], [w - 0.02, w + 0.1, w + 0.1, w - 0.06], 14) for h, w in ((4.4, 0.46), (9.0, 0.42), (13.0, 0.37), (17.0, 0.32))]
    t = np.linspace(0, 2 * np.pi, 25)
    for h, r in ((21.2, 1.1), (23.4, 1.1)):
        ring = foot + UP * h + np.c_[np.cos(t), np.zeros(25), np.sin(t)] * r
        made["steel"].append(pipe(ring, 0.04, 6))
        made["steel"] += [pipe(np.array([foot + UP * h, ring[k]]), 0.03, 5) for k in range(0, 24, 4)]
    ladder = foot + np.array([0.6, 0, 0])
    made["steel"] += [tube([ladder + UP + np.array([0, 0, e]), ladder + UP * 21 + np.array([0, 0, e])], [0.02, 0.02], 5) for e in (-0.18, 0.18)]
    made["steel"] += [box(ladder + UP * h, [0, 0, 1], (0.36, 0.02, 0.02)) for h in np.arange(1.2, 21, 0.45)]
    made = {k: join(v) for k, v in made.items()}
    corners = (*TOWER_YARD, TOWER_YARD[0])
    walls = [wall(Sunk(ground, 1.6), "v_blackboard", pair, 3.6, 0.07) for pair in pairwise(corners)]
    return merged(made, *walls)


def beside(road, side, start, end, gap):
    picks = [int(np.argmin(abs(road.s - s))) for s in (start, end)]
    edge, other = (road.left, road.right) if side == "left" else (road.right, road.left)
    spots = []
    for i in picks:
        out = (edge[i] - other[i]) / np.linalg.norm(edge[i] - other[i])
        spots.append(edge[i] + out * gap - CORNER)
    way = spots[1] - spots[0]
    i = picks[0]
    if np.array([-way[1], way[0]]) @ (edge[i] - other[i]) < 0:
        spots = spots[::-1]
    return {"a": tuple(spots[0]), "b": tuple(spots[1])}


def houses(road):
    made = {}
    looks = (("v_plyold", "v_tin_grey", (("front", 0.25, 1.5, 0.05, 1.5, "v_hole"), ("front", 2.1, 1.5, 0.05, 1.5, "v_oldwood_up"))),
             ("v_oldwood_up", "v_tin_brown", (("front", 0.3, 1.3, 0.05, 1.5, "v_hole"), ("front", 2.0, 1.6, 0.25, 1.3, "v_plyold"))),
             ("v_oldwood_up", "v_tin_brown", (("front", 2.3, 1.2, 0.05, 1.55, "v_oldwood"), ("front", 0.3, 1.0, 0.1, 1.5, "v_orangecloth"), ("end_a", 0.3, 1.0, 0.1, 1.5, "v_orangecloth"), ("end_b", 0.3, 1.0, 0.1, 1.5, "v_orangecloth"))))
    for n, ((start, end, gap), (walls, roof, holes)) in enumerate(zip(SHEDS, looks, strict=True)):
        made[f"old shed {n}"] = {**beside(road, "right", start, end, gap), "deep": 2.7, "high": (2.1, 1.88), "ridge": 1.0, "out": 0.28, "over": 0.12, "skirt": 3.0, "plinth": False, "walls": walls, "roof": roof, "holes": holes}
    lost = {**beside(road, "right", 2812.5, 2819.5, 5.2), "deep": 4.2, "high": (2.7, 4.9), "out": 0.5, "over": 0.5, "walls": "v_green", "roof": "v_shingle",
            "holes": (("front", 1.2, 2.6, 0.9, 1.1, "v_glass_wood"), ("end_a", 0.7, 2.0, 0.9, 1.1, "v_glass_wood"), ("end_b", 0.7, 2.0, 0.9, 1.1, "v_glass_wood"))}
    garage = {**beside(road, "left", GARAGE[0], GARAGE[1], GARAGE[2]), "deep": 4.6, "high": (2.9, 2.9), "flat": True, "out": 0.1, "over": 0.1, "seat": -0.2, "walls": "v_base", "roof": "v_slab",
              "holes": tuple(("front", start, wide, -0.3, 2.72, "v_shutter_white") for start, wide in SHUTTERS)}
    return {"lost shed": lost, **made, "white house": WHITE_HOUSE, "white pent": WHITE_PENT, "garage house": garage, "tan house": TAN_HOUSE, "tan upper": TAN_UPPER, "tan porch": TAN_PORCH}


def garage_front(road, ground):
    house = houses(road)["garage house"]
    a, b, _, d = outline(house)
    long = float(np.hypot(*(b - a)))
    along, back = flat((b - a) / long), flat((d - a) / house["deep"])
    foot = ground.put(((a + b) / 2 - (d - a) / house["deep"] * 0.4)[None])[0]
    foot[1] = floor(ground, house)[0]
    corner = foot - along * long / 2 + back * 0.4
    top = 2.9

    def at(x, y, z):
        return corner + along * x + back * y + UP * z

    posts = [box(at(x, 0.07, -0.4), along, (wide, top - 0.3 + 0.4, 0.08)) for x, wide in ((0.16, 0.12), (long / 2, 0.22), (long - 0.16, 0.12))]
    made = {"paint_white": join(posts), "v_pink": box(at(long / 2, 0.0, top - 0.42), along, (long + 0.1, 0.42, 0.2))}
    eave = [at(-0.15, -0.3, top + 0.02), at(long + 0.15, -0.3, top + 0.02), at(long + 0.15, 0.75, top + 0.2), at(-0.15, 0.75, top + 0.2)]
    made["v_tin_brown"] = quad(eave, uv=[(0, 1), (long / 2, 1), (long / 2, 0.5), (0, 0.5)])
    rim = [at(0.0, 0.8, top), at(long, 0.8, top), at(long, 4.5, top)]
    feet = np.concatenate([np.linspace(u, v, max(round(np.linalg.norm(v - u) / 1.8), 1) + 1)[:-1] for u, v in pairwise(rim)] + [rim[-1][None]])
    bars = [hardware.round_post(foot, 1.15, bury=0.1) for foot in feet]
    mesh = []
    for u, v in pairwise(feet):
        mesh.append(hardware.panel(u, v, 0.05, 1.12))
        bars += [hardware.rod(u + UP * h, v + UP * h, 0.017, 8) for h in (0.05, 1.12)]
    made["chain"], made["steel"] = join(mesh), join(bars)
    made["concrete"] = box(at(long / 2, -0.2, -0.5), along, (long + 0.3, 0.52, 0.4))
    return made


def pocket(road, ground, origin):
    start, end, deep = POCKET
    stations = np.linspace(start, end, 9)
    rows = []
    for s in stations:
        i = int(np.argmin(abs(road.s - s)))
        out = (road.left[i] - road.right[i]) / np.linalg.norm(road.left[i] - road.right[i])
        rows.append([road.left[i] + out * d - CORNER for d in np.linspace(0.0, deep, 7)])
    flat = np.array(rows)
    p = ground.put(flat)
    level = float(np.median(p[:, 1:4, 1]))
    p[:, 1:, 1] = level + 0.03
    p[:, 0, 1] += 0.012
    k = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    t = np.concatenate([np.c_[k[:-1, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()], np.c_[k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()]])
    q = p.reshape(-1, 3)
    if np.cross(q[t[0, 1]] - q[t[0, 0]], q[t[0, 2]] - q[t[0, 0]])[1] < 0:
        t = t[:, ::-1]
    made = {"v_slab": (q, q[:, [0, 2]] / 2.0, np.tile(UP, (len(q), 1)), t)}
    walls = []
    for a, b, high in ((p[0, 1], p[0, -1], 2.3), (p[0, -1], p[-1, -1], 2.5), (p[-1, -1], p[-1, 1], 2.3)):
        a, b = a * [1, 0, 1] + UP * (level - 0.5), b * [1, 0, 1] + UP * (level - 0.5)
        walls.append(box((a + b) / 2, b - a, (np.linalg.norm(b - a) + 0.25, high + 0.5, 0.25)))
    made["concrete"] = join(walls)
    a, b = p[1, 1] * [1, 0, 1] + UP * level, p[-2, 1] * [1, 0, 1] + UP * level
    way = (b - a) / np.linalg.norm(b - a)
    long, high = float(np.linalg.norm(b - a)), 1.7
    bars = [box(a + way * x + UP * 0.08, way, (0.022, high - 0.14, 0.022)) for x in np.arange(0.12, long - 0.05, 0.12)]
    bars += [box(a + way * (long / 4 + e * long / 2) + UP * h, way, (long / 2 - 0.08, 0.05, 0.04)) for e in (0, 1) for h in (0.06, high * 0.5, high - 0.06)]
    bars += [box(a + way * x - UP * 0.3, way, (wide, high + 0.4, wide)) for x, wide in ((0.0, 0.1), (long / 2 - 0.04, 0.05), (long / 2 + 0.04, 0.05), (long, 0.1))]
    made["v_tin_dark"] = join(bars)
    for q0, q1 in ((p[0, 1], p[1, 1]), (p[-2, 1], p[-1, 1])):
        u, v = q0 * [1, 0, 1] + UP * (level - 0.5), q1 * [1, 0, 1] + UP * (level - 0.5)
        made["concrete"] = join([made["concrete"], box((u + v) / 2, v - u, (np.linalg.norm(v - u), 2.4, 0.22))])
    return made


def low_fence(road, side, start, end, gap, high, name, origin):
    path, facing, _ = line(road, side, start, end, gap, origin)
    each = np.repeat(facing, 2, axis=0)
    faces = [towards(strip(path + facing * 0.012 * e, -UP * 0.15, UP * high), each * e) for e in (1, -1)]
    posts = [box(q - f * 0.05 - UP * 0.3, np.cross(f, UP), (0.045, high + 0.32, 0.045)) for q, f in zip(hardware.spread(path, 1.8), hardware.spread(path + facing, 1.8) - hardware.spread(path, 1.8), strict=True)]
    return {name: join(faces), "steel": join(posts)}


def camera_post(road, origin):
    s, gap = CAMERA
    made = posted(road, s, "left", "camera", 0.46, 1.08, 1.5, gap, origin, face="up")
    foot, look, right, _ = at_road(road, s - 0.7, "left", gap + 0.15, origin, "up")
    pole = [tube([foot - UP * 0.5, foot + UP * 4.9, foot + UP * 4.95], [0.075, 0.06, 0.02], 12)]
    boxes = [box(foot + look * 0.17 + UP * 3.75, right, (0.36, 0.52, 0.22)), box(foot + look * 0.14 + UP * 3.2, right, (0.24, 0.3, 0.16)), box(foot - right * 0.12 + UP * 2.85, look, (0.1, 0.16, 0.12))]
    arm = [tube([foot + UP * 4.4, foot + UP * 4.4 + look * 0.5], [0.025, 0.025], 6), box(foot + UP * 4.28 + look * 0.5, look, (0.3, 0.12, 0.12))]
    return merged(made, {"steel": join(pole + arm), "v_cream": join(boxes)})


def barrier_corner(road, origin, ground=None):
    def spot(s, gap):
        return at_road(road, s, "left", gap, origin)
    made = []
    tops = []
    for s, gap in ((3195.2, 0.45), (3193.2, 0.75), (3198.4, 0.6)):
        foot, *_ = spot(s, gap)
        made.append(cone(Fixed(foot, ground), 0, 0))
        peak = made[-1]["cone_red"][0]
        tops.append(peak[np.argmax(peak[:, 1])] - UP * 0.1)
    made.append({"paint_yellow": pipe(np.array([tops[0], tops[1]]), 0.02, 6), "wire": join([pipe(np.array([tops[0] * (1 - f) + tops[1] * f, tops[0] * (1 - f - 0.1) + tops[1] * (f + 0.1)]), 0.0215, 6) for f in (0.1, 0.3, 0.5, 0.7)])})
    foot, _, _, way = spot(3196.6, 0.75)
    made.append(rested(Fixed(foot, ground), {"v_sheet": join([box(foot, way, (1.05, 0.5, 0.55)), box(foot + UP * 0.5, way, (1.13, 0.12, 0.62))])}))
    foot, look, _, _ = spot(3194.3, 0.6)
    made.append(rested(Fixed(foot, ground), {"v_base": join([tube([foot, foot + UP * 0.06, foot + UP * 0.2, foot + UP * 0.36, foot + UP * 0.46, foot + UP * 0.49], [0.12, 0.15, 0.17, 0.17, 0.11, 0.01], 14), box(foot + look * 0.16 + UP * 0.2, np.cross(UP, look), (0.045, 0.12, 0.05)), box(foot + look * 0.15 + UP * 0.31, np.cross(UP, look), (0.19, 0.03, 0.04)), box(foot + look * 0.15 + UP * 0.1, np.cross(UP, look), (0.1, 0.025, 0.04))])}))
    return made


class Fixed:
    def __init__(self, foot, ground=None):
        self.foot = foot
        self.dem, self.origin, self.road = getattr(ground, "dem", None), getattr(ground, "origin", None), getattr(ground, "road", None)

    def put(self, points, lift=0.0):
        return np.tile(self.foot, (len(points), 1))


def ditch_cones(road, origin, ground=None):
    made = []
    for s, gap in ((3286.2, 0.5), (3287.4, 0.7)):
        foot, *_ = at_road(road, s, "left", gap, origin)
        stone = {"v_stone": tube([foot, foot + UP * 0.05, foot + UP * 0.16, foot + UP * 0.18], [0.2, 0.24, 0.17, 0.01], 9)}
        made.append(rested(Fixed(foot, ground), merged(stone, cone(Fixed(foot + UP * 0.16), 0, 0))))
    return made


def steps(road, origin, s=3302.2, count=7):
    foot, look, _, way = at_road(road, s, "left", 0.45, origin)
    out = -look
    made = [box(foot + out * 0.34 * k + UP * (0.17 * k - 0.3), way, (1.25, 0.48, 0.42)) for k in range(count)]
    side = [box(foot + way * 0.85 * e + out * 0.34 * k + UP * (0.17 * k - 0.35), way, (0.4, 0.85, 0.4)) for k in range(count) for e in (-1, 1)]
    return {"v_stone": join([*made, *side])}


def balcony(ground):
    a, b = np.array(TAN_UPPER["a"]), np.array(TAN_UPPER["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    base = ground.put(((a + b) / 2 - back * 0.4)[None])[0, 1] + 3.3
    p = ground.put([a + way * 2.2 - back * 0.3, a + way * 5.8 - back * 0.3]) * [1, 0, 1] + UP * base
    along = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    bars = [box(q, along, (0.04, 0.9, 0.04)) for q in np.linspace(p[0], p[1], 25)] + [box(p.mean(0) + UP * h, along, (3.7, 0.06, 0.06)) for h in (0.0, 0.88)]
    return {"v_eaves": join(bars)}


def gather(road, dem, origin):
    g = Ground(road, dem, origin)
    made = [tin_fence(road, "right", 2795.0, 2821.0, origin=origin, ground=g), iron_door(road, 1717.4, "left", origin=origin), swing_gate(road, "right", 3184.6, 3189.6, gap=0.3, origin=origin, ground=g)]
    made += [posted(road, 2829.4, "right", "rockfall", 0.42, 1.1, 0.25, 1.0, origin, lean=12.0), posted(road, 2822.0, "right", "plate_nopark", 0.5, 0.56, 1.35, 0.6, origin, out=0.07)]
    made += [
        posted(road, 3190.8, "right", "sign_narrow", 0.55, 1.45, 0.3, 0.62, origin), posted(road, 3190.9, "left", "sign_notice", 0.5, 1.55, 0.12, 0.55, origin, post="paint_blue", lean=1.5),
        posted(road, 3191.6, "left", "sign_kiosk", 0.4, 1.1, 0.7, 1.9, origin), posted(road, 3192.4, "left", "shoulder", 0.42, 1.6, 0.15, 1.25, origin, lean=-3.0),
        posted(road, 3199.4, "left", "sign_nopark", 0.42, 1.35, 0.25, 1.5, origin, lean=1.5), posted(road, 3201.4, "left", "sign_patrol", 0.5, 1.5, 0.25, 1.7, origin),
    ]
    made = [seat.settled(part, dem, origin=origin) for part in made]
    made += [tower(g), *({k: join(v) for k, v in building(g, h).items()} for h in houses(road).values())]
    made += [*barrier_corner(road, origin, g), *ditch_cones(road, origin, g), steps(road, origin), balcony(g), garage_front(road, g)]
    made += [seat.settled(camera_post(road, origin), dem, origin=origin), low_fence(road, "left", 3391.0, 3398.3, 0.25, 0.62, "v_tin_sky", origin), pocket(road, g, origin)]
    foot, *_ = at_road(road, 3273.0, "right", 0.3, origin)
    made.append(cone(Fixed(foot, g), 0, 0))
    parts = {}
    for group in made:
        for name, part in group.items():
            collect(parts, name, part)
    return parts
