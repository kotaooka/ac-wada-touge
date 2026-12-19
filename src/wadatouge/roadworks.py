from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from .corner import card, cone, merged
from .facades import squared
from .landmarks import box, quad, stand
from .lettering import noise, step, weathered, write
from .mesh import to_track
from .scenery import join, tube
from .shopfronts import INK, RED, blank, column
from .street import line, pipe
from .village import CORNER, UP, Ground, building, collect, wall
from .walls import grain, picture

TOWER = (-219.7, 137.0)
TOWER_YARD = ((-222.6, 134.0), (-217.2, 133.4), (-216.2, 139.2), (-221.6, 140.2))
WHITE_HOUSE = {"a": (-88.9, 110.6), "b": (-79.4, 106.2), "deep": 7.2, "high": (5.3, 6.9), "out": 0.45, "walls": "v_whitewall", "roof": "v_tin_brown",
               "holes": (("end_b", 2.3, 1.9, 3.3, 1.3, "v_glass_alu"), ("front", 4.4, 2.4, 3.3, 1.3, "v_glass_alu"), ("front", 1.2, 0.9, 1.2, 0.8, "v_glass_alu"), ("front", 5.0, 1.0, 0.1, 2.0, "v_door"))}
WHITE_PENT = {"a": (-89.2, 110.0), "b": (-79.2, 105.4), "deep": 1.3, "high": (2.6, 2.9), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"}
GARAGE = {"a": (-80.0, 103.3), "b": (-76.0, 100.3), "deep": 4.4, "high": (2.85, 2.85), "flat": True, "out": 0.12, "over": 0.12, "walls": "v_base", "roof": "v_slab"}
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
    image, draw = blank((256, 256), (224, 224, 218))
    draw.ellipse((2, 2, 253, 253), fill=(196, 44, 46))
    draw.ellipse((40, 40, 215, 215), fill=(224, 224, 218))
    write(draw, font, "30", (128, 128), 116, (40, 92, 170), "number")
    return weathered(image, 721, rust=0.02, edge=0.05, specks=0.02)


def ending():
    image, draw = blank((256, 256), (214, 220, 222))
    draw.line((160, 10, 96, 246), fill=(40, 116, 190), width=44)
    draw.ellipse((2, 2, 253, 253), outline=(150, 170, 186), width=6)
    return weathered(image, 722, rust=0.02, edge=0.05, specks=0.02)


def open_ground(road):
    edges = [road.left[int(np.argmin(abs(road.s - s)))] for s in np.arange(3187, 3204, 2.0)]
    other = [road.right[int(np.argmin(abs(road.s - s)))] for s in np.arange(3187, 3204, 2.0)]
    edge, out = np.array(edges), np.array(edges) - np.array(other)
    far = edge + out / np.hypot(*out.T)[:, None] * 2.6
    return [{"polygon": np.vstack([edge, far[::-1]])}, {"polygon": np.array(TOWER_YARD) + CORNER}]


def pictures(font):
    return {name: squared(image) for name, image in {"v_hoarding": hoarding(), **gates(font)}.items()}


def at_road(road, s, side, gap, origin, face="road"):
    foot, inward, i = stand(road, s, side, gap, origin)
    way = to_track(np.r_[road.centre[i + 2], 0][None], origin)[0] - to_track(np.r_[road.centre[i - 2], 0][None], origin)[0]
    way /= np.linalg.norm(way)
    look = inward if face == "road" else (-way if face == "down" else way) + inward * 0.2
    look = look / np.linalg.norm(look)
    return foot, look, np.cross(UP, look), way


def posted(road, s, side, name, wide, high, low, gap, origin, face="up", post="steel", lean=0.0):
    foot, look, right, _ = at_road(road, s, side, gap, origin, face)
    made = card(foot, look, right, name, wide, high, low)
    made = merged(made, {post: join([box(foot - look * 0.04 + right * x - UP * 0.4, right, (0.045, low + high + 0.4, 0.045)) for x in ((0.0,) if wide < 0.5 else (-wide * 0.36, wide * 0.36))])})
    if not lean:
        return made
    from .signs import turned
    return turned(made, foot, look, lean)


def tin_fence(road, side, start, end, high=2.0, gap=1.0, origin=None):
    path, facing, s = line(road, side, start, end, gap, origin)
    path = path.copy()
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
        p = np.concatenate([base - UP * 0.15, base + UP * top[:, None]])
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


def swing_gate(road, side, start, end, gap=0.42, high=1.45, origin=None):
    path, facing, _ = line(road, side, start, end, gap, origin)
    a, b = path[0], path[-1]
    way = (b - a) / np.linalg.norm(b - a)
    long = np.linalg.norm(b - a)
    inward = facing.mean(0)
    parts = [box((a + b) / 2 + UP * h, way, (long, *size)) for h, size in ((0.2, (0.06, 0.05)), (0.74, (0.2, 0.04)), (high, (0.06, 0.05)))]
    parts += [box(a + way * x + UP * 0.2, way, (0.035 if 0 < k < 24 else 0.07, high - 0.16, 0.03)) for k, x in enumerate(np.linspace(0, long, 25))]
    made = {"v_gatebar": join(parts)}
    boards = []
    for f, name, wide, tall in ((0.36, "sign_closed_small", 0.36, 1.35), (0.72, "sign_closed", 0.5, 1.4)):
        foot = a + (b - a) * f + inward * 0.06
        boards.append(card(foot, inward, np.cross(UP, inward), name, wide, tall, 0.18, "paint_blue"))
    return merged(made, *boards)


def tower(ground):
    foot = ground.put([TOWER])[0]
    levels = [0.0, 4.4, 4.41, 9.0, 9.01, 13.0, 13.01, 17.0, 17.01, 21.0, 24.0]
    widths = [0.46, 0.46, 0.42, 0.42, 0.37, 0.37, 0.32, 0.32, 0.26, 0.24, 0.1]
    made = {"v_mast": [tube([foot + UP * (h - (1 if h == 0 else 0)) for h in levels], widths, 14)], "steel": []}
    made["v_mast"] += [tube([foot + UP * (h - 0.12), foot + UP * (h + 0.12)], [w + 0.1, w + 0.1], 14) for h, w in ((4.4, 0.46), (9.0, 0.42), (13.0, 0.37), (17.0, 0.32))]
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
    walls = [wall(ground, "v_black", pair, 1.75, 0.07) for pair in pairwise(corners)]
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


def old_sheds(ground, road):
    near = {**beside(road, "right", 3266.2, 3271.6, 0.55), "deep": 2.9, "high": (1.95, 2.4), "ridge": 0.5, "out": 0.25, "over": 0.2, "walls": "v_oldwood_up", "roof": "v_tin_brown",
            "holes": (("front", 2.9, 1.5, 0.1, 1.6, "v_oldwood"), ("end_a", 0.3, 1.0, 0.1, 1.55, "v_orangecloth"), ("end_b", 0.3, 1.0, 0.1, 1.55, "v_orangecloth"))}
    far = {**beside(road, "right", 3260.6, 3265.8, 0.75), "deep": 2.4, "high": (1.8, 2.15), "ridge": 1.0, "out": 0.25, "over": 0.15, "walls": "v_plyold", "roof": "v_tin_grey",
           "holes": (("front", 0.3, 1.5, 0.05, 1.6, "v_hole"), ("front", 2.2, 1.6, 0.05, 1.6, "v_oldwood_up"))}
    return [building(ground, near), building(ground, far)]


def lost_shed(ground, road):
    shape = {**beside(road, "right", 2812.5, 2819.5, 5.2), "deep": 4.2, "high": (2.7, 4.9), "out": 0.5, "over": 0.5, "walls": "v_green", "roof": "v_shingle",
             "holes": (("front", 1.2, 2.6, 0.9, 1.1, "v_hole"), ("end_a", 0.7, 2.0, 0.9, 1.1, "v_hole"), ("end_b", 0.7, 2.0, 0.9, 1.1, "v_hole"))}
    return building(ground, shape)


def barrier_corner(road, origin):
    def spot(s, gap):
        return at_road(road, s, "left", gap, origin)
    made = []
    tops = []
    for s, gap in ((3195.2, 0.45), (3193.2, 0.75), (3198.4, 0.6)):
        foot, *_ = spot(s, gap)
        made.append(cone(Fixed(foot), 0, 0))
        tops.append(foot + UP * 0.62)
    made.append({"paint_yellow": pipe(np.array([tops[0], tops[1]]), 0.02, 6), "wire": join([pipe(np.array([tops[0] * (1 - f) + tops[1] * f, tops[0] * (1 - f - 0.1) + tops[1] * (f + 0.1)]), 0.0215, 6) for f in (0.1, 0.3, 0.5, 0.7)])})
    foot, _, _, way = spot(3196.6, 0.75)
    made.append({"v_sheet": join([box(foot, way, (1.05, 0.5, 0.55)), box(foot + UP * 0.5, way, (1.13, 0.12, 0.62))])})
    foot, look, _, _ = spot(3194.3, 0.6)
    made.append({"v_base": join([tube([foot - UP * 0.1, foot + UP * 0.06, foot + UP * 0.2, foot + UP * 0.36, foot + UP * 0.46, foot + UP * 0.49], [0.12, 0.15, 0.17, 0.17, 0.11, 0.01], 14), box(foot + look * 0.16 + UP * 0.2, np.cross(UP, look), (0.045, 0.12, 0.05)), box(foot + look * 0.15 + UP * 0.31, np.cross(UP, look), (0.19, 0.03, 0.04)), box(foot + look * 0.15 + UP * 0.1, np.cross(UP, look), (0.1, 0.025, 0.04))])})
    return made


class Fixed:
    def __init__(self, foot):
        self.foot = foot

    def put(self, points, lift=0.0):
        return np.tile(self.foot, (len(points), 1))


def ditch_cones(road, origin, ground=None):
    made = []
    for s, gap in ((3286.2, 0.5), (3287.4, 0.7)):
        foot, *_ = at_road(road, s, "left", gap, origin)
        if ground is not None:
            foot[1] = max(foot[1], float(ground.level(np.array([[foot[0] + origin[0], origin[1] - foot[2]]]) - CORNER)[0]) - 0.04)
        made.append(cone(Fixed(foot + UP * 0.16), 0, 0))
        made.append({"v_stone": tube([foot - UP * 0.1, foot + UP * 0.05, foot + UP * 0.16, foot + UP * 0.18], [0.2, 0.24, 0.17, 0.01], 9)})
    return made


def steps(road, origin, s=3302.2, count=7):
    foot, look, _, way = at_road(road, s, "left", 0.45, origin)
    out = -look
    made = [box(foot + out * 0.34 * k + UP * (0.17 * k - 0.3), way, (1.25, 0.48, 0.42)) for k in range(count)]
    side = [box(foot + way * 0.85 * e + out * 0.34 * k + UP * (0.17 * k - 0.35), way, (0.4, 0.85, 0.4)) for k in range(count) for e in (-1, 1)]
    return {"v_stone": join([*made, *side])}


def deck(ground):
    a, b = np.array(GARAGE["a"]), np.array(GARAGE["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]]) * GARAGE["deep"]
    base = ground.put(((a + b) / 2 - back / GARAGE["deep"] * 0.4)[None])[0, 1] + 2.85
    corners = [np.array([p[0] + CORNER[0], p[1] + CORNER[1], 0]) for p in (a, b, b + back, a + back)]
    p = to_track(np.array(corners), ground.origin) * [1, 0, 1] + UP * base
    parts = []
    for u, v in ((0, 1), (1, 2), (3, 0)):
        parts += [pipe(np.array([p[u], p[v]]) + UP * h, 0.02, 5) for h in (0.45, 0.95)]
        parts += [tube([q, q + UP * 2.0], [0.022, 0.022], 6) for q in np.linspace(p[u], p[v], 4)]
        parts.append(pipe(np.array([p[u], p[v]]) + UP * 2.0, 0.02, 5))
    return {"paint_blue": join(parts)}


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
    made = [tin_fence(road, "right", 2795.0, 2821.0, origin=origin), iron_door(road, 1717.4, "left", origin=origin), swing_gate(road, "right", 3184.6, 3189.6, gap=0.3, origin=origin), tower(g)]
    made += [{k: join(v) for k, v in part.items()} for part in (lost_shed(g, road), *old_sheds(g, road), *(building(g, h) for h in (WHITE_HOUSE, WHITE_PENT, GARAGE, TAN_HOUSE, TAN_UPPER, TAN_PORCH)))]
    made += [posted(road, 2829.4, "right", "rockfall", 0.42, 1.1, 0.25, 1.0, origin, lean=12.0), posted(road, 2821.7, "right", "plate_nopark", 0.5, 0.56, 1.35, 0.55, origin)]
    made += [
        posted(road, 3190.8, "right", "sign_narrow", 0.55, 1.45, 0.3, 0.62, origin), posted(road, 3190.9, "left", "sign_notice", 0.5, 1.55, 0.12, 0.55, origin, post="paint_blue", lean=1.5),
        posted(road, 3191.6, "left", "sign_kiosk", 0.4, 1.1, 0.7, 1.9, origin), posted(road, 3192.4, "left", "shoulder", 0.42, 1.6, 0.15, 1.25, origin, lean=-3.0),
        posted(road, 3199.4, "left", "sign_nopark", 0.42, 1.35, 0.25, 1.5, origin, lean=1.5), posted(road, 3201.4, "left", "sign_patrol", 0.5, 1.5, 0.25, 1.7, origin),
    ]
    made += [*barrier_corner(road, origin), *ditch_cones(road, origin, g), steps(road, origin), deck(g), balcony(g)]
    foot, *_ = at_road(road, 3273.0, "right", 0.3, origin)
    made.append(cone(Fixed(foot), 0, 0))
    foot, look, right, _ = at_road(road, 3357.4, "left", 0.4, origin)
    made += [card(foot, look, right, "v_shutter_cream", 3.5, 2.45, -0.1, "v_base", 0.1), {"v_cream": box(foot + look * 0.02 + UP * 2.3, right, (3.7, 0.36, 0.3))}]
    parts = {}
    for group in made:
        for name, part in group.items():
            collect(parts, name, part)
    return parts
