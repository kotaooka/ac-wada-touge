import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import hardware, markings, roadside
from .grid import ORIGIN
from .landmarks import box, quad
from .lettering import weathered, write
from .mesh import to_track
from .road import resample, smooth_line
from .scenery import join, tube
from .signs import UP, sheet
from .street import pipe

MIDDLE = -59274.85
WEST = ((-59281.5, -37586.0), (-59281.6, -37585.6), (-59279.7, -37586.7), (-59278.3, -37588.1), (-59277.6, -37590.0), (-59277.5, -37592.0), (-59277.5, -37608.2))
EAST = ((-59265.5, -37588.4), (-59268.5, -37588.1), (-59270.5, -37589.7), (-59271.9, -37591.3), (-59272.2, -37593.0), (-59272.2, -37607.6))
CHAIN = ((-59277.8, -37591.75), (-59271.95, -37592.2))
MARKER = (-59268.9, -37588.9)
STAND = (-59274.9, -37591.85)
NOTICE = (-59279.3, -37591.0)
FACE = (-59276.0, -37583.5)
GATE = ((-59277.7, -37609.0), (-59272.0, -37609.0))
CLOSED = (-59276.75, -37607.7)
SMALL = (((-59273.2, -37612.6), "nango_fire", 0.42, 0.3, 2.0, 0.0), ((-59271.3, -37610.9), "nango_rock", 0.44, 0.44, 0.95, 38.0), ((-59278.3, -37609.4), "nango_note", 0.3, 0.42, 0.95, -4.0))
STRIP = (2221.0, 2237.0)
STRIP_WIDE = 0.6
STRIP_TILE = 5.0
STRIP_OUT = 0.7
STRIP_TRIM = (13, 6)
NORTH = np.array([0.0, 0.0, -1.0])
AT = 2230.0
SPANS = ((2204.0, 2221.0), (2236.0, 2299.0))


def spans(road, dem, rows):
    if not rows:
        return SPANS
    drop = roadside.seen_rails(road.s, roadside.valley_side(road, dem), rows)["right"]
    found = roadside.spans(road.s, drop, open_at=roadside.left_open(road.s, "right", rows), keep=roadside.kept(road.s, "right", rows))
    before, after = [x for x in found if x[1] < AT], [x for x in found if x[0] > AT]
    return (max(before, key=lambda x: x[1]) if before else SPANS[0], min(after, key=lambda x: x[0]) if after else SPANS[1])


def joined(road, dem, rows, points, origin=ORIGIN):
    west = points[-1][0] < MIDDLE
    path = roadside.rail_line(road, "right", *spans(road, dem, rows)[0 if west else 1], origin, rows)[0]
    tip, back = (path[-1], path[-2]) if west else (path[0], path[1])
    here, there = (np.array([q[0] + origin[0], origin[1] - q[2]]) for q in (tip, back))
    way = (here - there) / np.hypot(*(here - there))
    return np.vstack([here, here + way * 0.5, np.asarray(points, float)[1:]]), tip[1]


def ground(dem, spots, origin=ORIGIN):
    spots = np.atleast_2d(np.asarray(spots, float))
    return to_track(np.c_[spots, dem.sample(*spots.T)], origin)


def curved_rail(dem, points, level, origin=ORIGIN, blend=3.0):
    flat = smooth_line(resample(np.asarray(points, float), 0.5), 2)
    flat[:2] = resample(np.asarray(points[:2], float), 0.5)[:2]
    way = np.gradient(flat, axis=0)
    inward = np.c_[way[:, 1], -way[:, 0]] / np.hypot(*way.T)[:, None]
    if inward[-1, 0] * (MIDDLE - flat[-1, 0]) < 0:
        inward = -inward
    high = np.max([dem.sample(*(flat + inward * reach).T) for reach in (0.0, 0.5, 1.0)], axis=0)
    high = np.convolve(np.pad(high, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    w = np.clip(1 - np.arange(len(flat)) * 0.5 / blend, 0, 1)
    w = w * w * (3 - 2 * w)
    path = to_track(np.c_[flat, high * (1 - w) + level * w], origin)
    facing = np.c_[inward[:, 0], np.zeros(len(flat)), -inward[:, 1]]
    return join([part for parts in hardware.rail(path, facing, ends=(False, True)).values() for part in parts])


def plate(corners, look):
    front = quad(corners, double=False)
    return front if front[2][0] @ look > 0 else quad([corners[k] for k in (1, 0, 3, 2)], double=False)


def board(centre, look, wide, high, roll=0.0, lean=0.0):
    right = np.cross(UP, look)
    turn = np.radians(roll)
    u, v = right * np.cos(turn) + UP * np.sin(turn), UP * np.cos(turn) - right * np.sin(turn) - look * lean
    corners = [centre + u * a * wide / 2 + v * b * high / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return plate([c + look * 0.012 for c in corners], look), plate([c - look * 0.012 for c in corners], -look)


def barricade(foot, look, wide=1.9):
    right = np.cross(UP, look)
    bars = []
    top = [foot + right * x * wide / 2 + UP * 1.0 for x in (-1, 1)]
    for x, t in zip((-1, 1), top):
        bars += [pipe(np.array([t, foot + right * x * wide / 2 * 1.04 + look * z - UP * 0.06]), 0.022) for z in (-0.28, 0.28)]
    bars.append(pipe(np.array(top), 0.022))
    bars += [pipe(np.array([foot + right * x * wide / 2 * 1.03 + look * z + UP * 0.2 for x in (-1, 1)]), 0.016) for z in (-0.25, 0.25)]
    cloth = [sheet(foot - right * 0.62 + d, foot + right * 0.62 + d, 0.56, 1.0, n) for d, n in ((look * 0.05, look), (look * 0.035, -look))]
    return {"orange": bars, "office": cloth}


def gate(a, b, look, frames=5, low=0.42, top=1.0, gap=0.14):
    level = max(a[1], b[1])
    a, b = np.array([a[0], level, a[2]]), np.array([b[0], level, b[2]])
    span = np.linalg.norm(b - a)
    way = (b - a) / span
    dark = [box(p - UP * 0.4, way, (0.1, 1.7, 0.1)) for p in (a, b)]
    dark += [pipe(np.array([a + UP * h, b + UP * h]), 0.02) for h in (low, top)]
    wide = (span - 0.3 - gap * (frames - 1)) / frames
    yellow = []
    for i in range(frames):
        near = a + way * (0.15 + i * (wide + gap))
        far = near + way * wide
        yellow += [tube([p + UP * low, p + UP * top], [0.028, 0.028], 8) for p in (near, far)]
        yellow += [pipe(np.array([near + UP * h, far + UP * h]), 0.028, 8) for h in (low, top)]
        yellow.append(pipe(np.array([near + UP * (low if i % 2 else top), far + UP * (top if i % 2 else low)]), 0.02))
    paper = a + way * (0.15 + wide + gap + wide * 0.35)
    note = sheet(paper + look * 0.04, paper + way * 0.42 + look * 0.04, low + 0.1, top - 0.02, look)
    return {"wire": dark, "paint_yellow": yellow, "paint_white": [note]}


def surface(road, dem, origin=ORIGIN, margin=12.0):
    k = np.flatnonzero((road.s >= STRIP[0] - margin) & (road.s <= STRIP[1] + margin))
    cols = road.heights.shape[1]
    grid = np.concatenate([road.position(np.linspace(0, 1, cols))[k], road.heights[k][..., None]], -1)
    i = np.arange(len(k) * cols).reshape(len(k), cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    made = markings.Surface.__new__(markings.Surface)
    made.dem, made.origin = dem, origin
    made.sheets = [markings.Surface.sheet(grid.reshape(-1, 3), np.concatenate([np.c_[a, c, b], np.c_[a, d, c]]))]
    return made


def strip(road, dem, origin=ORIGIN, lift=0.02):
    ends = [road.right[int(np.argmin(abs(road.s - s)))] for s in STRIP]
    line = resample(np.array(ends), 0.25)[STRIP_TRIM[0] : -STRIP_TRIM[1]]
    way = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
    across = np.array([-way[1], way[0]])
    middle = road.centre[int(np.argmin(abs(road.s - np.mean(STRIP))))]
    if across @ (middle - ends[0]) < 0:
        across = -across
    reach = np.array([0.0, STRIP_WIDE / 2, STRIP_WIDE]) + 0.12 - STRIP_OUT
    grid = line[:, None] + across * reach[None, :, None]
    flat = grid.reshape(-1, 2)
    p = to_track(np.c_[flat, surface(road, dem, origin).height(flat) + lift], origin)
    along = np.arange(len(line)) * 0.25 / STRIP_TILE
    uv = np.stack(np.broadcast_arrays(along[:, None], ((reach - reach[0]) / STRIP_WIDE)[None]), -1).reshape(-1, 2)
    i = np.arange(len(p)).reshape(len(line), len(reach))
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
    return p, uv, np.tile(UP, (len(p), 1)), t


def nango(road, dem, origin=ORIGIN, rows=()):
    rails = [curved_rail(dem, *joined(road, dem, rows, line, origin), origin) for line in (WEST, EAST)]
    posts = ground(dem, CHAIN, origin)
    posts[:, 1] = posts[:, 1].max()
    floor = posts[0, 1]
    made = {"rail": rails, "nango_strip": [strip(road, dem, origin)]}
    stand = ground(dem, STAND, origin)[0]
    for name, parts in barricade(np.array([stand[0], floor, stand[2]]), NORTH).items():
        made.setdefault(name, []).extend(parts)
    marker = ground(dem, MARKER, origin)[0]
    made["orange"] += [tube([p - UP * 0.1, p + UP * 0.98, p + UP * 1.01], [0.07, 0.07, 0.03], 12) for p in posts]
    made["orange"].append(tube([marker - UP * 0.4, np.array([marker[0], floor + 0.85, marker[2]]), np.array([marker[0], floor + 0.88, marker[2]])], [0.045, 0.045, 0.02], 10))
    made["concrete"] = [box(p - UP * 0.2, NORTH, (0.36, 0.4, 0.36)) for p in posts]
    f = np.linspace(0, 1, 15)[:, None]
    made["steel"] = [pipe(posts[0] * (1 - f) + posts[1] * f + UP * (0.74 - 1.1 * f * (1 - f)), 0.013)]

    foot = ground(dem, NOTICE, origin)[0]
    look = (ground(dem, FACE, origin)[0] - foot) * [1, 0, 1]
    look = look / np.linalg.norm(look)
    right = np.cross(UP, look)
    foot = np.array([foot[0], floor, foot[2]])
    made["nango"] = [sheet(foot - right * 0.68 + look * 0.06, foot + right * 0.68 + look * 0.06, 1.2, 2.25, look)]
    made["steel"] += [box(foot + right * x - UP * 1.8, right, (0.12, 3.95, 0.07)) for x in (-0.42, 0.42)]
    made["steel"].append(box(foot + UP * 1.2 + look * 0.04, right, (1.36, 1.05, 0.03)))

    a, b = ground(dem, GATE, origin)
    for name, parts in gate(a, b, NORTH).items():
        made.setdefault(name, []).extend(parts)
    foot = ground(dem, CLOSED, origin)[0]
    front, back = board(foot + UP * 0.66 + NORTH * 0.14, NORTH, 0.9, 1.3, 3.0, 0.2)
    made["nango_closed"] = [front]
    made["steel"].append(back)
    for spot, name, wide, high, low, roll in SMALL:
        foot = ground(dem, spot, origin)[0]
        front, back = board(foot + UP * (low + high / 2), NORTH, wide, high, roll, 0.04)
        made[name] = [front]
        made["steel"] += [back, tube([foot - UP * 0.3, foot + UP * (low + high * 0.6)], [0.024, 0.024], 8)]
    return {name: join(parts) for name, parts in made.items()}


def cloud(seed, shape, scale):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), scale, mode="wrap")
    return f / f.std()


def evened(path, size, mean):
    a = np.asarray(Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)).astype(float)
    return a / a.mean((0, 1)) * np.array(mean, float)


def grass_track(folder, size=(512, 1024)):
    grass = evened(folder / "leafy_grass" / "Diffuse.jpg", (size[1], size[1]), (72, 90, 50))[:, : size[0]]
    soil = evened(folder / "forest_ground_04" / "Diffuse.jpg", (size[1], size[1]), (118, 104, 78))[:, : size[0]]
    shape = size[::-1]
    u = (np.arange(size[0]) + 0.5) / size[0]
    wander = 0.02 * cloud(71, (size[1], 1), (60, 0))
    ruts = sum(np.exp(-(((u[None] - at - wander) / 0.06) ** 2)) for at in (0.33, 0.67))
    thin = np.clip(ruts * (0.5 + 0.22 * cloud(72, shape, 14)) + 0.1 * cloud(73, shape, 30), 0, 0.8)
    rim = np.clip(np.minimum(u, 1 - u) / 0.1, 0, 1)[None]
    thin = (thin * rim)[..., None]
    shade = (1 + 0.1 * cloud(74, shape, 50))[..., None]
    return Image.fromarray(np.clip((grass * (1 - thin) + soil * thin) * shade, 0, 255).astype(np.uint8))


def concrete_strip(size=(1024, 128)):
    shape = size[::-1]
    a = np.array([80.0, 79, 74]) * (1 + 0.05 * cloud(81, shape, 18) + 0.07 * cloud(82, shape, 1.2))[..., None]
    y, x = np.mgrid[: size[1], : size[0]]
    for cx, cy in ((250, 60), (770, 70)):
        lid = np.clip(1.5 - np.hypot(x - cx, y - cy) / 20, 0, 1)[..., None]
        a = a * (1 - lid * 0.75) + np.array([140.0, 139, 132]) * lid * 0.75
    for joint in (0, 512):
        a[:, joint : joint + 3] *= 0.7
    edge = np.minimum(y, size[1] - 1 - y)
    litter = np.clip((14 + 9 * cloud(83, shape, (2, 22)) - edge) / 8, 0, 1)[..., None] * 0.7
    a = a * (1 - litter) + np.array([138.0, 92, 62]) * (1 + 0.15 * cloud(84, shape, 2))[..., None] * litter
    moss = np.clip(0.5 * cloud(85, shape, 26) - 0.55, 0, 0.5)[..., None]
    return Image.fromarray(np.clip(a * (1 - moss) + np.array([96.0, 104, 70]) * moss, 0, 255).astype(np.uint8))


def pictures(font, folder):
    made = {"grasstrack": grass_track(folder), "nango_strip": concrete_strip()}
    blue, red, ink, white = (40, 84, 160), (190, 44, 40), (36, 36, 38), (222, 226, 226)

    image = Image.new("RGB", (512, 1024), white)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 511, 1023), outline=blue, width=16)
    draw.rectangle((16, 16, 495, 200), fill=blue)
    write(draw, font, "この先", (256, 110), 120, white, "heavy", "mm", 420)
    for i, letter in enumerate("通行止"):
        write(draw, font, letter, (256, 340 + 236 * i), 220, blue, "heavy", "mm", 400)
    made["nango_closed"] = weathered(image, 591, 0.05, 0.12, edge=0.3, specks=0.1, stain=0.3)

    image = Image.new("RGB", (256, 256), white)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 255, 255), outline=red, width=10)
    write(draw, font, "山火事", (128, 84), 84, red, "heavy", "mm", 216)
    write(draw, font, "注意", (128, 178), 84, red, "heavy")
    made["nango_fire"] = weathered(image, 592, 0.1, 0.2, edge=0.4, specks=0.2, stain=0.3)

    image = Image.new("RGB", (256, 256), (226, 178, 44))
    draw = ImageDraw.Draw(image)
    draw.rectangle((6, 6, 249, 249), outline=ink, width=8)
    write(draw, font, "落石", (128, 82), 84, ink, "heavy")
    write(draw, font, "注意", (128, 174), 84, ink, "heavy")
    made["nango_rock"] = weathered(image, 593, 0.2, 0.15, edge=0.5, specks=0.3, stain=0.2)

    image = Image.new("RGB", (256, 256), (168, 138, 92))
    draw = ImageDraw.Draw(image)
    for i, letter in enumerate("火気厳禁"):
        write(draw, font, letter, (128, 38 + 60 * i), 54, (58, 44, 34), "heavy", "mm", 80)
    made["nango_note"] = weathered(image, 594, 0.1, 0.3, edge=0.5, specks=0.3, stain=0.5)
    return made
