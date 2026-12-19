from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .landmarks import box, quad
from .mesh import dense_edge, inside_polygon, to_track
from .road import Road
from .scenery import join, tube

LINE = ((0, 1.5), (5, 0.35), (10, -0.75), (13.5, -1.9), (17, -3.6), (24, -8.1), (33.5, -14.8), (38.3, -17.8), (44, -20.0), (50, -21.4), (56.6, -22.7))
PAVED = 4.5
EASE = 14.0
LOT = ((33.6, -12.2), (35.6, 8.0), (33.0, 16.0), (28.0, 20.5), (17.0, 19.5), (11.2, 8.0), (10.6, 1.7), (17.0, -0.9), (24.0, -5.4))
HOUSE = ((9.0, 6.8), (-0.9, 8.4), (0.6, 18.4), (10.6, 16.8))
MONUMENT = (-0.3, -2.1)
STELE_FACES = (0.28, 0.96)
SHELF = ((-7.0, -0.9), (14.0, -4.6), (23.0, -9.8), (21.0, -13.0), (16.0, -12.5), (11.0, -12.0), (8.0, -7.0), (3.0, -5.0), (-2.0, -4.2))
YARDS = (
    ((-13.0, 1.5), (-9.5, 13.0), (-2.2, 14.0), (-1.2, 8.4), (10.6, 6.6), (10.6, 1.0), (0.0, 3.0), (-8.0, 2.0)),
    ((-4.0, -0.4), (13.0, -3.8), (13.0, -6.2), (2.0, -3.9), (-3.0, -2.8)),
)
GATE_AT = 37.5
GATE_WIDE, GATE_HIGH = 6.0, 5.0
MANHOLE = (-0.6, 1.4)
TOILET = (18.8, -10.2)
CHERRY = (15.0, -7.9)
ARCHES = ((11.6, -8.6), (13.2, -10.4))
STAIRS = ((-1.6, 14.6, 0.4), (-1.7, 16.0, 0.75), (-1.9, 17.0, 1.35), (-2.1, 18.0, 2.1), (-2.3, 19.2, 2.7))
EXIT = (9.0, -0.6)
SPOTS = ((17.0, 4.2), (18.4, 7.4), (21.8, 4.0), (23.2, 7.6))


def frame(road):
    if road.top is not None:
        return road.top
    i = int(np.argmin(abs(road.s)))
    ahead = road.centre[i] - road.centre[i + 8]
    ahead = ahead / np.hypot(*ahead)
    return road.centre[i], ahead, np.array([-ahead[1], ahead[0]]), float(road.heights[i].mean())


def world(road, points):
    at, ahead, left, _ = frame(road)
    p = np.asarray(points, float)
    return at + p[..., :1] * ahead + p[..., 1:2] * left


def smooth(k):
    k = np.clip(k, 0, 1)
    return k * k * (3 - 2 * k)


def settle_on_paving(road):
    top = frame(road)
    k = smooth(1 - road.s / EASE)[:, None]
    side = (road.left - road.right) / road.width[:, None]
    side *= np.where(side @ top[2] < 0, -1, 1)[:, None]
    centre = road.centre + side * LINE[0][1] * k
    half = (road.left - road.right) / road.width[:, None] * (road.width[:, None] * (1 - k) + PAVED * k) / 2
    return Road(centre, centre + half, centre - half, road.heights, road.filled, road.start, top, road.along)


def extend(road, step=0.5, settle=8.0, fall=0.03):
    road = settle_on_paving(road)
    line = np.asarray(LINE, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    t = np.arange(0, s[-1], step)
    fine = np.c_[np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])]
    pad = 2 * fine[0] - fine[12:0:-1]
    fine = gaussian_filter1d(np.vstack([pad, fine]), 6, axis=0, mode="nearest")[len(pad) :]
    fine = fine - (fine[0] - line[0]) * np.exp(-t / 4)[:, None]
    centre = world(road, fine)[1:]
    t = t[1:]
    way = np.gradient(np.vstack([road.centre[:1], centre]), axis=0)[1:]
    way /= np.hypot(*way.T)[:, None]
    k = smooth(t / settle)[:, None]
    old = (road.left[0] - road.right[0]) / road.width[0]
    side = old * (1 - k) + np.c_[way[:, 1], -way[:, 0]] * k
    side *= PAVED / 2 / np.hypot(*side.T)[:, None]
    level = road.heights[0].mean() - fall * np.maximum(t - 40, 0)
    heights = (road.heights[0] - road.heights[0].mean()) * (1 - k) + level[:, None]
    long = np.vstack([centre[::-1], road.centre])
    before = np.r_[0, np.cumsum(np.hypot(*np.diff(long[: len(t) + 1], axis=0).T))]
    return Road(
        long,
        np.vstack([(centre + side)[::-1], road.left]),
        np.vstack([(centre - side)[::-1], road.right]),
        np.vstack([heights[::-1], road.heights]),
        np.r_[np.ones(len(t), bool), road.filled],
        -float(before[-1]),
        road.top,
        np.r_[before[:-1], before[-1] + road.s],
    )


def pads(road):
    level = frame(road)[3]
    shapes = (("shelf", SHELF, 0.05), ("lot", LOT, 0.0), ("house", HOUSE, 0.02))
    return [{"name": n, "polygon": world(road, p), "z": level + up} for n, p, up in shapes]


def gravel(road):
    return [world(road, p) for p in (LOT, *YARDS)]


def cherry(road):
    return np.r_[world(road, CHERRY), 9.0]


def covered(points, areas, margin=0.0):
    hit = np.zeros(len(points), bool)
    for pad in areas:
        hit |= inside_polygon(points, pad["polygon"])
        if margin:
            rim = dense_edge(np.vstack([pad["polygon"], pad["polygon"][:1]]))
            hit |= cKDTree(rim).query(points)[0] < margin
    return hit


def flat_cloud(road):
    k = road.s < 0
    parts = [np.c_[road.centre[k], road.heights[k].mean(1)]]
    for pad in pads(road):
        low, high = pad["polygon"].min(0), pad["polygon"].max(0)
        g = np.stack(np.meshgrid(*(np.arange(a, b, 0.5) for a, b in zip(low, high))), -1).reshape(-1, 2)
        g = g[inside_polygon(g, pad["polygon"])]
        parts.append(np.c_[g, np.full(len(g), pad["z"])])
    return np.concatenate(parts)


def forest(road, dem, seed=31, spacing=3.4):
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(-15, 100, spacing), np.arange(-70, 70, spacing)), -1).reshape(-1, 2)
    spots = world(road, g + rng.uniform(-1.2, 1.2, g.shape))
    reach, _ = cKDTree(road.centre).query(spots)
    unknown = np.isnan(dem.sample(*spots.T))
    good = unknown & (reach > 5.5) & (reach < 39) & ~covered(spots, pads(road), 2.5)
    return np.c_[spots[good], np.where(rng.random(good.sum()) < 0.2, rng.uniform(7, 11, good.sum()), rng.uniform(17, 25, good.sum()))]


class Place:
    def __init__(self, road, at, towards, origin, z=None):
        a, b = world(road, at), world(road, np.add(at, towards))
        z = frame(road)[3] if z is None else z
        self.foot, tip = to_track(np.array([[*a, z], [*b, z]]), origin)
        self.x = (tip - self.foot) / np.linalg.norm(tip - self.foot)
        self.y = np.cross([0.0, 1.0, 0.0], self.x)

    def at(self, x, y, z=0.0):
        return self.foot + self.x * x + self.y * y + np.array([0.0, z, 0.0])

    def box(self, x, y, z, wide, deep, high, slope=0.0, scale=1.0):
        p, uv, n, t = box(self.at(x, y, z), self.x, (wide, high, deep))
        p = p + np.outer((p - self.at(x, y, z)) @ self.y * slope, [0.0, 1.0, 0.0])
        return p, uv / scale, n, t

    def board(self, x, y, z, wide, high, away):
        s = np.sign(away)
        a, b = self.at(x - s * wide / 2, y, z), self.at(x + s * wide / 2, y, z)
        up = np.array([0.0, high, 0.0])
        face = quad([a, b, b + up, a + up], double=False)
        return face if face[2][0] @ self.y * s > 0 else quad([b, a, a + up, b + up], double=False)


def stone(centre, size, seed, square=1.0, rough=0.1, turn=0.0, rows=9, columns=14):
    rng = np.random.default_rng(seed)
    v, u = np.meshgrid(np.linspace(0, np.pi, rows), np.linspace(0, 2 * np.pi, columns + 1), indexing="ij")
    d = np.stack([np.sin(v) * np.cos(u), np.cos(v), np.sin(v) * np.sin(u)], -1)
    bumps = sum(a * np.sin(d @ k + f) for a, k, f in zip((1, 0.7, 0.5), rng.normal(0, 1, (3, 3)) * [[2], [4], [7]], rng.uniform(0, 6, 3)))
    p = np.sign(d) * np.abs(d) ** square * (1 + rough * bumps[..., None]) * np.asarray(size) / 2
    c, s = np.cos(turn), np.sin(turn)
    p = p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n[0], n[-1] = [0, 1, 0], [0, -1, 0]
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n *= np.where((n * p).sum(-1, keepdims=True) < 0, -1, 1)
    i = np.arange(rows * (columns + 1)).reshape(rows, -1)
    q = [i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]
    t = np.concatenate([np.stack([q[0], q[1], q[2]], -1), np.stack([q[0], q[2], q[3]], -1)])
    flat = p.reshape(-1, 3)
    face = np.cross(flat[t[:, 1]] - flat[t[:, 0]], flat[t[:, 2]] - flat[t[:, 0]])
    back = (face * flat[t].mean(1)).sum(1) < 0
    t[back] = t[back][:, ::-1]
    solid = np.linalg.norm(face, axis=1) > 1e-9
    uv = np.stack([u * max(size[0], size[2]) / 2, v * size[1] / 2], -1).reshape(-1, 2)
    return flat + centre, uv, n.reshape(-1, 3), t[solid]


OUTLINE = np.array([(-82, 0), (-90, 60), (-115, 120), (-112, 190), (-98, 270), (-75, 325), (-30, 365), (15, 390), (45, 370), (80, 320), (107, 270), (112, 180), (115, 130), (95, 60), (87, 0)]) * 0.0048


def slab(spot, outline, low, deep, away):
    wide, high = np.ptp(outline, axis=0)
    flat, uv, normal, _ = spot.board(0, 0, low, wide, high, away)
    share = np.c_[(outline[:, 0] - outline[:, 0].min()) / wide, (outline[:, 1] - outline[:, 1].min()) / high]
    share = np.vstack([share.mean(0), share])
    def lay(corner):
        return corner[0] + np.outer(share[:, 0], corner[1] - corner[0]) + np.outer(share[:, 1], corner[3] - corner[0])
    n, count = normal[0], len(outline)
    ring = np.arange(count)
    fan = np.c_[np.zeros(count, int), ring + 1, (ring + 1) % count + 1]
    front = lay(flat) + n * deep / 2
    if np.cross(front[fan[0, 1]] - front[0], front[fan[0, 2]] - front[0]) @ n < 0:
        fan = fan[:, ::-1]
    face = front, lay(uv), np.tile(n, (count + 1, 1)), fan
    back = front - n * deep, lay(uv), np.tile(-n, (count + 1, 1)), fan[:, ::-1]
    sides = []
    for i in range(count):
        a, b = front[i + 1], front[(i + 1) % count + 1]
        side = quad([a, b, b - n * deep, a - n * deep], double=False)
        if side[2][0] @ ((a + b) / 2 - front[0]) < 0:
            side = quad([b, a, a - n * deep, b - n * deep], double=False)
        sides.append(side)
    return face, join([back, *sides])


def monument(road, origin=ORIGIN):
    along = (STELE_FACES[1], -STELE_FACES[0])
    spot = Place(road, MONUMENT, along, origin)
    out = to_track(np.r_[world(road, np.add(MONUMENT, STELE_FACES)), 0.0][None], origin)[0] - spot.foot
    f = 1 if out @ spot.y > 0 else -1
    turn = np.arctan2(-spot.x[2], spot.x[0])
    rng = np.random.default_rng(4)
    rocks = [stone(spot.at(0, 0, 0.2), (2.3, 0.85, 1.75), 1, 0.6, 0.03, turn)]
    for k, a in enumerate(np.linspace(0, 2 * np.pi, 15)[:-1]):
        size = rng.uniform(0.35, 0.65, 3) * [1.1, 0.75, 0.8]
        rocks.append(stone(spot.at(np.cos(a) * 1.05, np.sin(a) * 0.78, rng.uniform(0.1, 0.35)), size, 10 + k, 0.8, 0.07, rng.uniform(0, 3)))
    plinth = stone(spot.at(0, 0, 0.82), (1.7, 0.6, 0.85), 2, 0.45, 0.045, turn)
    face, rest = slab(spot, OUTLINE, 1.06, 0.2, f)
    return {"granite": join([*rocks, plinth, rest]), "stele": face}


def table(part, x, y, long=1.8):
    made = [part(x, y, 0.66, long, 0.75, 0.07)]
    made += [part(x + e * long * 0.36, y, 0.05, 0.12, 0.6, 0.6) for e in (-1, 1)]
    for d in (-0.72, 0.72):
        made += [part(x, y + d, 0.38, long, 0.28, 0.07)]
        made += [part(x + e * long * 0.36, y + d, 0.02, 0.18, 0.2, 0.36) for e in (-1, 1)]
    return made


def teahouse(road, origin=ORIGIN):
    corners = np.asarray(HOUSE, float)
    home = Place(road, corners.mean(0), corners[0] - corners[1], origin)
    front = home.at(0, 1) - home.at(0, 0)
    road_way = to_track(np.r_[world(road, (5.0, 0.0)), 0.0][None], origin)[0] - home.foot
    f = 1 if front @ road_way > 0 else -1

    def part(x, y, z, wide, deep, high, slope=0.0):
        return home.box(x, -f * y, z, wide, deep, high, -f * slope)

    posts = [part(x, y, 0.0, 0.14, 0.14, 2.45 + (y + 4.7) * 0.1) for x in (-4.6, -1.5, 1.6, 4.6) for y in (-4.7, -2.2)]
    beams = [part(x, -2.4, 2.5, 0.1, 4.9, 0.12, 0.1) for x in np.arange(-4.6, 4.7, 1.15)]
    beams += [part(0, y, 2.34 + (y + 4.7) * 0.1, 9.5, 0.12, 0.16) for y in (-4.7, -2.2)]
    tables = [t for x in (-3.4, -1.0, 1.4, 3.6) for t in table(part, x, -2.6)]
    tables += [t for x in (-3.1, 0.6) for t in table(part, x, -7.0, 3.2)]
    shelf = part(0.8, -0.2, 0.95, 6.6, 0.4, 0.05)
    plank = part(0.7, -0.75, 2.08, 4.1, 0.07, 0.56)
    flags = [(-3.2, -5.0), (4.3, -5.0)]
    poles = [part(x, y, 0.0, 0.04, 0.04, 2.6) for x, y in flags]
    return {
        "wood": join([*posts, *beams, *tables, shelf, plank, *poles]),
        "bluewall": join([part(0.8, 2.4, 0.0, 7.0, 4.6, 3.05)]),
        "teawindow": join([home.board(x, f * -0.08, 1.02, 1.5, 1.2, f) for x in (-1.6, 0.0, 1.6, 3.2)]),
        "roofing": join([part(0, -2.35, 2.62, 10.0, 5.3, 0.06, 0.1), part(5.4, 3.6, 2.7, 1.6, 3.2, 0.06, 0.02)]),
        "redroof": join([part(0.8, 1.0, 3.5, 7.8, 2.5, 0.07, 0.4), part(0.8, 3.8, 3.5, 7.8, 3.4, 0.07, -0.28)]),
        "teasign": home.board(0.7, f * 0.8, 2.08, 4.1, 0.56, f),
        "nobori": join([home.board(x + 0.26, -f * y + d * 0.01, 0.75, 0.45, 1.75, d) for x, y in flags for d in (1, -1)]),
        "concrete": join([part(0, 0.2, -0.5, 9.6, 9.6, 0.54), part(-3.6, 2.5, 0.0, 1.7, 3.2, 2.5)]),
    }


def run(road, a, b, origin, high, deep, sink=0.5, scale=1.0, shift=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    long = np.hypot(*(b - a))
    line = Place(road, (a + b) / 2, b - a, origin)
    return line.box(0, shift, -sink, long, deep, high + sink, scale=scale)


def beside(road, near, far, gap):
    s = np.arange(near, far, 2.0)
    i = np.array([np.argmin(abs(road.s + x)) for x in (*s, far)])
    at, ahead, left, _ = frame(road)
    edge = np.where((((road.left[i] - road.right[i]) @ left) > 0)[:, None], road.left[i], road.right[i])
    out = edge - road.centre[i]
    edge = edge + out / np.hypot(*out.T)[:, None] * gap - at
    return np.c_[edge @ ahead, edge @ left]


def kerbs(road, origin=ORIGIN):
    low, wall = beside(road, 0.0, 9.0, 0.25), beside(road, 17.5, 35.5, 0.45)
    near = [run(road, a, b, origin, 0.13, 0.18) for a, b in pairwise(low)]
    near += [run(road, a, b, origin, 0.38, 0.32) for a, b in pairwise(wall)]
    posts = [Place(road, p, (1, 0), origin).box(0, 0, 0, 0.12, 0.12, 1.15) for p in wall[::2]]
    post = Place(road, (-1.4, 4.6), (1, 0), origin)
    posts.append(tube([post.at(0, 0, 0.2), post.at(-0.12, 0, 1.35)], [0.07, 0.07], 10))
    foot = stone(post.at(0, 0, 0.08), (0.75, 0.5, 0.65), 33, 0.7, 0.06)
    corner = np.asarray(LOT[0], float) + (0.3, 0.1)
    back = [run(road, corner, corner + (0.9, 9.2), origin, 1.5, 0.5, scale=3.0)]
    cones = [cone(Place(road, p, (1, 0), origin)) for p in ((17.2, -0.2), (12.4, 7.6))]
    return {"concrete": join(near), "wood": join(posts), "granite": foot, "masonry": join(back), "orange": join(cones)}


def cone(spot):
    body = tube([spot.at(0, 0, 0.03), spot.at(0, 0, 0.7)], [0.15, 0.03], 10)
    return join([body, spot.box(0, 0, 0, 0.36, 0.36, 0.04)])


def pass_gate(road, origin=ORIGIN):
    i = int(np.argmin(abs(road.s + GATE_AT)))
    at, ahead, left, _ = frame(road)
    way = road.centre[i] - road.centre[i + 2]
    local = np.array([(road.centre[i] - at) @ ahead, (road.centre[i] - at) @ left])
    across = np.array([-way[1], way[0]])
    spot = Place(road, local, (across @ ahead, across @ left), origin, float(road.heights[i].mean()))
    towards = to_track(np.r_[road.centre[i + 4], 0.0][None], origin)[0] - spot.foot
    f = 1 if towards @ spot.y > 0 else -1
    half = GATE_WIDE / 2
    steel = [tube([spot.at(x, 0, -0.5), spot.at(x, 0, GATE_HIGH)], [0.075, 0.075], 12) for x in (-half, half)]
    steel += [tube([spot.at(-half, 0, z), spot.at(half, 0, z)], [0.035, 0.035], 8) for z in (GATE_HIGH - 0.5, GATE_HIGH - 0.12)]
    for side in (-1, 1):
        inner, outer = side * 0.05, side * (half - 0.1)
        mid, wide = (inner + outer) / 2, abs(outer - inner)
        steel += [spot.box(mid, 0, z, wide, 0.05, 0.05) for z in (0.12, 1.2)]
        steel += [spot.box(x, 0, 0.12, 0.05, 0.05, 1.08) for x in (inner, outer)]
        steel += [spot.box(x, 0, 0.15, 0.018, 0.018, 1.0) for x in np.arange(mid - wide / 2 + 0.13, mid + wide / 2 - 0.05, 0.13)]
        steel.append(tube([spot.at(side * half, 0, 2.5), spot.at(inner, 0, 1.22)], [0.008, 0.008], 5))
    x0 = half + 2.4
    side = -1 if (spot.at(1, 0) - spot.at(0, 0)) @ (to_track(np.r_[world(road, (20.0, 5.0)), 0.0][None], origin)[0] - spot.foot) > 0 else 1
    steel += [tube([spot.at(side * (x0 + d), 0, -0.6), spot.at(side * (x0 + d), 0, 2.3)], [0.03, 0.03], 8) for d in (-0.8, 0.8)]
    return {
        "steel": join(steel),
        "passboard": join([spot.board(0, d * 0.05, GATE_HIGH - 0.6, 5.0, 0.55, d) for d in (1, -1)]),
        "roadinfo": spot.board(side * 1.33, f * 0.05, 0.08, 0.82, 1.12, f),
        "whiteboard": join([spot.board(x, f * 0.045, 0.78, 0.42, 0.3, f) for x in (-side * 0.5, side * 0.4)]),
        "notice": join([spot.board(side * x0, d * 0.04, 0.85, 2.2, 1.9, d) for d in (1, -1)]),
    }


def facing(road, at, origin):
    spot = Place(road, at, (1, -0.45), origin)
    i = int(np.argmin(np.hypot(*(road.centre - world(road, at)).T)))
    out = to_track(np.r_[road.centre[i], 0.0][None], origin)[0] - spot.foot
    return spot, 1 if out @ spot.y > 0 else -1


def toilet(road, origin=ORIGIN):
    spot, f = facing(road, TOILET, origin)
    turn = np.arctan2(-spot.x[2], spot.x[0])
    body = stone(spot.at(0, 0, 1.1), (2.5, 2.9, 1.9), 41, 0.3, 0.012, turn, 13, 28)
    body[0][:, 1] = np.clip(body[0][:, 1], spot.foot[1], spot.foot[1] + 2.3)
    return {
        "stump": body,
        "toiletdoor": join([spot.board(x, f * 1.0, 0.12, 0.72, 1.75, f) for x in (-0.6, 0.6)]),
        "wood": spot.box(0, f * 1.2, 0.0, 0.36, 0.36, 0.75),
        "concrete": spot.box(0, f * 0.35, -0.5, 2.9, 2.6, 0.6),
    }


def trail(road, origin=ORIGIN):
    arches = []
    for at in ARCHES:
        spot = Place(road, at, (0.8, 0.6), origin)
        a = np.linspace(0, np.pi, 9)
        way = [spot.at(-0.35, 0, -0.3), *(spot.at(-0.35 * np.cos(t), 0, 0.5 + 0.3 * np.sin(t)) for t in a), spot.at(0.35, 0, -0.3)]
        arches.append(tube(way, [0.055] * len(way), 10))
    steps, way = [], np.asarray(STAIRS, float)
    level = frame(road)[3]
    for t in np.linspace(0, 1, 15):
        x, y, z = (np.interp(t * (len(way) - 1), range(len(way)), way[:, k]) for k in range(3))
        steps.append(Place(road, (x, y), (1, 0), origin, level + z).box(0, 0, -0.3, 1.5, 0.34, 0.36))
    return {"orange": join(arches), "wood": join(steps)}


def manhole(road, origin=ORIGIN):
    at = world(road, MANHOLE)
    i = int(np.argmin(np.hypot(*(road.centre - at).T)))
    return {"manhole": cover(road, i, float((at - road.centre[i]) @ (road.left[i] - road.right[i]) / road.width[i]), 0.5, origin)}


def cover(road, i, shift, radius, origin=ORIGIN, count=24):
    way = (road.left[i] - road.right[i]) / road.width[i]
    a = np.linspace(0, 2 * np.pi, count + 1)[:-1]
    ring = np.vstack([[0, 0], np.c_[np.cos(a), np.sin(a)]])
    flat = road.centre[i] + way * shift + ring * radius
    j = cKDTree(road.centre).query(flat)[1]
    share = ((flat - road.right[j]) * (road.left[j] - road.right[j])).sum(1) / road.width[j] ** 2
    z = road.surface(share)[j, np.arange(len(j))] + 0.015
    ids = np.arange(count)
    p = to_track(np.c_[flat, z], origin)
    tris = np.c_[np.zeros(count, int), ids + 1, (ids + 1) % count + 1]
    if np.cross(p[tris[0, 1]] - p[0], p[tris[0, 2]] - p[0])[1] < 0:
        tris = tris[:, ::-1]
    return p, ring / 2 + 0.5, np.tile([0.0, 1.0, 0.0], (len(p), 1)), tris


def parking_spots(road, count, origin=ORIGIN, lift=0.5):
    level = frame(road)[3]
    out = []
    for at in SPOTS[:count]:
        here, there = to_track(np.c_[world(road, [at, EXIT]), [level, level]], origin)
        out.append((here + [0, lift, 0], there - here))
    return out


PARTS = {"pass_gate": pass_gate, "teahouse": teahouse, "monument": monument, "kerbs": kerbs, "toilet": toilet, "trail": trail, "manhole": manhole}
