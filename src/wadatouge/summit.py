from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import seat
from .grid import ORIGIN
from .landmarks import box, quad
from .mesh import dense_edge, inside_polygon, to_track
from .road import Road
from .scenery import join, spar, tube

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
GATE_BOARD = GATE_WIDE / 2 + 2.4
GATE_SHUT = 130.0
MANHOLE = (-0.6, 1.4)
TOILET = (18.8, -10.2)
CHERRY = (15.0, -7.9)
ARCHES = ((10.9, -8.9), (13.8, -10.0))
WAY = (
    (14.13, -4.78, 0.0, 4.6), (13.3, -6.95, 0.0, 3.6), (12.35, -9.45, 0.04, 3.2), (11.6, -12.5, 0.1, 3.2), (11.5, -16.0, 0.3, 3.2), (11.3, -20.0, 0.7, 3.2), (11.0, -26.0, 1.4, 3.2),
    (10.9, -32.0, 2.1, 3.2), (11.4, -38.0, 2.8, 3.2), (13.0, -44.0, 3.5, 3.2), (16.0, -49.0, 4.2, 3.2), (20.0, -52.5, 4.8, 3.2), (24.5, -54.0, 5.3, 3.2), (28.0, -54.5, 5.7, 3.2),
)
WAY_GATE, WAY_CUT, WAY_WIDE, WAY_DEEP = 2, 13, 5, 6
WAY_LIFT = 0.1
HOLLOW = (3.0, 12.0)
WALL_GAP = (27.5, 31.5)
BANK = (-12.0, 12.5)
BANK_AT = 39.6
BANK_HIGH = (1.2, 0.35)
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


def rounded(polygon, times=2):
    p = np.asarray(polygon, float)
    for _ in range(times):
        q = np.roll(p, -1, axis=0)
        p = np.stack([p * 0.75 + q * 0.25, p * 0.25 + q * 0.75], 1).reshape(-1, 2)
    return p


def gravel(road):
    return [world(road, rounded(p)) for p in (LOT, *YARDS)]


def rims(road):
    return [{"name": "gravel", "polygon": p, "z": None} for p in gravel(road)]


def lane(step=0.5):
    knots = np.asarray(WAY, float)
    reach = np.r_[0, np.cumsum(np.hypot(*np.diff(knots[:, :2], axis=0).T))]
    t = np.arange(0, reach[-1] + step / 2, step)
    raw = np.stack([np.interp(t, reach, column) for column in knots.T], 1)
    fine = gaussian_filter1d(raw[:, :3], 2, axis=0, mode="nearest")
    fine -= (fine[0] - raw[0, :3]) * np.exp(-t / 2)[:, None]
    way = np.gradient(fine[:, :2], axis=0)
    way /= np.hypot(*way.T)[:, None]
    return fine[:, :2], np.c_[-way[:, 1], way[:, 0]], fine[:, 2], raw[:, 3] / 2, [min(round(reach[k] / step), len(t) - 1) for k in (WAY_GATE, WAY_CUT, WAY_WIDE, WAY_DEEP)]


def benches(road, left=3.0, right=2.2, lead=3, wide=4.6):
    flat, side, rise, _, (gate, last, broad, deep) = lane()
    level = frame(road)[3]
    out = []
    for a, b in pairwise([*range(deep, last, 8), last]):
        k = np.arange(a, b + 1)
        shape = np.vstack([flat[k] + side[k] * (wide + 1.0), (flat[k] - side[k] * (wide + 1.0))[::-1]])
        out.append({"name": f"forest hollow {a}", "polygon": world(road, shape), "z": level + rise[b] + HOLLOW[0], "walled": True, "fill": 0.0, "blend": HOLLOW[1]})
    for a, b in pairwise(range(gate, last + 1, 2)):
        far = a >= broad
        to_left, to_right = (wide, wide) if far else (left, right)
        shape = [flat[a] + side[a] * to_left, flat[b] + side[b] * to_left, flat[b] - side[b] * to_right, flat[a] - side[a] * to_right]
        pad = {"name": f"forest way {a}", "polygon": world(road, shape), "z": level + rise[min(a + lead, last)] + WAY_LIFT - 0.01, "walled": True, "fill": 0.0}
        out.append({**pad, "blend": 4.5} if far else pad)
    spot, across, side, high = gate_side(road)
    board = spot + across * side * GATE_BOARD
    back = np.array([-across[1], across[0]])
    shape = [board + across * a * 1.7 + back * b for a, b in ((-1, -1.3), (1, -1.3), (1, 1.3), (-1, 1.3))]
    out.append({"name": "gate board", "polygon": world(road, shape), "z": high + 0.03, "walled": True, "fill": 0.0})
    return out


def gate_side(road):
    i = int(np.argmin(abs(road.s + GATE_AT)))
    at, ahead, left, _ = frame(road)
    way = road.centre[i] - road.centre[i + 2]
    across = np.array([-way[1], way[0]]) / np.hypot(*way)
    spot = np.array([(road.centre[i] - at) @ ahead, (road.centre[i] - at) @ left])
    across = np.array([across @ ahead, across @ left])
    side = -1 if across @ (np.array([20.0, 5.0]) - spot) > 0 else 1
    return spot, across, side, float(road.heights[i].mean())


def rest(road, at, lift=0.0):
    here = world(road, at)
    return float(np.ravel(seat.level(here[0], here[1], frame(road)[3]))[0]) + lift


def split(points, tris, shape, reach, snap):
    corner = points[:, :2][tris]
    near = ((corner > shape.min(0) - reach) & (corner < shape.max(0) + reach)).all((1, 2))
    used = np.unique(tris[near])
    if not len(used):
        return points, tris
    rim = cKDTree(dense_edge(np.vstack([shape, shape[:1]]), 0.05))

    def deep(spots):
        return rim.query(spots)[0] * np.where(inside_polygon(spots, shape), -1, 1)

    depth = np.zeros(len(points))
    depth[used] = deep(points[used, :2])
    depth[abs(depth) < snap] = 0.0
    sign = np.sign(depth)[tris]
    cut = near & (sign.max(1) > 0) & (sign.min(1) < 0)
    if not cut.any():
        return points, tris
    ends = np.concatenate([tris[cut][:, [k, (k + 1) % 3]] for k in range(3)])
    ends = np.unique(np.sort(ends[depth[ends[:, 0]] * depth[ends[:, 1]] < 0], axis=1), axis=0)
    ends = np.where((depth[ends[:, 0]] < 0)[:, None], ends, ends[:, ::-1])
    low, high = np.zeros(len(ends)), np.ones(len(ends))
    for _ in range(10):
        share = (low + high) / 2
        out = deep(points[ends[:, 0], :2] * (1 - share[:, None]) + points[ends[:, 1], :2] * share[:, None]) > 0
        low, high = np.where(out, low, share), np.where(out, share, high)
    share = ((low + high) / 2)[:, None]
    fresh = points[ends[:, 0]] * (1 - share) + points[ends[:, 1]] * share
    joints = {(min(a, b), max(a, b)): len(points) + k for k, (a, b) in enumerate(ends.tolist())}
    made = []
    for tri, mark in zip(tris[cut].tolist(), sign[cut]):
        k = next(k for k in range(3) if mark[k] != 0 and mark[k - 1] != mark[k] and mark[k - 2] != mark[k])
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        ab, ac = (x if s == 0 else joints[min(a, x), max(a, x)] for x, s in ((b, mark[(k + 1) % 3]), (c, mark[(k + 2) % 3])))
        made += [t for t in ((a, ab, ac), (ab, b, c), (ab, c, ac)) if len(set(t)) == 3]
    return np.vstack([points, fresh]), np.vstack([tris[~cut], made])


def trimmed(road, points, tris, reach=1.0, snap=0.04):
    points, tris = np.asarray(points, float), np.asarray(tris)
    for shape in gravel(road):
        points, tris = split(points, tris, shape, reach, snap)
    return points, tris


def clearings(road, half=2.0):
    flat, side, *_ = lane()
    way = np.vstack([flat + side * half, (flat - side * half)[::-1]])
    apron = [(35.0, BANK[0] - 0.5), (BANK_AT, BANK[0] - 0.5), (BANK_AT, BANK[1] + 0.5), (35.0, BANK[1] + 0.5)]
    return [{"polygon": world(road, way)}, {"polygon": world(road, apron)}]


def roadward(road, at):
    here = world(road, at)
    out = road.centre[int(np.argmin(np.hypot(*(road.centre - here).T)))] - here
    _, ahead, left, _ = frame(road)
    return np.array([out @ ahead, out @ left]) / np.hypot(*out)


def band(a, b, ua, ub, towards):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, k = len(a), np.arange(len(a) - 1)
    p = np.vstack([a, b])
    t = np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]])
    towards = np.broadcast_to(np.asarray(towards, float), (n, 3))
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    back = (face * towards[t[:, 0] % n]).sum(1) < 0
    t[back] = t[back][:, ::-1]
    normal = np.cross(np.gradient(a, axis=0), b - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    normal *= np.where((normal * towards).sum(1, keepdims=True) < 0, -1, 1)
    return p, np.vstack([ua, ub]), np.vstack([normal, normal]), t


def toe(road, dem, rise=0.15, step=1.0):
    y = np.arange(BANK[0], BANK[1] + step / 2, step)
    if dem is None:
        return np.c_[np.full(len(y), BANK_AT), y]
    x = np.arange(35.0, 46.0, 0.25)
    spots = world(road, np.stack(np.meshgrid(x, y), -1).reshape(-1, 2))
    high = np.nan_to_num(dem.sample(spots[:, 0], spots[:, 1]).reshape(len(y), len(x)) - frame(road)[3], nan=0.0) >= rise
    at = np.where(high.any(1), x[np.argmax(high, axis=1)], BANK_AT)
    return np.c_[gaussian_filter1d(at, 1.5, mode="nearest"), y]


def bank(road, origin=ORIGIN, dem=None):
    line = toe(road, dem)
    level = frame(road)[3]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    high = BANK_HIGH[0] + (BANK_HIGH[1] - BANK_HIGH[0]) * np.clip((along / along[-1] - 0.55) / 0.45, 0, 1)
    way = np.gradient(line, axis=0)
    back = np.c_[way[:, 1], -way[:, 0]] / np.hypot(*way.T)[:, None]
    back *= np.where(back[:, :1] < 0, -1, 1)

    def ground(out):
        if dem is None:
            return high + out
        spots = world(road, line + back * out)
        return np.nan_to_num(dem.sample(spots[:, 0], spots[:, 1]) - level, nan=0.0)

    def ring(out, up):
        return to_track(np.c_[world(road, line + back * out), level + up], origin)

    foot, lip, rear = ring(0.0, np.full(len(line), -0.5)), ring(0.25, high), ring(0.55, high)
    slope = ring(1.1, np.maximum(ground(1.1) - 0.25, high))
    out = lip - rear
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    u = along[:, None]
    face = band(foot, lip, np.c_[u, np.full(len(u), 0.5)] / 3, np.c_[u, -high] / 3, out)
    ends = [quad([foot[k], lip[k], rear[k], rear[k] - [0.0, high[k] + 0.5, 0.0]]) for k in (0, -1)]
    cap = band(lip, rear, np.c_[u, np.zeros(len(u))], np.c_[u, np.full(len(u), 0.3)], [0.0, 1.0, 0.0])
    soil = band(rear, slope, np.c_[u, np.full(len(u), 0.55)] / 2.5, np.c_[u, np.full(len(u), 1.1)] / 2.5, [0.0, 1.0, 0.0])
    return {"v_kenchi_moss": join([face, *ends]), "concrete": cap, "litter": soil}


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
    along = cKDTree(world(road, lane()[0])).query(spots)[0]
    good = unknown & (reach > 5.5) & ((reach < 39) | (along < 26)) & ~covered(spots, pads(road), 2.5)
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


OUTLINE = np.array([(-87, 0), (-96, 36), (-110, 118), (-110, 190), (-92, 254), (-60, 317), (-5, 363), (43, 390), (76, 372), (103, 317), (114, 254), (108, 154), (90, 64), (67, 0)]) * 0.0048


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


def kerbs(road, origin=ORIGIN, dem=None):
    low, walls = beside(road, 0.0, 9.0, 0.25), [beside(road, 17.5, WALL_GAP[0], 0.45), beside(road, WALL_GAP[1], 35.5, 0.45)]
    near = [run(road, a, b, origin, 0.13, 0.18) for a, b in pairwise(low)]
    near += [run(road, a, b, origin, 0.38, 0.32) for wall in walls for a, b in pairwise(wall)]
    posts = []
    ends = [walls[0][0], walls[0][-1] + (walls[1][0] - walls[0][-1]) * 0.04, walls[1][0] - (walls[1][0] - walls[0][-1]) * 0.04]
    green = [Place(road, p, (1, 0), origin, rest(road, p)).box(0, 0, -0.3, 0.13, 0.13, 1.25) for p in ends]
    post = Place(road, (-1.4, 4.6), (1, 0), origin)
    posts.append(tube([post.at(0, 0, 0.2), post.at(-0.12, 0, 1.35)], [0.07, 0.07], 10))
    foot = stone(post.at(0, 0, 0.08), (0.75, 0.5, 0.65), 33, 0.7, 0.06)
    back = bank(road, origin, dem)
    gap = [walls[0][-1] + (walls[1][0] - walls[0][-1]) * share + roadward(road, walls[0][-1]) * 0.1 for share in (0.16, 0.84)]
    cones = [cone(Place(road, p, (1, 0), origin, rest(road, p, 0.01))) for p in ((17.2, -0.2), (12.4, 7.6), *gap)]
    row = [Place(road, p, (1, 0), origin, rest(road, p, 0.01)) for p in ((11.4, 10.6), (11.3, 9.0), (11.2, 7.4), (11.4, 5.8), (11.6, 4.3))]
    cones += [cone(p) for p in row]
    bars = [spar([row[k].at(0, 0, 0.62) for k in pair], 0.015, 8) for pair in ((1, 2), (3, 4))]
    stand, tip = Place(road, (2.5, 4.3), (1, 0), origin), Place(road, (8.3, 3.0), (1, 0), origin)
    pipes = [tube([stand.at(0, 0, -0.4), stand.at(0, 0, 1.75)], [0.04, 0.04], 10), spar([stand.at(-0.2, 0, 1.02), tip.at(0, 0, 1.05)], 0.03, 10), tube([tip.at(0, 0, -0.4), tip.at(0, 0, 1.1)], [0.04, 0.04], 10)]
    return {"steel": join(pipes), "wire": join(bars), "concrete": join([*near, back["concrete"]]), "paint_green": join(green), "v_tin_brown": join(posts), "cobble": foot, "v_kenchi_moss": back["v_kenchi_moss"], "litter": back["litter"], "orange": join(cones)}


def cone(spot):
    body = tube([spot.at(0, 0, 0.03), spot.at(0, 0, 0.7)], [0.15, 0.03], 10)
    return join([body, spot.box(0, 0, 0, 0.36, 0.36, 0.04)])


def bowed(face, rise=0.16, count=12):
    p, uv, n, _ = face
    share = np.linspace(0, 1, count + 1)[:, None]
    lift = rise * (1 - (2 * share - 1) ** 2) * [0.0, 1.0, 0.0]
    points = np.concatenate([p[a] * (1 - share) + p[b] * share + lift for a, b in ((0, 1), (3, 2))])
    spread = np.concatenate([uv[a] * (1 - share) + uv[b] * share for a, b in ((0, 1), (3, 2))])
    k, m = np.arange(count), count + 1
    tris = np.concatenate([np.c_[k, k + 1, k + m + 1], np.c_[k, k + m + 1, k + m]])
    if np.cross(points[1] - points[0], points[m + 1] - points[0]) @ n[0] < 0:
        tris = tris[:, ::-1]
    return points, spread, np.tile(n[0], (2 * m, 1)), tris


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
    steel += [spot.box(x, 0, GATE_HIGH - 0.72, 0.5, 0.04, 0.04) for x in (-half + 0.25, half - 0.25)]
    steel += [spot.box(x, 0, GATE_HIGH - 0.2, 0.5, 0.04, 0.04) for x in (-half + 0.25, half - 0.25)]
    steel += [tube([spot.at(x, 0, GATE_HIGH), spot.at(x, 0, GATE_HIGH + 0.02)], [0.085, 0.085], 12) for x in (-half, half)]
    for side in (-1, 1):
        inner, outer = side * 0.05, side * (half - 0.1)
        mid, wide = (inner + outer) / 2, abs(outer - inner)
        steel += [spot.box(mid, 0, z, wide, 0.05, 0.05) for z in (0.12, 1.2)]
        steel += [spot.box(x, 0, 0.12, 0.05, 0.05, 1.08) for x in (inner, outer)]
        steel += [spot.box(x, 0, 0.15, 0.018, 0.018, 1.0) for x in np.arange(mid - wide / 2 + 0.13, mid + wide / 2 - 0.05, 0.13)]
        steel.append(spar([spot.at(side * half, 0, 2.5), spot.at(inner, 0, 1.22)], [0.008, 0.008], 5))
    x0 = GATE_BOARD
    side = -1 if (spot.at(1, 0) - spot.at(0, 0)) @ (to_track(np.r_[world(road, (20.0, 5.0)), 0.0][None], origin)[0] - spot.foot) > 0 else 1
    steel += [tube([spot.at(side * (x0 + d), 0, -0.6), spot.at(side * (x0 + d), 0, 2.6)], [0.03, 0.03], 8) for d in (-0.4, 0.4)]
    steel += [tube([spot.at(-side * (half + 1.0 + d), 0, -0.6), spot.at(-side * (half + 1.0 + d), 0, 2.2)], [0.025, 0.025], 8) for d in (-0.3, 0.3)]
    return {
        "steel": join(steel),
        "passboard2": join([spot.board(0, d * 0.022, GATE_HIGH - 0.76, GATE_WIDE - 0.5, 0.62, d) for d in (1, -1)]),
        "wood": spot.box(0, 0, GATE_HIGH - 0.765, GATE_WIDE - 0.48, 0.04, 0.63),
        "roadinfo2": spot.board(-side * 1.5, f * 0.05, 0.08, 0.6, 1.2, f),
        "reserve": spot.board(-side * (half + 1.0), f * 0.05, 1.45, 0.8, 0.75, f),
        "whiteboard": join([spot.board(x, f * 0.045, 0.78, 0.42, 0.3, f) for x in (side * 0.5, side * 1.4)]),
        "limits": join([spot.board(side * x0, d * 0.04, 0.6, 1.6, 1.9, d) for d in (1, -1)]),
    }


def facing(road, at, origin):
    spot = Place(road, at, (1, -0.45), origin)
    i = int(np.argmin(np.hypot(*(road.centre - world(road, at)).T)))
    out = to_track(np.r_[road.centre[i], 0.0][None], origin)[0] - spot.foot
    return spot, 1 if out @ spot.y > 0 else -1


def manhole(road, origin=ORIGIN):
    at = world(road, MANHOLE)
    i = int(np.argmin(np.hypot(*(road.centre - at).T)))
    return {"manhole": cover(road, i, float((at - road.centre[i]) @ (road.left[i] - road.right[i]) / road.width[i]), 0.5, origin)}


def cover(road, i, shift, radius, origin=ORIGIN, count=24):
    way = (road.left[i] - road.right[i]) / road.width[i]
    a = np.linspace(0, 2 * np.pi, count + 1)[:-1]
    ring = np.vstack([[0, 0], np.c_[np.cos(a), np.sin(a)]])
    flat = road.centre[i] + way * shift + ring * radius
    probe = road.centre[i] + way * shift + np.vstack([ring * radius * m for m in (0.35, 0.7, 1.0)])
    z = road_height(road, probe)
    fit = np.c_[probe - probe[0], np.ones(len(probe))]
    plane = np.linalg.lstsq(fit, z, rcond=None)[0]
    proud = float((z - fit @ plane).max()) + 0.012
    ids = np.arange(count)
    p = to_track(np.c_[flat, np.c_[flat - probe[0], np.ones(len(flat))] @ plane + proud], origin)
    tris = np.c_[np.zeros(count, int), ids + 1, (ids + 1) % count + 1]
    if np.cross(p[tris[0, 1]] - p[0], p[tris[0, 2]] - p[0])[1] < 0:
        tris = tris[:, ::-1]
    return p, ring / 2 + 0.5, np.tile([0.0, 1.0, 0.0], (len(p), 1)), tris


def road_height(road, flat):
    j = np.clip(cKDTree(road.centre).query(flat)[1], 1, len(road.centre) - 2)
    ahead = road.centre[j + 1] - road.centre[j - 1]
    step = ((flat - road.centre[j]) * ahead).sum(1) / (ahead**2).sum(1) * 2
    k = np.arange(len(j))
    out = np.zeros(len(j))
    for near, weight in ((j - 1, np.clip(-step, 0, 1)), (j, 1 - np.clip(abs(step), 0, 1)), (j + 1, np.clip(step, 0, 1))):
        share = ((flat - road.right[near]) * (road.left[near] - road.right[near])).sum(1) / road.width[near] ** 2
        out += road.surface(share)[near, k] * weight
    return out


def parking_spots(road, count, origin=ORIGIN, lift=0.5):
    level = frame(road)[3]
    out = []
    for at in SPOTS[:count]:
        here, there = to_track(np.c_[world(road, [at, EXIT]), [level, level]], origin)
        out.append((here + [0, lift, 0], there - here))
    return out


PARTS = {"pass_gate": pass_gate, "kerbs": kerbs, "manhole": manhole}
