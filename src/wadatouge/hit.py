import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, grey_opening, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .landmarks import box
from .mesh import to_track
from .roadside import outward
from .slopes import grid_mesh
from .surface import Soup

CELL = 1.0
STEP = 0.1
GRAIN = 0.05
BAND = 1.4
LAYERS = 3
SLIM = 0.12
FLAT = 0.25
SINK = 0.3
JOINED = 0.22
SMALL = 1.5
LEDGE = 0.25
SHARE = 8000
HEIGHTS = np.array([0.15, 0.3, 0.6, 1.0, 1.4])
REACH = 6.0
WIDEST = 12
TURNS = np.deg2rad(np.arange(0.0, 180.0, 3.0))
UP = np.array([0.0, 1.0, 0.0])
FLOORS = ("1GROUND", "1ROAD", "1GRAVEL", "1SHOULDER", "1KERB", "1GRATE")


def whole(points, tris, least=1e-10):
    p, t = np.asarray(points, float), np.asarray(tris, int).reshape(-1, 3)
    if not len(t):
        return t
    area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    return t[area > least]


def sampled(points, tris, step=STEP):
    p, t = np.asarray(points, float), whole(points, tris)
    if not len(t):
        return np.zeros((0, 3))
    corners = p[t]
    sides = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    turn = np.argmin(sides, axis=1)
    k = (turn[:, None] + np.arange(3)[None]) % 3
    a, b, c = (corners[np.arange(len(t)), k[:, n]] for n in range(3))
    nu = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / step), 1, 300).astype(int)
    nv = np.clip(np.ceil(np.linalg.norm(c - a, axis=1) / step), 1, 300).astype(int)
    out = []
    for u, v in np.unique(np.c_[nu, nv], axis=0):
        i, j = np.meshgrid(np.arange(u + 1) / u, np.arange(v + 1) / v, indexing="ij")
        keep = i + j <= 1 + 1e-9
        f, g = i[keep], j[keep]
        pick = (nu == u) & (nv == v)
        out.append((a[pick][:, None] + (b - a)[pick][:, None] * f[None, :, None] + (c - a)[pick][:, None] * g[None, :, None]).reshape(-1, 3))
    return np.concatenate(out)


def columns(spots, layer, grain=GRAIN):
    key = np.c_[np.floor(spots[:, [0, 2]] / grain).astype(np.int64), layer]
    key, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    low, high = np.full(len(key), np.inf), np.full(len(key), -np.inf)
    np.minimum.at(low, inverse, spots[:, 1])
    np.maximum.at(high, inverse, spots[:, 1])
    return (key[:, :2] + 0.5) * grain, key[:, 2], low, high


def joined(pairs, count):
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    return connected_components(links, directed=False)[1]


def groups(flat, layer, cell, low):
    pairs = cKDTree(np.c_[flat, layer * 10.0]).query_pairs(JOINED, output_type="ndarray").reshape(-1, 2)
    pairs = pairs[abs(low[pairs[:, 0]] - low[pairs[:, 1]]) < LEDGE]
    whole = joined(pairs, len(flat))
    low, high = np.full((whole.max() + 1, 2), np.inf), np.full((whole.max() + 1, 2), -np.inf)
    np.minimum.at(low, whole, flat)
    np.maximum.at(high, whole, flat)
    small = (np.linalg.norm(high - low, axis=1) < SMALL)[whole]
    return joined(pairs[small[pairs[:, 0]] | (cell[pairs[:, 0]] == cell[pairs[:, 1]])], len(flat))


def frame(flat):
    way = np.c_[np.cos(TURNS), np.sin(TURNS)]
    side = np.c_[-way[:, 1], way[:, 0]]
    u, v = flat @ way.T, flat @ side.T
    size = (np.ptp(u, axis=0) + SLIM) * (np.ptp(v, axis=0) + SLIM)
    k = int(np.argmin(size))
    middle = way[k] * (u[:, k].max() + u[:, k].min()) / 2 + side[k] * (v[:, k].max() + v[:, k].min()) / 2
    return middle, way[k], max(np.ptp(u[:, k]) + GRAIN, SLIM), max(np.ptp(v[:, k]) + GRAIN, SLIM)


def boxes(parts, level=None, cell=CELL, band=BAND, layers=LAYERS):
    spots = [sampled(p[0], p[3]) for p in parts]
    spots = [s for s in spots if len(s)]
    if not spots:
        return []
    spots = np.concatenate(spots)
    post, _, bottom, _ = columns(spots, np.zeros(len(spots), np.int64))
    own = np.unique(np.floor(spots[:, [0, 2]] / GRAIN).astype(np.int64), axis=0, return_inverse=True)[1]
    own = own.ravel()
    _, where = np.unique(np.floor(post / cell).astype(np.int64), axis=0, return_inverse=True)
    where = where.ravel()
    floor = np.full(where.max() + 1, np.inf)
    np.minimum.at(floor, where, bottom)
    ground = np.full(len(post), -np.inf) if level is None else np.nan_to_num(np.asarray(level(post[:, 0], post[:, 1]), float), nan=-np.inf)
    base = np.maximum(floor[where], ground)
    layer = np.floor((spots[:, 1] - base[own]) / band).astype(np.int64)
    keep = (layer >= 0) & (layer < layers)
    flat, layer, low, high = columns(spots[keep], layer[keep])
    _, where = np.unique(np.floor(flat / cell).astype(np.int64), axis=0, return_inverse=True)
    ground = np.full(len(flat), -np.inf) if level is None else np.nan_to_num(np.asarray(level(flat[:, 0], flat[:, 1]), float), nan=-np.inf)
    label = groups(flat, layer, where.ravel(), low)
    made = []
    for n in np.unique(label):
        own = label == n
        bottom, top = low[own].min(), high[own].max()
        if top - bottom < FLAT and top - ground[own].max() < FLAT:
            continue
        bottom -= SINK if layer[own][0] == 0 else 0.0
        middle, way, long, deep = frame(flat[own])
        made.append(box(np.array([middle[0], bottom, middle[1]]), np.array([way[0], 0.0, way[1]]), (long, max(top - bottom, 0.05), deep)))
    return made


def profile(road, side, soups, at, origin):
    edge, away, z = outward(road, side)
    s = np.arange(at[0] + 0.0137, at[1], 0.1)
    spot, way = (np.c_[np.interp(s, road.s, v[:, 0]), np.interp(s, road.s, v[:, 1])] for v in (edge, away))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    foot = to_track(np.c_[spot, np.interp(s, road.s, z)], origin)
    out = np.c_[way[:, 0], np.zeros(len(s)), -way[:, 1]]
    start = foot[:, None] + UP * HEIGHTS[None, :, None] - out[:, None] * 0.3
    lines = start.reshape(-1, 3), (start + out[:, None] * REACH).reshape(-1, 3)
    far = np.min([np.nan_to_num(soup.reached(*lines), nan=np.inf) for soup in soups], axis=0).reshape(len(s), -1)
    return foot, out, np.where(np.isfinite(far), far * REACH - 0.3, REACH)


def plugs(road, parts, joints, origin=ORIGIN, ground=None):
    made = []
    for side in ("left", "right"):
        spans = []
        for at in sorted(a for where, a in joints if where == side):
            if spans and at - 2.5 < spans[-1][1]:
                spans[-1][1] = at + 2.5
            else:
                spans.append([at - 2.5, at + 2.5])
        if not spans:
            continue
        near = cKDTree(to_track(np.c_[road.centre, road.heights.mean(1)], origin)[[int(np.argmin(abs(road.s - x))) for a, b in spans for x in np.arange(a, b + 0.1, 2.5)]])
        kept = [(np.asarray(p[0], float), t[near.query(np.asarray(p[0], float)[t].mean(1))[0] < 14.0]) for p in parts for t in [whole(p[0], p[3])] if len(t)]
        base = np.cumsum([0] + [len(p) for p, _ in kept[:-1]])
        soup = Soup(np.concatenate([p for p, _ in kept]), np.concatenate([t + b for (_, t), b in zip(kept, base, strict=True)]))
        for span in spans:
            foot, out, far = profile(road, side, [soup] if ground is None else [soup, ground], span, origin)
            open_at = grey_opening(far, (WIDEST, 1))
            gap = (far - open_at > 0.15) & (open_at < 3.0)
            runs = np.flatnonzero(np.diff(np.r_[0, gap.any(axis=1).astype(int), 0])).reshape(-1, 2)
            for a, b in runs:
                k = np.arange(max(a - 1, 0), min(b + 1, len(foot)))
                tall = int((open_at[k] < 3.0).all(axis=0).cumprod().sum())
                if tall < 2:
                    continue
                deep = np.minimum(far, open_at)[k][:, :tall] + 0.03
                sheet = foot[k][:, None] + UP * HEIGHTS[None, :tall, None] + out[k][:, None] * deep[..., None]
                sheet = np.concatenate([sheet[:, :1] - UP * (HEIGHTS[0] + 0.3), sheet], 1)
                made.append(grid_mesh(sheet, np.zeros((*sheet.shape[:2], 2)), -out[k][:, None]))
    return made


def slab(foot, across, wide, high=3.0, sunk=1.0, thick=0.3):
    way = np.asarray(across, float) * [1, 0, 1]
    return box(np.asarray(foot, float) - UP * sunk, way, (wide, high + sunk, thick))


def sealed(meshes, cell=0.5, deep=3.0, tall=15.0):
    spots = np.concatenate([sampled(m.points, m.triangles, cell * 0.4) for m in meshes])
    start = np.floor(spots[:, [0, 2]].min(0) / cell).astype(np.int64) - 2
    at = np.floor(spots[:, [0, 2]] / cell).astype(np.int64) - start
    shape = tuple(at.max(0) + 3)
    flat = np.ravel_multi_index(at.T, shape)
    low, high = np.full(shape[0] * shape[1], np.inf), np.full(shape[0] * shape[1], -np.inf)
    np.minimum.at(low, flat, spots[:, 1])
    np.maximum.at(high, flat, spots[:, 1])
    low, high = low.reshape(shape), high.reshape(shape)
    full = np.isfinite(low)
    parts = label(~full)[0]
    core = binary_erosion(full, np.ones((3, 3), bool), iterations=2)
    beyond = label(~core)[0]
    outside = beyond == beyond[0, 0]
    walls, floors = [], []
    for step, (ax, ay) in (((1, 0), (1, 0)), ((-1, 0), (0, 0)), ((0, 1), (0, 1)), ((0, -1), (0, 0))):
        i, j = np.nonzero(core & np.roll(outside, (-step[0], -step[1]), axis=(0, 1)))
        if not len(i):
            continue
        along = np.array([abs(step[1]), abs(step[0])])
        a = (np.c_[i + ax, j + ay] + start) * cell
        b = a + along * cell
        bottom, top = low[i, j] - deep, high[i, j] + tall
        faces = np.stack([np.c_[a[:, 0], bottom, a[:, 1]], np.c_[b[:, 0], bottom, b[:, 1]], np.c_[b[:, 0], top, b[:, 1]], np.c_[a[:, 0], top, a[:, 1]]], 1)
        walls += quads([faces], np.array([-step[0], 0.0, -step[1]]))
    for n in np.unique(parts[~full & (parts != parts[0, 0])]):
        hole = parts == n
        ring = binary_dilation(hole) & full
        level = low[ring].min() - 0.2 if ring.any() else 0.0
        i, j = np.nonzero(hole)
        a = (np.c_[i, j] + start) * cell
        floors.append(np.stack([np.c_[a[:, 0], np.full(len(a), level), a[:, 1]], np.c_[a[:, 0], np.full(len(a), level), a[:, 1] + cell], np.c_[a[:, 0] + cell, np.full(len(a), level), a[:, 1] + cell], np.c_[a[:, 0] + cell, np.full(len(a), level), a[:, 1]]], 1))
    return walls, quads(floors, UP)


def quads(groups, facing=None):
    if not groups:
        return []
    q = np.concatenate(groups)
    p = q.reshape(-1, 3)
    i = np.arange(len(q))[:, None] * 4
    t = np.concatenate([i + [0, 1, 2], i + [0, 2, 3]])
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    if facing is not None:
        back = np.tile(n @ facing < 0, 2)
        t[back] = t[back][:, ::-1]
        n = np.where((n @ facing < 0)[:, None], -n, n)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    normal = np.repeat(n, 4, axis=0)
    made = []
    for k in range(0, len(q), SHARE):
        own = t[(t[:, 0] >= k * 4) & (t[:, 0] < (k + SHARE) * 4)] - k * 4
        made.append((p[k * 4 : (k + SHARE) * 4], p[k * 4 : (k + SHARE) * 4][:, [0, 2]], normal[k * 4 : (k + SHARE) * 4], own))
    return made
