import numpy as np
from scipy.spatial import cKDTree

from .kn5 import LIMIT, Mesh


def merge(name, material, parts, **options):
    out, group, count = [], [], 0

    def flush():
        if not group:
            return
        base = np.cumsum([0] + [len(g[0]) for g in group[:-1]])
        tris = np.concatenate([g[3] + b for g, b in zip(group, base)])
        points, uv, normal = (np.concatenate([g[i] for g in group]) for i in range(3))
        out.append(Mesh(f"{name}_{len(out):03d}", points, uv, tris, material, normal=normal, **options))
        group.clear()

    for part in parts:
        if count + len(part[0]) > LIMIT:
            flush()
            count = 0
        group.append(part)
        count += len(part[0])
    flush()
    return out


def join(parts):
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (*(np.concatenate([p[i] for p in parts]) for i in range(3)), np.concatenate([p[3] + b for p, b in zip(parts, base)]))


def spar(path, radius, sides=7, tile=(1.0, 2.5)):
    path = np.asarray(path, float)
    radius = np.broadcast_to(np.asarray(radius, float), (len(path),))
    way = np.gradient(path, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    side = np.cross(way, [0.0, 1.0, 0.0])
    side[np.linalg.norm(side, axis=1) < 1e-6] = [1.0, 0.0, 0.0]
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, way)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None]
    p = path[:, None] + n * radius[:, None, None]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, tile[0], sides + 1)[None], along[:, None] / tile[1]), -1)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    flat, normal = p.reshape(-1, 3), n.reshape(-1, 3)
    face = np.cross(flat[t[:, 1]] - flat[t[:, 0]], flat[t[:, 2]] - flat[t[:, 0]])
    turn = (face * normal[t].mean(1)).sum(1) < 0
    t[turn] = t[turn][:, ::-1]
    return flat, uv.reshape(-1, 2), normal.copy(), t


def tube(path, radius, sides=7, tile=(1.0, 2.5)):
    path, radius = np.asarray(path, float), np.asarray(radius, float)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.c_[np.cos(a), np.zeros(sides + 1), np.sin(a)]
    p = path[:, None] + ring[None] * radius[:, None, None]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, tile[0], sides + 1)[None], along[:, None] / tile[1]), -1)
    n = np.broadcast_to(ring, p.shape)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[3], q[2]], np.c_[q[0], q[2], q[1]]])
    return p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3).copy(), t


def cards(base, heading, pitch, droop, length, width, cell, centre, roll, steps=2):
    n = len(base)
    out = np.c_[np.cos(heading), np.zeros(n), np.sin(heading)]
    side = np.c_[-np.sin(heading), np.zeros(n), np.cos(heading)]
    lift = np.cross(side, out * np.cos(pitch)[:, None] + [0, 1, 0] * np.sin(pitch)[:, None])
    side = side * np.cos(roll)[:, None] + lift * np.sin(roll)[:, None]
    rows, at = [], np.array(base, float)
    for k in range(steps + 1):
        rows.append(np.stack([at - side * width[:, None] / 2, at + side * width[:, None] / 2], 1))
        a = pitch - droop * (k + 0.5) / steps
        at = at + (out * np.cos(a)[:, None] + [0, 1, 0] * np.sin(a)[:, None]) * (length / steps)[:, None]
    p = np.stack(rows, 1).reshape(-1, 3)
    v = np.linspace(1, 0, steps + 1)
    u0, v0, u1, v1 = cell.T
    uv = np.stack(
        [np.stack([np.stack([u0, v0 + (v1 - v0) * x], -1), np.stack([u1, v0 + (v1 - v0) * x], -1)], 1) for x in v], 1
    ).reshape(-1, 2)
    normal = p - np.repeat(centre, 2 * (steps + 1), 0)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    normal = normal + [0, 0.55, 0]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    tri = []
    for k in range(steps):
        a = 2 * k
        tri += [[a, a + 2, a + 1], [a + 1, a + 2, a + 3]]
    tri = np.array(tri)
    tri = np.concatenate([tri, tri[:, ::-1]])
    t = (tri[None] + 2 * (steps + 1) * np.arange(n)[:, None, None]).reshape(-1, 3)
    return p, uv, normal, t


CEDAR_CELLS = np.array([[0, 0, 0.5, 1], [0.5, 0, 1, 1]], float)
LEAF_CELLS = np.array([[0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5], [0, 0.5, 0.5, 1]], float)


def cedar(height, rng, crown=0.45, count=34):
    lean = rng.normal(0, 0.012, 2) * height
    t = np.array([0, 0.012, 0.05, 0.3, 0.65, 0.97])
    path = np.c_[lean[0] * t**1.5, t * height, lean[1] * t**1.5]
    path[0, 1] = -0.5
    r = 0.0095 * height * rng.uniform(0.85, 1.2)
    trunk = tube(path, r * np.array([1.6, 1.25, 1.0, 0.82, 0.48, 0.06]))
    f = np.sort(rng.random(count) ** 0.85)
    y = height * (crown + (0.965 - crown) * f)
    x = np.c_[np.interp(y, path[:, 1], path[:, 0]), y, np.interp(y, path[:, 1], path[:, 2])]
    reach = (0.085 * height + 0.5) * (1.02 - f) ** 0.6 * rng.uniform(0.8, 1.2, count) + 0.5
    reach *= np.where(f < 0.12, 0.75, 1)
    heading = np.arange(count) * 2.39996 + rng.normal(0, 0.3, count)
    pitch = np.interp(f, [0, 0.6, 1], [-0.35, 0.05, 1.0]) + rng.normal(0, 0.12, count)
    centre = np.c_[x[:, 0], y - reach * 0.4, x[:, 2]]
    leaf = cards(x, heading, pitch, 0.6 + 0 * f, reach, reach * 1.0, CEDAR_CELLS[rng.integers(0, 2, count)], centre, rng.uniform(0.35, 1.05, count) * rng.choice((-1, 1), count))
    leaf[0][:, 1] = np.minimum(leaf[0][:, 1], height)
    return {"cedar_bark": trunk, "cedar_leaf": leaf}


REACH = 3.6
TALLEST = 22.0


def broadleaf(height, rng, count=44):
    lean = rng.normal(0, 0.05, 2) * height
    t = np.array([0, 0.02, 0.12, 0.4, 0.7, 0.93])
    path = np.c_[lean[0] * t, t * height, lean[1] * t] + np.c_[rng.normal(0, 0.012, 6), np.zeros(6), rng.normal(0, 0.012, 6)] * height * np.minimum(t * 4, 1)[:, None]
    path[0, 1] = -0.5
    trunk = [tube(path, 0.011 * height * np.array([1.5, 1.15, 1, 0.75, 0.42, 0.08]))]
    f = np.sort(rng.random(count))
    y = height * (0.3 + 0.62 * f)
    stem = np.c_[np.interp(y, path[:, 1], path[:, 0]), y, np.interp(y, path[:, 1], path[:, 2])]
    heading = np.arange(count) * 2.39996 + rng.normal(0, 0.4, count)
    spread = min(0.2 * height, REACH) * np.sin(np.pi * np.clip(0.18 + 0.78 * f, 0, 1)) ** 0.7
    out = np.c_[np.cos(heading), np.zeros(count), np.sin(heading)]
    inner = rng.uniform(0.15, 0.95, count)
    base = stem + out * (spread * inner)[:, None] + np.c_[np.zeros(count), spread * inner * 0.35, np.zeros(count)]
    for k in range(count):
        trunk.append(tube([stem[k], (stem[k] + base[k]) / 2 + [0, 0.05 * spread[k], 0], base[k]], 0.0035 * height * np.array([1, 0.7, 0.3]), 4))
    size = np.clip(0.13 * height, 1.1, 2.8) * rng.uniform(0.8, 1.25, count)
    pitch = rng.normal(0.35, 0.45, count)
    centre = np.c_[path[3, 0] * np.ones(count), np.full(count, 0.52 * height), path[3, 2] * np.ones(count)]
    leaf = cards(base, heading, pitch, 0.7 + 0 * f, size, size, LEAF_CELLS[rng.integers(0, 3, count)], centre, rng.uniform(-1.0, 1.0, count))
    leaf[0][:, 1] = np.minimum(leaf[0][:, 1], height)
    return {"oak_bark": join(trunk), "leaf": leaf}


def bush(rng, count=11):
    heading = np.arange(count) * 2.39996 + rng.normal(0, 0.4, count)
    out = np.c_[np.cos(heading), np.zeros(count), np.sin(heading)]
    base = out * rng.uniform(0.02, 0.16, count)[:, None] + np.c_[np.zeros(count), rng.uniform(-0.08, 0.22, count), np.zeros(count)]
    size = rng.uniform(0.42, 0.62, count)
    centre = np.tile([0.0, -0.1, 0.0], (count, 1))
    return cards(base, heading, rng.uniform(0.45, 1.35, count), np.full(count, 0.7), size, size, LEAF_CELLS[rng.integers(0, 3, count)], centre, rng.uniform(-0.9, 0.9, count))


def clear_cards(part, stems, solids, per=6, blocked=None):
    p, uv, n, t = part
    count = len(p) // per
    if solids is None or not count:
        return part
    cards = np.asarray(p, float).reshape(count, per, 3)
    roots = np.broadcast_to(np.asarray(stems, float).reshape(-1, 1, 3) if stems is not None else cards[:, :2].mean(1, keepdims=True), cards.shape)
    start = np.concatenate([roots.reshape(-1, 3), cards[:, :-2].reshape(-1, 3)])
    end = np.concatenate([cards.reshape(-1, 3), cards[:, 2:].reshape(-1, 3)])
    hit = solids.crossed(start, end)
    bad = hit[: count * per].reshape(count, per).any(1) | hit[count * per :].reshape(count, per - 2).any(1)
    if blocked is not None:
        bad |= blocked(cards.reshape(-1, 3)).reshape(count, per).any(1)
    if not bad.any():
        return part
    keep = np.repeat(~bad, per)
    return cards[~bad].reshape(-1, 3), np.asarray(uv)[keep], np.asarray(n)[keep], np.asarray(t)[: len(t) // count * int((~bad).sum())]


def put(part, position, turn):
    p, uv, n, t = part
    c, s = np.cos(turn), np.sin(turn)
    m = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return p @ m + position, uv, n @ m, t


def keep_off_road(road, spots, gap):
    spots = np.array(spots, float)
    for _ in range(6):
        for edge, other in ((road.left, road.right), (road.right, road.left)):
            d, i = cKDTree(edge).query(spots)
            out = edge[i] - other[i]
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            depth = ((spots - edge[i]) * out).sum(1)
            nearer = d < cKDTree(other).query(spots)[0]
            bad = nearer & (depth < gap) & (d < road.width.max())
            spots[bad] += out[bad] * (gap - depth[bad] + 0.02)[:, None]
    d, i = cKDTree(road.centre).query(spots)
    ok = d - road.width[i] / 2 > gap - 0.1
    spots[~ok] = np.nan
    return spots


def cylinder(centre, radius, high, look=(0.0, 0.0, 1.0), around=1.0, sink=0.1, count=28):
    up = np.array([0.0, 1.0, 0.0])
    look = np.asarray(look, float)
    right = np.cross([0.0, 1.0, 0.0], look)
    a = np.linspace(-np.pi, np.pi, count + 1)
    out = np.sin(a)[:, None] * right + np.cos(a)[:, None] * look
    n, k = count + 1, np.arange(count)
    u = (a + np.pi) / (2 * np.pi) * around
    tris = np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]])
    wall = (np.concatenate([centre + out * radius - up * sink, centre + out * radius + up * high]), np.concatenate([np.c_[u, np.ones(n)], np.c_[u, np.zeros(n)]]), np.tile(out, (2, 1)), tris)
    top = np.vstack([centre, centre + out * radius]) + up * (high - 0.02)
    lid = (top, np.full((n + 1, 2), (0.05, 0.5)), np.tile(up, (n + 1, 1)), np.c_[np.zeros(count, int), k + 1, k + 2])
    return join([wall, lid])
