import numpy as np
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .mesh import dense_edge, inside_polygon, inside_road, road_meshes

SPREAD = 4096


class Soup:
    def __init__(self, points, tris, cell=1.0, most=4000, pad=0.0):
        p, t = np.asarray(points, float).reshape(-1, 3), np.asarray(tris, int).reshape(-1, 3)
        self.cell = cell
        corners = p[t] if len(t) else np.zeros((0, 3, 3))
        flat = corners[:, :, [0, 2]]
        low = np.floor((flat.min(1) - pad) / cell).astype(np.int64) if len(t) else np.zeros((0, 2), np.int64)
        span = (np.floor((flat.max(1) + pad) / cell).astype(np.int64) - low + 1) if len(t) else np.zeros((0, 2), np.int64)
        count = span[:, 0] * span[:, 1]
        keep = count <= most
        corners, low, span, count = corners[keep], low[keep], span[keep], count[keep]
        self.a, self.b, self.c = (corners[:, k] for k in range(3)) if len(corners) else (np.zeros((0, 3)),) * 3
        self.base = low.min(0) if len(low) else np.zeros(2, np.int64)
        owner = np.repeat(np.arange(len(count)), count)
        k = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
        wide = np.repeat(span[:, 0], count)
        key = self.key_of(np.repeat(low[:, 0], count) + k % wide, np.repeat(low[:, 1], count) + k // wide)
        order = np.argsort(key, kind="stable")
        self.keys, self.owner = key[order], owner[order]

    def key_of(self, i, j):
        return (i - self.base[0] + 8) * SPREAD * 64 + (j - self.base[1] + 8)

    def pairs(self, i, j):
        key = self.key_of(i, j)
        first, last = np.searchsorted(self.keys, key, "left"), np.searchsorted(self.keys, key, "right")
        count = last - first
        query = np.repeat(np.arange(len(key)), count)
        slot = np.arange(len(query)) - np.repeat(np.cumsum(count) - count, count) + np.repeat(first, count)
        return query, self.owner[slot]

    def columns(self, x, z):
        x, z = np.asarray(x, float).ravel(), np.asarray(z, float).ravel()
        q, t = self.pairs(np.floor(x / self.cell).astype(np.int64), np.floor(z / self.cell).astype(np.int64))
        a, b, c = self.a[t], self.b[t], self.c[t]
        ux, uz, vx, vz = b[:, 0] - a[:, 0], b[:, 2] - a[:, 2], c[:, 0] - a[:, 0], c[:, 2] - a[:, 2]
        det = ux * vz - uz * vx
        good = abs(det) > 1e-10
        det = np.where(good, det, 1.0)
        px, pz = x[q] - a[:, 0], z[q] - a[:, 2]
        f, g = (px * vz - pz * vx) / det, (ux * pz - uz * px) / det
        hit = good & (f >= -1e-6) & (g >= -1e-6) & (f + g <= 1 + 1e-6)
        y = a[:, 1] + f * (b[:, 1] - a[:, 1]) + g * (c[:, 1] - a[:, 1])
        return q[hit], y[hit], t[hit]

    def top(self, x, z, under=None, own=None):
        shape = np.shape(x)
        q, y, t = self.columns(x, z)
        if under is not None:
            ok = y <= np.broadcast_to(under, np.asarray(x).shape).ravel()[q]
            q, y, t = q[ok], y[ok], t[ok]
        if own is not None:
            ok = ~own[t]
            q, y, t = q[ok], y[ok], t[ok]
        out = np.full(int(np.prod(shape, dtype=int)), -np.inf)
        np.maximum.at(out, q, y)
        out[~np.isfinite(out)] = np.nan
        return out.reshape(shape)

    def crossings(self, start, end, skin=0.0):
        start, end = np.asarray(start, float).reshape(-1, 3), np.asarray(end, float).reshape(-1, 3)
        if not len(start) or not len(self.a):
            return np.zeros(0, int), np.zeros(0, int)
        low = np.floor(np.minimum(start, end)[:, [0, 2]] / self.cell).astype(np.int64)
        span = np.floor(np.maximum(start, end)[:, [0, 2]] / self.cell).astype(np.int64) - low + 1
        count = span[:, 0] * span[:, 1]
        seg = np.repeat(np.arange(len(count)), count)
        k = np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count)
        wide = np.repeat(span[:, 0], count)
        q, t = self.pairs(np.repeat(low[:, 0], count) + k % wide, np.repeat(low[:, 1], count) + k // wide)
        pair = np.unique(np.c_[seg[q], t], axis=0)
        s, t = pair[:, 0], pair[:, 1]
        a, u, v = self.a[t], self.b[t] - self.a[t], self.c[t] - self.a[t]
        n = np.cross(u, v)
        size = np.linalg.norm(n, axis=1)
        n = n / np.maximum(size, 1e-12)[:, None]
        d0, d1 = ((start[s] - a) * n).sum(1), ((end[s] - a) * n).sum(1)
        through = (size > 1e-10) & (d0 * d1 < 0) & (np.minimum(abs(d0), abs(d1)) > skin)
        s, t, a, u, v, n, d0, d1 = (x[through] for x in (s, t, a, u, v, n, d0, d1))
        at = start[s] + (end[s] - start[s]) * (d0 / (d0 - d1))[:, None] - a
        uu, uv, vv, wu, wv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (at * u).sum(1), (at * v).sum(1)
        det = uu * vv - uv * uv
        f, g = (vv * wu - uv * wv) / det, (uu * wv - uv * wu) / det
        inside = (f > 1e-4) & (g > 1e-4) & (f + g < 1 - 1e-4)
        return s[inside], t[inside]

    def reached(self, start, end):
        start, end = np.asarray(start, float).reshape(-1, 3), np.asarray(end, float).reshape(-1, 3)
        best = np.full(len(start), np.inf)
        s, t = self.crossings(start, end)
        if len(s):
            n = np.cross(self.b[t] - self.a[t], self.c[t] - self.a[t])
            np.minimum.at(best, s, ((self.a[t] - start[s]) * n).sum(1) / ((end[s] - start[s]) * n).sum(1))
        return np.where(np.isfinite(best), best, np.nan)

    def crossed(self, start, end, skin=0.0):
        out = np.zeros(len(np.asarray(start).reshape(-1, 3)), bool)
        out[self.crossings(start, end, skin)[0]] = True
        return out


class Surface:
    def __init__(self, soup, raw=None, origin=ORIGIN):
        self.soup, self.raw, self.origin = soup, raw, origin

    def sample(self, east, north, order=1):
        east, north = np.asarray(east, float), np.asarray(north, float)
        z = self.soup.top(east - self.origin[0], self.origin[1] - north)
        if self.raw is not None and not np.isfinite(z).all():
            z = np.where(np.isfinite(z), z, self.raw.sample(east, north, order))
        return z


def track_points(points, origin=ORIGIN):
    p = np.asarray(points, float)
    return np.c_[p[:, 0] - origin[0], p[:, 2], origin[1] - p[:, 1]]


def rendered(road, terrain, extra=(), raw=None, origin=ORIGIN, reach=70.0):
    points, tris = terrain
    points, tris = np.asarray(points, float), np.asarray(tris, int)
    near = cKDTree(road.centre).query(points[:, :2][tris].mean(1))[0] < reach
    parts = [(track_points(points, origin), tris[near])]
    parts += [(m.points, m.triangles) for m in road_meshes(road, origin)]
    parts += [(m.points, m.triangles) for m in extra]
    base = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
    return Surface(Soup(np.concatenate([p for p, _ in parts]), np.concatenate([t + b for (_, t), b in zip(parts, base, strict=True)])), raw, origin)


def lowered(road, points, pads, margin=0.5, blend=1.8, skin=0.04, bank=1.1, keep=None, seat=0.3):
    out = np.array(points, float)
    on_road = None
    for pad, fill in [(pad, pad.get("fill", 0.0)) for pad in pads] + [(pad, 0.0) for pad in pads]:
        shape = np.asarray(pad["polygon"], float)
        ease = pad.get("blend", blend)
        reach = margin + max(ease, fill / bank + 0.5)
        low, high = shape.min(0) - reach, shape.max(0) + reach
        near = np.flatnonzero((out[:, 0] > low[0]) & (out[:, 0] < high[0]) & (out[:, 1] > low[1]) & (out[:, 1] < high[1]))
        if not len(near):
            continue
        if on_road is None:
            on_road = cKDTree(road.centre)
        spots = out[near, :2]
        d, i = on_road.query(spots)
        free = (d > road.width[i] / 2 + 0.3) & ~inside_road(road, spots)
        if keep is not None:
            free &= ~keep(spots)
        if fill > 0 and pad.get("keep") is not None:
            free &= ~pad["keep"](spots)
        away = cKDTree(dense_edge(np.vstack([shape, shape[:1]]), 0.2)).query(spots)[0]
        away[inside_polygon(spots, shape)] = 0.0
        weight = np.clip(1 - (away - margin) / ease, 0, 1) * free
        level = pad["z"] - skin
        cut = np.minimum(out[near, 2], out[near, 2] * (1 - weight) + level * weight)
        filled = np.where(free & (fill > 0), level - np.maximum(away - margin, 0.0) * bank, -np.inf)
        out[near, 2] = np.maximum(cut, np.minimum(filled, level))
    for pad in sorted(pads, key=lambda pad: pad["z"]):
        shape = np.asarray(pad["polygon"], float)
        near = np.flatnonzero((out[:, :2] > shape.min(0) - seat).all(1) & (out[:, :2] < shape.max(0) + seat).all(1))
        if not len(near):
            continue
        spots = out[near, :2]
        d, i = on_road.query(spots)
        beside = cKDTree(dense_edge(np.vstack([shape, shape[:1]]), 0.2)).query(spots)[0] < seat
        for other in pads:
            if other is not pad:
                beside &= ~inside_polygon(spots, np.asarray(other["polygon"], float))
        own = inside_polygon(spots, shape) | beside
        own &= (d > road.width[i] / 2 + 0.3) & ~inside_road(road, spots)
        if keep is not None:
            own &= ~keep(spots)
        level = pad["z"] - skin
        held = own & pad["keep"](spots) if pad.get("keep") is not None else np.zeros(len(own), bool)
        out[near[held], 2] = np.minimum(out[near[held], 2], level)
        own &= ~held
        out[near[own], 2] = level if pad.get("fill", 0.0) > 0 else np.minimum(out[near[own], 2], level)
    return out
