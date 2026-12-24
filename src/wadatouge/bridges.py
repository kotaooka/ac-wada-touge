import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .hardware import wound
from .mesh import inside_polygon, to_track
from .roadside import outward
from .scenery import join

UP = np.array([0.0, 1.0, 0.0])
TILE = 2.0
SLAB = 0.5
GIRDER = 0.98
REACH = 1.6
KERB_IN = 0.05
TUCK = 0.04
VERGE = 0.5
DROP = 0.012
BRIDGES = (
    {"name": "gully", "left": {"open": (1086.0, 1089.6), "deck": (1084.6, 1091.0), "rail": "beam"}, "right": {"open": (1084.6, 1090.0), "deck": (1083.6, 1091.0), "rail": "beam"}},
    {"name": "upper", "left": {"open": (1148.0, 1154.5), "deck": (1147.0, 1155.5), "rail": "beam"}, "right": {"open": (1139.5, 1145.5), "deck": (1138.5, 1146.5), "rail": "beam"}},
    {"name": "culvert", "left": None, "right": {"open": (1616.0, 1621.5), "deck": (1615.0, 1622.5), "rail": "beam"}},
    {"name": "lower", "left": {"open": (3455.6, 3463.4), "deck": (3454.8, 3464.2), "rail": "pipe"}, "right": {"open": (3447.6, 3455.0), "deck": (3447.0, 3455.6), "rail": "pipe"}},
    {"name": "village", "left": {"open": (3513.3, 3516.3), "deck": (3510.8, 3517.2), "rail": "picket", "plate": True, "leaves": (3506.3, 3517.2)}, "right": {"open": (3510.6, 3514.6), "deck": (3508.8, 3515.2), "rail": "picket", "leaves": (3505.8, 3519.0)}},
)
KERB = {"beam": (0.72, 0.2), "pipe": (0.45, 0.25), "picket": (0.45, 0.17)}
SKINS = {"beam": ("v_bconc", "v_bconc"), "pipe": ("v_bconc", "v_bconc"), "picket": ("v_bmoss", "v_blitter")}


class Edge:
    def __init__(self, road, side, origin=ORIGIN):
        self.s, self.origin = road.s, origin
        self.edge, self.n, self.z = outward(road, side)

    def plan(self, s):
        s = np.asarray(s, float)
        p = np.stack([np.interp(s, self.s, self.edge[:, j]) for j in range(2)], -1)
        n = np.stack([np.interp(s, self.s, self.n[:, j]) for j in range(2)], -1)
        return p, n / np.linalg.norm(n, axis=-1, keepdims=True), np.interp(s, self.s, self.z)

    def at(self, s):
        p, n, z = self.plan(s)
        return to_track(np.concatenate([p, z[..., None]], -1), self.origin), np.stack([n[..., 0], np.zeros_like(z), -n[..., 1]], -1)


class Chord:
    def __init__(self, edge, start, end):
        self.start, self.end = start, end
        ends, out = edge.at(np.array([start, end]))
        self.ends = ends
        way = (ends[1] - ends[0]) * [1.0, 0.0, 1.0]
        self.out = np.cross(way / np.linalg.norm(way), UP)
        self.out *= np.sign(self.out @ out.mean(0))
        s = samples(start, end, 0.25)
        bent, _ = edge.at(s)
        self.ends = ends + self.out * max(float(((bent - self.line(s)) @ self.out).max()), 0.0)

    def line(self, s):
        f = ((np.asarray(s, float) - self.start) / (self.end - self.start))[..., None]
        return self.ends[0] * (1 - f) + self.ends[1] * f

    def at(self, s):
        s = np.asarray(s, float)
        return self.line(s), np.broadcast_to(self.out, (*s.shape, 3)).copy()


def run(points):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def face(corners, toward, scale=TILE):
    c = np.asarray(corners, float)
    n = np.cross(c[1] - c[0], c[-1] - c[0])
    n /= max(np.linalg.norm(n), 1e-9)
    n = n if n @ toward >= 0 else -n
    u = np.cross(UP, n)
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0.0, 0.0])
    v = np.cross(n, u)
    uv = np.c_[c @ u, -(c @ v)] / scale
    k = np.arange(1, len(c) - 1)
    return wound(c, uv, np.tile(n, (len(c), 1)), np.c_[np.zeros(len(k), int), k, k + 1])


def prism(low, high, skip=()):
    low, high = np.asarray(low, float), np.asarray(high, float)
    middle = np.concatenate([low, high]).mean(0)
    count = len(low)
    parts = []
    for i in range(count):
        j = (i + 1) % count
        c = [low[i], low[j], high[j], high[i]]
        parts.append(face(c, np.mean(c, 0) - middle))
    if "top" not in skip:
        parts.append(face(high, UP))
    if "bottom" not in skip:
        parts.append(face(low, -UP))
    return join(parts)


def brick(base, along, across, size):
    long, high, deep = size
    a, c = along / np.linalg.norm(along) * long / 2, across / np.linalg.norm(across) * deep / 2
    low = np.array([base - a - c, base + a - c, base + a + c, base - a + c])
    return prism(low, low + UP * high)


def sweep(base, out, profile, caps=True, smooth=False, tile=TILE):
    profile = np.asarray(profile, float)
    grid = base[:, None] + out[:, None] * profile[None, :, :1] + UP * profile[None, :, 1:]
    along = run(base)
    lengths = np.r_[0, np.cumsum(np.hypot(*np.diff(profile, axis=0).T))]
    rows = len(base)
    parts = []
    if smooth:
        middle = profile.mean(0)
        way = profile - middle
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        n = out[:, None] * way[None, :, :1] + UP * way[None, :, 1:]
        uv = np.stack(np.broadcast_arrays(along[:, None] / tile, lengths[None] / lengths[-1]), -1)
        i = np.arange(grid.shape[0] * grid.shape[1]).reshape(grid.shape[:2])
        t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]])
        parts.append(wound(grid.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), t))
    else:
        for j in range(len(profile) - 1):
            d = profile[j + 1] - profile[j]
            d = d / max(np.hypot(*d), 1e-9)
            n = np.repeat(out * -d[1] + UP * d[0], 2, axis=0)
            p = grid[:, j : j + 2].reshape(-1, 3)
            uv = np.stack([np.repeat(along, 2), np.tile(lengths[j : j + 2], rows)], -1) / tile
            i = np.arange(rows * 2).reshape(-1, 2)
            t = np.concatenate([np.c_[i[:-1, 0], i[:-1, 1], i[1:, 1]], np.c_[i[:-1, 0], i[1:, 1], i[1:, 0]]])
            parts.append(wound(p, uv, n, t))
    if caps:
        ring = profile[:-1] if smooth else profile
        for row, sign in ((0, -1), (-1, 1)):
            way = (base[1] - base[0]) if row == 0 else (base[-1] - base[-2])
            c = base[row] + out[row] * ring[:, :1] + UP * ring[:, 1:]
            parts.append(face(c, way * sign))
    return join(parts)


def circle(x, y, radius, sides=10):
    a = np.linspace(0, 2 * np.pi, sides + 1)
    return np.c_[x + radius * np.cos(a), y + radius * np.sin(a)]


def box_profile(x0, x1, y0, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]


def samples(start, end, step=0.5):
    return np.linspace(start, end, max(int(np.ceil((end - start) / step)), 1) + 1)


def present(road, bridge):
    spans = [bridge[name]["deck"] for name in ("left", "right") if bridge[name]]
    return min(a for a, _ in spans) > road.s[0] + 5 and max(b for _, b in spans) < road.s[-1] - 5


def channel(road, bridge, dem):
    made = {}
    given = next(bridge[name] for name in ("left", "right") if bridge[name])
    for name in ("left", "right"):
        edge, spec = Edge(road, name), bridge[name]
        a, b = (spec or given)["open"]
        p, n, z = edge.plan(np.array([a, b]))
        bed = None
        if spec:
            q, m, level = edge.plan(samples(a, b, 0.4))
            land = dem.sample(*(q + m * 1.3).T) - level
            land = land[np.isfinite(land)]
            bed = min(np.percentile(land, 30) - 0.15 if len(land) else -1.5, -1.2)
        made[name] = {"p": p, "n": n, "z": z, "bed": bed, "open": spec is not None}
    for name, other in (("left", "right"), ("right", "left")):
        if made[name]["bed"] is None:
            made[name]["bed"] = made[other]["bed"] + 0.2
    return made


def outline(found, reach=REACH):
    r, left = found["right"], found["left"]
    push = [reach if side["open"] else -0.3 for side in (r, left)]
    return np.array([r["p"][0] + r["n"][0] * push[0], r["p"][1] + r["n"][1] * push[0], left["p"][1] + left["n"][1] * push[1], left["p"][0] + left["n"][0] * push[1]])


def bed_level(found, points):
    r, left = found["right"], found["left"]
    a, b = r["p"].mean(0), left["p"].mean(0)
    f = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return (r["z"].mean() + r["bed"]) * (1 - f) + (left["z"].mean() + left["bed"]) * f


def carve(road, dem, points):
    out = np.array(points, float)
    near = np.zeros(len(out), bool)
    for bridge in BRIDGES:
        if not present(road, bridge):
            continue
        found = channel(road, bridge, dem)
        ring = outline(found)
        near[:] = np.abs(out[:, :2] - ring.mean(0)).max(1) < 40
        k = np.flatnonzero(near)
        k = k[inside_polygon(out[k, :2], ring)]
        k = k[~abutting(road, bridge, out[k, :2])]
        out[k, 2] = np.minimum(out[k, 2], bed_level(found, out[k, :2]))
    return out


def abutting(road, bridge, spots, reach=0.01, room=15.0):
    kept = np.zeros(len(spots), bool)
    spans = [bridge[name]["deck"] for name in ("left", "right") if bridge[name]]
    s = samples(min(a for a, _ in spans) - room, max(b for _, b in spans) + room, 0.02)
    for name in ("left", "right"):
        gap, i = cKDTree(Edge(road, name).plan(s)[0]).query(spots)
        start, end = bridge[name]["deck"] if bridge[name] else (np.inf, -np.inf)
        kept |= (gap < reach) & ((s[i] < start + 0.5) | (s[i] > end - 0.5))
    return kept


def kerb(edge, spec, slots=False):
    start, end = spec["deck"]
    wide, high = KERB[spec["rail"]]
    deep = GIRDER if spec["rail"] == "beam" else SLAB
    base, out = edge.at(samples(start, end))
    if not slots:
        return [sweep(base, out, [(KERB_IN, -0.12), (KERB_IN, high), (wide, high), (wide, -deep), (KERB_IN + 0.02, -deep)])]
    parts = [sweep(base, out, [(KERB_IN, -0.12), (KERB_IN, 0.04), (wide, 0.04), (wide, -deep), (KERB_IN + 0.02, -deep)])]
    count = max(round((end - start) / 1.05), 1)
    for a, b in zip(np.linspace(start, end, count + 1)[:-1], np.linspace(start, end, count + 1)[1:]):
        base, out = edge.at(samples(a + 0.06, b - 0.06))
        parts.append(sweep(base, out, [(KERB_IN, 0.04), (KERB_IN, high), (wide, high), (wide, 0.04)]))
    return parts


def filler(true, edge, spec):
    s = samples(*spec["deck"], 0.25)
    near, inward = true.at(s)
    far, out = edge.at(s)
    return ribbon(s, near - inward * TUCK - UP * DROP, far + out * (KERB_IN + 0.01) - UP * DROP)


def ribbon(s, near, far):
    p = np.stack([near, far], 1).reshape(-1, 3)
    wide = np.linalg.norm(far - near, axis=1)
    uv = np.stack([np.c_[s, np.zeros(len(s))], np.c_[s, wide]], 1).reshape(-1, 2) / TILE
    i = np.arange(len(p)).reshape(-1, 2)
    t = np.concatenate([np.c_[i[:-1, 0], i[:-1, 1], i[1:, 1]], np.c_[i[:-1, 0], i[1:, 1], i[1:, 0]]])
    return wound(p, uv, np.tile(UP, (len(p), 1)), t)


def leaves(true, edge, spec):
    start, end = spec["deck"]
    first, last = spec["leaves"]
    parts = []
    for a, b in ((first, start), (start, end), (end, last)):
        if b - a < 0.3:
            continue
        s = samples(a, b, 0.25)
        near, out = true.at(s)
        if a == start:
            far = edge.at(s)[0] + edge.at(s)[1] * (KERB_IN + 0.01)
        else:
            far = near + out * (VERGE * np.clip((s - a if a == first else b - s) / (b - a), 0.04, 1.0) ** 0.5)[:, None]
            at, k = (start, -1) if a == first else (end, 0)
            joint = edge.at(np.array([at]))
            joint = joint[0][0] + joint[1][0] * (KERB_IN + 0.01)
            if (joint - near[k]) @ out[k] > VERGE / 2:
                far[k] = joint
        parts.append(ribbon(s, near - out * TUCK + UP * 0.006, far + UP * 0.022))
    return parts


def drains(edge, spec):
    start, end = spec["open"]
    wide, _ = KERB[spec["rail"]]
    parts = []
    for s in samples(start + 0.8, end - 0.8, 2.4):
        base, out = edge.at(np.array([s, s + 0.01]))
        along = base[1] - base[0]
        parts.append(sweep(np.array([base[0] + out[0] * (wide - 0.02), base[0] + out[0] * (wide + 0.14)]) - UP * 0.3, np.tile(along / np.linalg.norm(along), (2, 1)), circle(0.0, 0.0, 0.04, 8), smooth=True))
    return parts


def pipe_rail(edge, spec):
    start, end = spec["deck"]
    _, high = KERB["pipe"]
    base, out = edge.at(samples(start + 0.05, end - 0.05, 0.4))
    parts = [sweep(base, out, circle(0.2, top, radius, 10), smooth=True) for top, radius in ((1.02, 0.045), (0.76, 0.027), (0.5, 0.027))]
    for top, radius in ((1.02, 0.045), (0.76, 0.027), (0.5, 0.027)):
        for row, sign in ((0, -1), (-1, 1)):
            way = (base[1] - base[0]) if row == 0 else (base[-1] - base[-2])
            way = way / np.linalg.norm(way) * sign
            tip = base[row] + out[row] * 0.2 + UP * top
            rings = [circle(0.0, 0.0, radius * k, 10) for k in (1.0, 0.8, 0.45, 0.05)]
            steps = (0.0, radius * 0.5, radius * 0.85, radius)
            p = np.array([[tip + way * d + out[row] * x + UP * y for x, y in ring] for ring, d in zip(rings, steps)])
            n = p - (tip - way * radius * 0.2)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
            t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]])
            parts.append(wound(p.reshape(-1, 3), np.full((p.shape[0] * p.shape[1], 2), 0.5), n.reshape(-1, 3), t))
    count = max(round((end - start - 0.9) / 2.0), 1)
    for s in np.linspace(start + 0.45, end - 0.45, count + 1):
        foot, look = edge.at(np.array([s - 0.05, s + 0.05]))
        along = (foot[1] - foot[0]) / np.linalg.norm(foot[1] - foot[0])
        foot, look = foot.mean(0) + UP * high, look[0]
        parts.append(brick(foot + look * 0.27, along, look, (0.2, 0.012, 0.16)))
        low = [foot + look * x + along * e for x, e in ((0.205, -0.007), (0.345, -0.007), (0.345, 0.007), (0.205, 0.007))]
        top = [foot + UP * (1.0 - high) + look * x + along * e for x, e in ((0.205, -0.007), (0.275, -0.007), (0.275, 0.007), (0.205, 0.007))]
        parts.append(prism(low, top))
        parts.append(brick(foot + look * 0.215, along, look, (0.07, 1.0 - high, 0.012)))
        parts += [brick(foot + look * x + along * e + UP * 0.012, along, look, (0.022, 0.02, 0.022)) for x in (0.215, 0.325) for e in (-0.07, 0.07)]
    return parts


def picket_rail(edge, spec):
    start, end = spec["deck"]
    _, high = KERB["picket"]
    top = 1.02
    base, out = edge.at(samples(start + 0.1, end - 0.1, 0.4))
    parts = [sweep(base, out, box_profile(0.165, 0.315, top - 0.055, top)), sweep(base, out, box_profile(0.2, 0.28, 0.31, 0.37))]
    plate = []
    for k, s in enumerate((start + 0.1, end - 0.1)):
        foot, look = edge.at(np.array([s - 0.05, s + 0.05]))
        along = (foot[1] - foot[0]) / np.linalg.norm(foot[1] - foot[0])
        foot, look = foot.mean(0) + UP * high, look[0]
        parts.append(brick(foot + look * 0.24, along, look, (0.13, top + 0.012 - high, 0.24)))
        if spec.get("plate") and k == 0:
            c = foot + look * 0.24 - along * 0.067
            corners = [c + look * 0.05 + UP * 0.12, c - look * 0.05 + UP * 0.12, c - look * 0.05 + UP * 0.74, c + look * 0.05 + UP * 0.74]
            p, _, n, t = face(corners, -along)
            u = 0.5 + (p - c) @ np.cross(along, UP) / 0.1
            plate.append((p, np.c_[u, 1 - (p[:, 1] - corners[0][1]) / 0.62], n, t))
    posts = max(round((end - start) / 2.1), 1)
    for s in np.linspace(start + 0.1, end - 0.1, posts + 1)[1:-1]:
        foot, look = edge.at(np.array([s - 0.05, s + 0.05]))
        along = foot[1] - foot[0]
        parts.append(brick(foot.mean(0) + UP * high + look[0] * 0.24, along, look[0], (0.07, top - 0.05 - high, 0.1)))
    count = max(round((end - start - 0.4) / 0.14), 2)
    for s in np.linspace(start + 0.25, end - 0.25, count):
        foot, look = edge.at(np.array([s - 0.05, s + 0.05]))
        along = foot[1] - foot[0]
        parts.append(brick(foot.mean(0) + UP * 0.37 + look[0] * 0.24, along, look[0], (0.04, top - 0.42, 0.012)))
    return parts, plate


def wall(a, b, top, bottom, away, thick=0.5):
    a, b, away = np.asarray(a, float), np.asarray(b, float), np.asarray(away, float)
    low = np.array([[a[0], bottom, a[2]], [b[0], bottom, b[2]], [b[0], bottom, b[2]] + away * thick, [a[0], bottom, a[2]] + away * thick])
    high = low.copy()
    high[:, 1] = [top[0], top[1], top[1], top[0]]
    return prism(low, high, skip=("bottom",))


def structure(road, bridge, dem, origin=ORIGIN):
    found = channel(road, bridge, dem)
    edges = {name: Edge(road, name, origin) for name in ("left", "right")}
    reach = {name: KERB[bridge[name]["rail"]][0] if bridge[name] else 0.0 for name in edges}
    ends = {}
    for name in edges:
        p, n, z = found[name]["p"], found[name]["n"], found[name]["z"]
        ends[name] = [(p[k], n[k], z[k]) for k in range(2)]
    under, beds, water = [], [], []
    lowest = min(found[name]["z"].mean() + found[name]["bed"] for name in edges) - 0.7
    middle = np.mean([found[name]["p"].mean(0) for name in edges], 0)
    for k in range(2):
        (pr, nr, zr), (pl, nl, zl) = ends["right"][k], ends["left"][k]
        way = (pl - pr) / np.linalg.norm(pl - pr)
        a = pr - way * reach["right"] / max(abs(way @ nr), 0.3)
        b = pl + way * reach["left"] / max(abs(way @ nl), 0.3)
        normal = np.array([-way[1], way[0]])
        normal = normal if normal @ ((pr + pl) / 2 - middle) > 0 else -normal
        corners = to_track(np.array([[*a, 0.0], [*b, 0.0]]), origin)
        under.append(wall(corners[0], corners[1], (zr - SLAB + 0.02, zl - SLAB + 0.02), lowest, np.array([normal[0], 0.0, -normal[1]])))
    if not bridge["left"]:
        (pa, na, za), (pb, _, zb) = ends["left"]
        corners = to_track(np.array([[*pa, 0.0], [*pb, 0.0]]), origin)
        under.append(wall(corners[0], corners[1], (za - 0.05, zb - 0.05), lowest, np.array([na[0], 0.0, -na[1]]), 0.3))
    spans = [bridge[name]["deck"] for name in edges if bridge[name]]
    s = samples(min(a for a, _ in spans), max(b for _, b in spans))
    rows = []
    for name in ("right", "left"):
        base, out = edges[name].at(s)
        rows.append(base + out * reach[name] - UP * SLAB)
    grid = np.stack(rows, 1)
    wide = np.linalg.norm(grid[:, 1] - grid[:, 0], axis=1)
    uv = np.stack([np.c_[s, np.zeros(len(s))], np.c_[s, wide]], 1) / TILE
    i = np.arange(len(s) * 2).reshape(-1, 2)
    t = np.concatenate([np.c_[i[:-1, 0], i[:-1, 1], i[1:, 1]], np.c_[i[:-1, 0], i[1:, 1], i[1:, 0]]])
    under.append(wound(grid.reshape(-1, 3), uv.reshape(-1, 2), np.tile(-UP, (len(s) * 2, 1)), t))
    ring = outline(found)
    level = bed_level(found, ring)
    beds.append(face(to_track(np.c_[ring, level + 0.04], origin), UP, 1.6))
    centre = ring.mean(0)
    axis = (ring[2] + ring[3] - ring[0] - ring[1]) / 2
    across = (ring[1] + ring[2] - ring[0] - ring[3]) / 2
    stream = np.array([centre + axis * f + across * g for f, g in ((-0.5, -0.24), (-0.5, 0.24), (0.5, 0.24), (0.5, -0.24))])
    water.append(face(to_track(np.c_[stream, bed_level(found, stream) + 0.11], origin), UP, 1.2))
    return {"v_bunder": under, "streambed": beds, "streamwater": water}


def joints(road, bridge, origin=ORIGIN):
    spans = [bridge[name]["deck"] for name in ("left", "right") if bridge[name]]
    f = np.linspace(0, 1, road.heights.shape[1])
    flat, level = road.position(f), road.surface(f)
    parts = []
    for s in (min(a for a, _ in spans) - 0.05, max(b for _, b in spans) + 0.05):
        lines = []
        for at in (s - 0.04, s + 0.04):
            i = int(np.clip(np.searchsorted(road.s, at) - 1, 0, len(road.s) - 2))
            w = (at - road.s[i]) / (road.s[i + 1] - road.s[i])
            lines.append(to_track(np.c_[flat[i] * (1 - w) + flat[i + 1] * w, level[i] * (1 - w) + level[i + 1] * w + 0.012], origin))
        p = np.stack(lines, 1).reshape(-1, 3)
        across = run(lines[0])
        uv = np.stack([np.c_[across, np.zeros(len(across))], np.c_[across, np.full(len(across), 0.08)]], 1).reshape(-1, 2) / 0.32
        i = np.arange(len(p)).reshape(-1, 2)
        t = np.concatenate([np.c_[i[:-1, 0], i[:-1, 1], i[1:, 1]], np.c_[i[:-1, 0], i[1:, 1], i[1:, 0]]])
        parts.append(wound(p, uv, np.tile(UP, (len(p), 1)), t))
    return parts


def built(road, bridge, dem, origin=ORIGIN):
    made = {"bjoint": joints(road, bridge, origin)}
    for name in ("left", "right"):
        spec = bridge[name]
        if not spec:
            continue
        true = edge = Edge(road, name, origin)
        if spec["rail"] == "picket":
            edge = Chord(edge, *spec["deck"])
        block, gap = SKINS[spec["rail"]]
        made.setdefault(block, []).extend(kerb(edge, spec))
        made.setdefault(gap, []).extend(leaves(true, edge, spec) if "leaves" in spec else [filler(true, edge, spec)])
        if spec["rail"] != "beam":
            made["bjoint"] += drains(edge, spec)
        if spec["rail"] == "pipe":
            made.setdefault("v_brail", []).extend(pipe_rail(edge, spec))
        if spec["rail"] == "picket":
            bars, plate = picket_rail(edge, spec)
            made.setdefault("v_bpicket", []).extend(bars)
            if plate:
                made["v_built"] = plate
    made.update(structure(road, bridge, dem, origin))
    return {name: join(parts) for name, parts in made.items()}


def gather(road, dem, origin=ORIGIN):
    parts = {}
    for bridge in BRIDGES:
        if not present(road, bridge):
            continue
        for name, part in built(road, bridge, dem, origin).items():
            parts.setdefault(name, []).append(part)
    return parts


def footbridge(ground, a, b):
    p = ground.put([a, b])
    level = p[:, 1].max() + 0.05
    p[:, 1] = level
    reach = np.linalg.norm(p[1] - p[0])
    way = (p[1] - p[0]) / reach
    side = np.cross(way, UP)
    middle = p.mean(0)
    deck = [brick(middle - UP * 0.22, way, side, (reach + 0.5, 0.22, 1.4))]
    deck += [brick(middle + side * e * 0.64 - UP * 0.5, way, side, (reach - 1.0, 0.3, 0.12)) for e in (-1, 1)]
    deck += [brick(middle + side * e * 0.62, way, side, (reach + 0.5, 0.08, 0.12)) for e in (-1, 1)]
    rails = []
    for e in (-0.62, 0.62):
        base = np.linspace(p[0] - way * 0.2, p[1] + way * 0.2, 9) + side * e
        out = np.tile(side, (len(base), 1))
        rails += [sweep(base, out, circle(0.0, h, r, 8), smooth=True) for h, r in ((1.0, 0.03), (0.55, 0.021))]
        for k in np.linspace(0.0, reach, max(round(reach / 1.5), 1) + 1):
            foot = p[0] + way * k + side * e
            rails.append(brick(foot + UP * 0.08, way, side, (0.12, 0.01, 0.1)))
            rails.append(post(foot - UP * 0.1, 1.1, 0.024))
    return {"v_bconc": join(deck), "v_red": join(rails)}


def post(foot, high, radius, sides=8):
    a = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.c_[np.cos(a), np.zeros(sides + 1), np.sin(a)]
    p = np.stack([foot + ring * radius, foot + UP * high + ring * radius])
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 0.3, sides + 1)[None], np.array([0.0, high / TILE])[:, None]), -1)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]])
    return wound(p.reshape(-1, 3), uv.reshape(-1, 2), np.broadcast_to(ring, p.shape).reshape(-1, 3).copy(), t)


def cloud(seed, shape, scale):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), scale, mode="wrap")
    return f / f.std()


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return (t * t * (3 - 2 * t))[..., None]


def painted(colour, seed, rust, size=512):
    shape = (size, size)
    a = np.full((size, size, 3), colour, float) * (1 + 0.035 * cloud(seed, shape, 18) + 0.02 * cloud(seed + 1, shape, 1.5))[..., None]
    chalk = ramp(cloud(seed + 2, shape, 30), 0.2, 1.8)
    a = a * (1 - 0.25 * chalk) + np.array([214.0, 218.0, 214.0]) * 0.25 * chalk
    grime = ramp(cloud(seed + 3, shape, (26, 5)), 0.4, 2.2)
    a = a * (1 - 0.3 * grime) + np.array([92.0, 96.0, 78.0]) * 0.3 * grime
    field = cloud(seed + 4, shape, 7) + 0.7 * cloud(seed + 5, shape, 1.6)
    spot = ramp(field, 2.6 - 1.6 * rust, 3.3 - 1.6 * rust)
    halo = ramp(field, 1.9 - 1.6 * rust, 3.0 - 1.6 * rust)
    a = a * (1 - 0.35 * halo) + np.array([150.0, 96.0, 58.0]) * 0.35 * halo
    a = a * (1 - spot) + np.array([96.0, 54.0, 32.0]) * (1 + 0.2 * cloud(seed + 6, shape, 1.2))[..., None] * spot
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def cast(source, seed, gain, tint=(1.0, 1.0, 1.0), moss=0.0, size=512):
    a = np.asarray(Image.open(source).convert("RGB").resize((size, size), Image.LANCZOS)).astype(float)
    grey = a.mean(-1, keepdims=True)
    a = (a * 0.35 + grey * 0.65) * gain * np.array(tint)
    shape = (size, size)
    stain = ramp(cloud(seed, shape, (30, 7)) + 0.5 * cloud(seed + 1, shape, 3), 0.5, 2.4)
    a = a * (1 - 0.45 * stain) + np.array([104.0, 84.0, 62.0]) * 0.45 * stain
    dark = ramp(cloud(seed + 2, shape, 22), 0.6, 2.2)
    a *= 1 - 0.28 * dark
    green = ramp(cloud(seed + 3, shape, 14) + 0.6 * cloud(seed + 4, shape, 2), 1.4 - 1.6 * moss, 2.6 - 1.6 * moss) * min(moss * 2, 1)
    a = a * (1 - 0.6 * green) + np.array([74.0, 88.0, 46.0]) * 0.6 * green
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def flowing(seed=71, size=512):
    shape = (size, size)
    a = np.full((size, size, 3), (46.0, 58.0, 50.0))
    depth = cloud(seed, shape, 40)[..., None]
    a = a * (1 + 0.1 * depth) + np.array([22.0, 20.0, 10.0]) * np.clip(depth, 0, 2)
    ripple = ramp(cloud(seed + 1, shape, (1.6, 9)) + 0.5 * cloud(seed + 2, shape, (1.0, 4)), 1.5, 2.8)
    a = a * (1 - 0.3 * ripple) + np.array([150.0, 164.0, 158.0]) * 0.3 * ripple
    stone = ramp(cloud(seed + 3, shape, 9), 1.5, 2.1)
    a = a * (1 - 0.5 * stone) + np.array([84.0, 82.0, 70.0]) * 0.5 * stone
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def seam(size=128):
    a = np.full((size, size, 3), (52.0, 52.0, 50.0))
    y = np.arange(size)[:, None] / size
    teeth = (np.arange(size)[None] // (size // 8)) % 2
    a *= np.where((abs(y - 0.5) < 0.12) | ((abs(y - 0.5) < 0.3) & (teeth == 1)), 0.45, 1.0)[..., None]
    a *= (1 + 0.06 * cloud(77, (size, size), 2))[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def pictures(folder):
    concrete = folder / "concrete_wall_006" / "Diffuse.jpg"
    gravel = np.asarray(Image.open(folder / "gravel_floor_02" / "Diffuse.jpg").convert("RGB").resize((512, 512), Image.LANCZOS)).astype(float)
    wet = gravel * np.array([0.56, 0.56, 0.5]) * (1 - 0.3 * ramp(cloud(73, (512, 512), 24), 0.0, 1.6))
    return {
        "v_bconc": cast(concrete, 61, 1.08, tint=(1.0, 0.97, 0.92), moss=0.2),
        "v_bunder": cast(concrete, 63, 0.5, tint=(0.96, 1.0, 0.92), moss=0.55),
        "v_brail": painted((170, 196, 210), 65, 0.45),
        "v_bpicket": painted((96, 122, 125), 67, 0.3),
        "streambed": Image.fromarray(np.clip(wet, 0, 255).astype(np.uint8)),
        "streamwater": flowing(),
        "bjoint": seam(),
    }
