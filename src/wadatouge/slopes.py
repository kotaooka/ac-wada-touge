import numpy as np
from PIL import Image
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    median_filter,
    sobel,
    uniform_filter1d,
)
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .mesh import dense_edge, inside_road, to_track
from .roadside import outward
from .scenery import join
from .street import pipe
from .walls import SIZE, blotch, greyed, load, mossed, net, ramp

STEP = 0.15
REACH = np.arange(0.3, 10.01, STEP)
SHELF = 0.3
TILE = 3.0
LIFT = 0.1
LOW = 0.25
UP = np.array([0.0, 1.0, 0.0])
SKINS = {
    "net": {"foot": 0.7, "rough": 0.13, "look": "rockface"},
    "frame": {"foot": 0.7, "rough": 0.11, "look": "rockface", "beams": True},
    "lattice": {"foot": 0.0, "rough": 0.0, "look": "footwall", "straight": True, "beams": True, "grid": (2.0, 0.6, 0.2, 0.13)},
    "mortar": {"foot": 0.0, "rough": 0.07, "look": "shotcrete"},
    "concrete": {"foot": 0.0, "rough": 0.0, "look": "concrete", "straight": True, "cap": True},
    "blocks": {"foot": 0.0, "rough": 0.0, "look": "blocks", "straight": True, "cap": True},
    "masonry": {"foot": 0.0, "rough": 0.03, "look": "masonry", "straight": True},
}


CAP = {"lattice": 1.3, "masonry": 1.5, "blocks": 2.4, "concrete": 2.2}


def spread(rise, style):
    first, last, there = extent(rise, LOW)
    most = CAP.get(style)
    if most is None:
        return first, last, there
    rows = np.arange(len(rise))
    base = rise[rows, np.clip(first.astype(int), 0, rise.shape[1] - 1)]
    over = np.maximum.accumulate(rise, axis=1) - base[:, None] > most
    limit = np.where(over.any(axis=1), over.argmax(axis=1), rise.shape[1] - 1)
    limit = gaussian_filter1d(limit.astype(float), 2.0, mode="nearest")
    return first, np.maximum(np.minimum(last, limit), first + 1), there


def plain(style):
    return style.removesuffix("+net")


def netted(style):
    return style == "net" or style.endswith("+net")


def skinned(rows):
    return [r for r in rows if r["kind"] == "wall" and not r.get("size") and plain(r["style"]) in SKINS]


def shelf(road, rows, dem):
    out = []
    for row in skinned(rows):
        edge, away, z = outward(road, row["side"])
        k = (road.s >= row["start"]) & (road.s <= row["end"])
        if k.sum() < 4:
            continue
        level = gaussian_filter1d(z, 2, mode="nearest")[k]
        out.append(dense_edge(np.c_[edge[k] + away[k] * SHELF, level]))
        _, _, _, rise = sections(road, dem, row["side"], row["start"], row["end"])
        first, _, _ = extent(rise, LOW)
        front = np.maximum(REACH[0] + STEP * first - 0.3, SHELF + 0.1)
        high = rise[np.arange(len(first)), np.clip(first.astype(int) - 2, 0, None)]
        out.append(dense_edge(np.c_[edge[k] + away[k] * front[:, None], level + np.clip(high, 0, LOW)]))
    return out


def sections(road, dem, side, start, end):
    edge, away, z = outward(road, side)
    k = np.flatnonzero((road.s >= start) & (road.s <= end))
    spots = edge[k][:, None] + away[k][:, None] * REACH[None, :, None]
    level = gaussian_filter1d(z, 2, mode="nearest")[k]
    rise = dem.sample(spots[..., 0], spots[..., 1]) - level[:, None]
    shut = np.maximum.accumulate(inside_road(road, spots.reshape(-1, 2)).reshape(rise.shape), axis=1)
    for column in range(1, rise.shape[1]):
        bad = ~np.isfinite(rise[:, column]) | shut[:, column]
        rise[bad, column] = rise[bad, column - 1]
    rise = gaussian_filter(np.nan_to_num(rise), (2.0, 0.8), mode="nearest")
    return edge[k], away[k], level, rise


def extent(rise, low):
    grade = uniform_filter1d(np.gradient(rise, STEP, axis=1), 6, axis=1, mode="nearest")
    count = rise.shape[1]
    first, last, there = np.zeros(len(rise)), np.zeros(len(rise)), np.zeros(len(rise))
    for i, row in enumerate(rise):
        hit = np.flatnonzero(row[:22] >= low)
        if not len(hit):
            continue
        a = hit[0]
        stop = np.flatnonzero((grade[i, a:] < 0.6) | (row[a:] > 8.0))
        b = a + (stop[0] if len(stop) else count - 1 - a)
        if row[b] - row[a] > 0.3:
            first[i], last[i], there[i] = a, b, 1.0
    if there.any():
        fill = np.flatnonzero(there > 0)
        first, last = (np.interp(np.arange(len(rise)), fill, v[fill]) for v in (first, last))
    size = min(9, len(rise) // 2 * 2 + 1)
    first, last = (gaussian_filter1d(median_filter(v, size, mode="nearest"), 2.0, mode="nearest") for v in (first, last))
    there = np.clip(gaussian_filter1d(there, 1.5, mode="nearest") * 1.6 - 0.3, 0, 1)
    fade = np.clip(np.minimum(np.arange(len(rise)), np.arange(len(rise))[::-1]) / 3.0 + 0.2, 0, 1)
    return first, np.maximum(last, first + 1), there * fade


def sink(road, dem, rows, points, depth=0.7):
    out = np.array(points, float)
    d, i = cKDTree(road.centre).query(out[:, :2])
    across = (road.left[i] - road.right[i]) / road.width[i][:, None]
    shift = ((out[:, :2] - road.centre[i]) * across).sum(1)
    beyond = abs(shift) - road.width[i] / 2
    for row in skinned(rows):
        k = np.flatnonzero((road.s >= row["start"]) & (road.s <= row["end"]))
        if len(k) < 4:
            continue
        _, _, _, rise = sections(road, dem, row["side"], row["start"], row["end"])
        first, last, there = spread(rise, row["style"])
        far, near = np.zeros(len(road.s)), np.zeros(len(road.s))
        far[k] = (REACH[0] + STEP * last) * (there > 0.5)
        near[k] = np.maximum(REACH[0] + STEP * first - 0.24, SHELF + 0.16)
        inside = (d < 14) & ((shift > 0) == (row["side"] == "left")) & (beyond > near[i]) & (beyond < far[i] - 0.1)
        out[inside, 2] -= depth
    return out


def grid_mesh(points, uv, facing):
    rows, columns = points.shape[:2]
    normal = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    if (normal * facing).sum(-1).mean() < 0:
        normal = -normal
    i = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    p, n = points.reshape(-1, 3), normal.reshape(-1, 3)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    turn = (face * n[t[:, 0]]).sum(1) < 0
    t[turn] = t[turn][:, ::-1]
    return p, uv.reshape(-1, 2), n, t


def run(path):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def ribbon(path, normal, wide, proud, sink=0.1):
    way = np.gradient(path, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    side = np.cross(way, normal)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    u = run(path) / TILE
    foot = wide / 2 + 0.07
    lines = [path - side * foot - normal * sink, path - side * wide / 2 + normal * proud, path + side * wide / 2 + normal * proud, path + side * foot - normal * sink]
    v = np.cumsum([0, proud + sink, wide, proud + sink]) / TILE
    out = []
    for k, towards in ((0, -side), (1, normal), (2, side)):
        p = np.stack([lines[k], lines[k + 1]], 1)
        uv = np.stack([np.c_[u, np.full(len(u), v[k])], np.c_[u, np.full(len(u), v[k + 1])]], 1)
        points, uv, n, t = grid_mesh(p, uv, towards[:, None])
        n = n + 1.1 * np.repeat(normal, 2, axis=0)
        out.append((points, uv, n / np.linalg.norm(n, axis=1, keepdims=True), t))
    return join(out)


def surface(edge, away, level, rise, first, last, there, straight, origin, rows, foot):
    count = len(edge)
    points = np.zeros((count, rows, 3))
    length = np.zeros(count)
    x = np.arange(rise.shape[1])
    for i in range(count):
        q = np.linspace(first[i], last[i], 48)
        t, h = REACH[0] + STEP * q, np.interp(q, x, rise[i])
        if straight:
            t0 = max(REACH[0] + STEP * first[i] - 0.25, SHELF + 0.02)
            t, h = np.linspace(t0, max(t[-1], t0 + 0.15), 48), np.linspace(-0.3, h[-1], 48)
            h = h[0] + (h - h[0]) * there[i]
        else:
            h = np.maximum(np.maximum.accumulate(h), foot)
            h = h[0] * min(there[i] * 3, 1) + (h - h[0]) * there[i]
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(t), np.diff(h)))]
        length[i] = arc[-1]
        at = np.linspace(0, arc[-1], rows)
        t, h = np.interp(at, arc, t), np.interp(at, arc, h)
        points[i] = to_track(np.c_[edge[i] + away[i] * t[:, None], level[i] + h], origin)
    return points, length


def wall(road, dem, row, origin=ORIGIN, seed=0):
    kind = SKINS[plain(row["style"])]
    edge, away, level, rise = sections(road, dem, row["side"], row["start"], row["end"])
    if len(edge) < 4:
        return {}
    first, last, there = spread(rise, row["style"])
    if not there.any():
        return {}
    out3 = np.c_[away[:, 0], np.zeros(len(away)), -away[:, 1]]
    spacing = 0.3 if kind["rough"] else 0.8
    tallest = float(((last - first) * STEP * 1.6).max())
    rows = int(np.clip(np.ceil(tallest / spacing), 3, 40))
    points, length = surface(edge, away, level, rise, first, last, there, kind.get("straight"), origin, rows, kind["foot"])
    flat = grid_mesh(points, np.zeros((*points.shape[:2], 2)), -out3[:, None])
    normal = flat[2].reshape(points.shape)
    base = points + normal * LIFT
    along = run(base[:, rows // 2])
    arc = length[:, None] * np.linspace(0, 1, rows)[None]
    rng = np.random.default_rng(seed)
    bumps = sum(gaussian_filter(rng.standard_normal(points.shape[:2]), s, mode="nearest") * w for s, w in ((5, 6.0), (2, 2.0), (0.8, 0.8)))
    bumps = np.clip(bumps / max(bumps.std(), 1e-6) * 0.5, -1, 1)
    hold = np.clip(np.minimum(np.arange(rows), np.arange(rows)[::-1]) / 2.0, 0, 1)[None]
    skin = base + normal * (kind["rough"] * bumps * hold * there[:, None])[..., None]
    uv = np.stack(np.broadcast_arrays(along[:, None] / TILE, -arc / TILE), -1)
    made = {kind["look"]: [grid_mesh(skin, uv, -out3[:, None])]}
    if kind["foot"]:
        made["footwall"] = [foot(edge, away, level, first, there, kind["foot"], along, origin)]
    if kind.get("beams"):
        made["beam"] = beams(base, normal, length, along, *kind.get("grid", ()))
    if kind.get("cap"):
        made["beam"] = [ribbon(base[:, -1], UP * np.ones((len(base), 3)), 0.34, 0.12)]
    if netted(row["style"]):
        made.update(netting(skin, normal, along, arc, there))
    return {k: join(v) for k, v in made.items()}


def netting(skin, normal, along, arc, there, proud=0.07, every=3.0):
    veil = skin + normal * proud
    uv = np.stack(np.broadcast_arrays(along[:, None], -arc), -1)
    ropes = []
    marks = np.arange(every / 2, along[-1], every)
    for at in marks:
        i = int(np.argmin(abs(along - at)))
        if there[i] > 0.5:
            ropes.append(pipe(veil[i] + normal[i] * 0.015, 0.007, 5))
    low = min(1, veil.shape[1] - 1)
    keep = there > 0.5
    if keep.sum() > 1:
        ropes.append(pipe(veil[keep, low] + normal[keep, low] * 0.02, 0.009, 5))
    made = {"chain": [grid_mesh(veil, uv, normal)]}
    if ropes:
        made["wire"] = ropes
    return made


def foot(edge, away, level, first, there, high, along, origin):
    back = REACH[0] + STEP * first
    front = np.maximum(back - 0.24, SHELF - 0.04)
    tall = high * np.clip(there * 3, 0, 1)
    shape = ((front, -0.3 + 0 * tall), (front + 0.02, tall - 0.03), (front + 0.05, tall), (np.maximum(back + 0.16, front + 0.12), tall + 0.05))
    lines = [to_track(np.c_[edge + away * t[:, None], level + h], origin) for t, h in shape]
    out3 = np.c_[away[:, 0], np.zeros(len(away)), -away[:, 1]]
    v = np.array([-0.95, -0.2, -0.16, 0.0]) + 1.0
    parts = []
    for k, towards in ((0, -out3), (1, UP - out3), (2, UP * np.ones_like(out3))):
        p = np.stack([lines[k], lines[k + 1]], 1)
        uv = np.stack([np.c_[along / TILE, np.full(len(along), 1 - v[k])], np.c_[along / TILE, np.full(len(along), 1 - v[k + 1])]], 1)
        parts.append(grid_mesh(p, uv, towards[:, None]))
    return join(parts)


def beams(base, normal, length, along, across=2.0, rise=1.5, wide=0.36, proud=0.2):
    count, rows = base.shape[:2]
    parts = []
    levels = [*np.arange(0.3, length.max() - 0.4, rise), None]
    for level in levels:
        at = np.full(count, rows - 1.0) if level is None else np.clip(level / np.maximum(length, 1e-6), 0, 1) * (rows - 1)
        low = np.clip(np.floor(at).astype(int), 0, rows - 2)
        f = (at - low)[:, None]
        k = np.arange(count)
        path = base[k, low] * (1 - f) + base[k, low + 1] * f
        facing = normal[k, low] * (1 - f) + normal[k, low + 1] * f
        facing /= np.linalg.norm(facing, axis=1, keepdims=True)
        parts.append(ribbon(path, facing, wide, proud))
    for at in np.arange(across / 2, along[-1], across):
        i = int(np.argmin(abs(along - at)))
        if length[i] > 0.8:
            parts.append(ribbon(base[i], normal[i], wide, proud))
    return parts


def gather(road, dem, rows, origin=ORIGIN):
    groups = {}
    for number, row in enumerate(skinned(rows)):
        for name, part in wall(road, dem, row, origin, 700 + number).items():
            groups.setdefault(name, []).append(part)
    return groups


def bump(picture, strength=2.0, soft=0.8):
    h = gaussian_filter(np.asarray(picture, float).mean(-1) / 255, soft, mode="wrap")
    n = np.stack([-sobel(h, 1, mode="wrap") * strength, -sobel(h, 0, mode="wrap") * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(np.clip(n * 127.5 + 127.5, 0, 255).astype(np.uint8))


def gravel(folder):
    stones = load(folder / "gravel_floor_02" / "Diffuse.jpg")
    litter = load(folder / "forest_leaves_04" / "Diffuse.jpg")
    base = stones / stones.mean() * 92 * np.array([1.03, 1.0, 0.94]) * (1 + 0.1 * blotch(71, 60) + 0.05 * blotch(72, 12))[..., None]
    damp = 0.3 * ramp(blotch(73, 45), 0.2, 1.6)
    base = base * (1 - damp) + base * 0.62 * damp
    leaves = 0.55 * ramp(blotch(74, 25) + 0.5 * blotch(75, 4), 1.0, 1.9)
    return Image.fromarray(np.clip(base * (1 - leaves) + litter * 0.75 * leaves, 0, 255).astype(np.uint8))


def cobbles(count=9, seed=40):
    rng = np.random.default_rng(seed)
    cells = (np.stack(np.meshgrid(np.arange(count), np.arange(count), indexing="ij"), -1).reshape(-1, 2) + 0.5 + rng.uniform(-0.32, 0.32, (count * count, 2))) / count
    tone, warm = rng.uniform(0.7, 1.15, len(cells)), rng.uniform(-1, 1, len(cells))
    around = np.concatenate([cells + (i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    v, u = np.mgrid[:SIZE, :SIZE] / SIZE
    wobble = 0.006 * np.stack([blotch(seed + 1, 30), blotch(seed + 2, 30)], -1)
    d, i = cKDTree(around).query(np.stack([u, v], -1) + wobble, k=2)
    edge = (d[..., 1] - d[..., 0]) * count
    which = i[..., 0] % len(cells)
    dome = np.clip(edge / 0.5, 0, 1) ** 0.45
    joint = np.clip(edge / 0.09, 0, 1)
    grain = 1 + 0.06 * blotch(seed + 3, 1.2) + 0.05 * blotch(seed + 4, 4)
    stone = np.array([92, 92, 88]) + warm[which][..., None] * np.array([9, 5, -1])
    face = stone * (tone[which] * grain * (0.55 + 0.45 * dome))[..., None] * (0.3 + 0.7 * joint)[..., None]
    moss = 0.9 * ramp(blotch(seed + 5, (16, 30)) * 0.6 + blotch(seed + 6, 3) * 0.5 + 1.3 * (1 - joint) + 1.2 * (0.9 - tone[which]) + 0.4 * np.cos(v * 2 * np.pi), 0.6, 1.7)
    face = face * (1 - moss) + np.array([50, 72, 32]) * (0.75 + 0.25 * blotch(seed + 7, 1.5))[..., None] * moss
    relief = np.clip(255 * (0.15 + 0.75 * dome * joint + 0.08 * moss[..., 0]), 0, 255)[..., None] * np.ones(3)
    return relief, Image.fromarray(np.clip(face, 0, 255).astype(np.uint8))


def kenchi(stone, count=7, seed=60):
    v, u = np.mgrid[:SIZE, :SIZE] / SIZE
    a, b = (u + v) * count, (u - v) * count
    fa, fb = a % 1, b % 1
    edge = np.minimum(np.minimum(fa, 1 - fa), np.minimum(fb, 1 - fb))
    rng = np.random.default_rng(seed)
    table = rng.random((2 * count, 2 * count))
    each = table[np.floor(a).astype(int) % (2 * count), np.floor(b).astype(int) % (2 * count)]
    joint = np.clip(edge / 0.07, 0, 1)
    pillow = np.clip(edge / 0.3, 0, 1) ** 0.6
    rough = blotch(seed + 1, 2) * 0.5 + blotch(seed + 2, 0.8) * 0.3
    high = joint * (0.55 + 0.3 * pillow + 0.12 * each) + 0.08 * rough * joint
    face = stone * (0.72 + 0.3 * each + 0.1 * pillow)[..., None] * (0.45 + 0.55 * joint)[..., None]
    pale = 0.35 * ramp(blotch(seed + 3, 5) + 0.6 * blotch(seed + 4, 1.5), 1.1, 2.0)
    face = face * (1 - pale) + np.array([150, 152, 146]) * pale
    moss = 0.9 * ramp(blotch(seed + 5, (20, 40)) * 0.7 + blotch(seed + 6, 4) * 0.5 + 1.1 * (1 - joint) + 0.9 * (0.5 - each) + 0.5 * np.cos(v * 2 * np.pi), 0.5, 1.6)
    green = np.array([54, 78, 34]) * (0.75 + 0.25 * blotch(seed + 7, 1.5))[..., None]
    face = face * (1 - moss) + green * moss
    relief = np.clip(255 * (high + 0.1 * moss[..., 0]), 0, 255)[..., None] * np.ones(3)
    return relief, Image.fromarray(np.clip(face, 0, 255).astype(np.uint8))


def pictures(folder, made):
    rock = load(folder / "lichen_rock" / "Diffuse.jpg")
    concrete = load(folder / "concrete_wall_006" / "Diffuse.jpg")
    litter = load(folder / "forest_leaves_04" / "Diffuse.jpg")
    dark = mossed(greyed(rock, 54, 0.4) * np.array([0.94, 1.0, 0.88]) + litter * 0.08, 91, 0.35)
    face = net(dark, SIZE // 48)
    down = np.linspace(0, 1, SIZE)[:, None]
    wall = greyed(concrete, 78) * (1 + 0.07 * blotch(93, (8, 40)) + 0.05 * blotch(92, 3))[..., None]
    soot = 0.45 * ramp(blotch(89, (30, 60)) + 0.4 * blotch(90, 4), 0.2, 1.8)
    wall = wall * (1 - soot) + np.array([52, 54, 48]) * soot
    pale = (0.55 * ramp(blotch(94, (40, 25)) + 0.5 * blotch(95, 3) - 1.5 * np.abs(down - 0.55), 0.9, 1.6))
    wall = wall * (1 - pale) + np.array([128, 130, 122]) * pale
    green = (0.85 * ramp(blotch(96, (12, 50)) * 0.6 + blotch(88, 3) * 0.3 + 5.0 * np.abs(down - 0.45) ** 1.5, 1.0, 1.9))
    wall = wall * (1 - green) + np.array([58, 70, 40]) * (0.8 + 0.2 * blotch(87, 2))[..., None] * green
    spray = greyed(concrete, 78) * (1 + 0.06 * blotch(98, 6) + 0.05 * blotch(99, 1.5))[..., None] * np.array([1.08, 0.96, 0.86])
    runs = 0.4 * ramp(blotch(97, (90, 9)) + 0.5 * blotch(86, 20), 0.3, 1.9)
    spray = spray * (1 - runs) + np.array([50, 50, 46]) * runs
    tint = 0.45 * ramp(blotch(100, 12) + 0.4 * blotch(101, 3), 0.7, 1.9)
    spray = spray * (1 - tint) + np.array([70, 80, 50]) * tint
    spray = net(spray, SIZE // 40)
    lumps = np.clip(127 + 50 * blotch(98, 6) + 25 * blotch(99, 1.5), 0, 255)[..., None] * np.ones(3)
    out = {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in (("rockface", face), ("footwall", wall), ("shotcrete", spray))}
    out["rockface_nm"] = Image.open(folder / "lichen_rock" / "nor_dx.jpg").convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
    out["footwall_nm"] = bump(out["footwall"], 0.4, 1.5)
    out["shotcrete_nm"] = bump(lumps, 0.35, 3.0)
    bar = greyed(concrete, 62) * (1 + 0.08 * blotch(81, 5) + 0.05 * blotch(80, 1.5))[..., None]
    lichen = 0.55 * ramp(blotch(82, 7) + 0.4 * blotch(83, 2), 0.4, 1.7)
    out["beam"] = Image.fromarray(np.clip(bar * (1 - lichen) + np.array([58, 68, 42]) * lichen, 0, 255).astype(np.uint8))
    soil = greyed(litter, 78, 0.6) * (1 + 0.08 * blotch(79, 9))[..., None] * np.array([1.05, 0.98, 0.86])
    out["trailsoil"] = Image.fromarray(np.clip(soil, 0, 255).astype(np.uint8))
    relief, out["blocks"] = kenchi(greyed(rock, 60, 0.3))
    out["blocks_nm"] = bump(relief, 1.6, 0.9)
    relief, out["masonry"] = cobbles()
    out["masonry_nm"] = bump(relief, 1.6, 0.9)
    return out


BUMPY = ("rockface", "footwall", "shotcrete", "blocks", "masonry")
