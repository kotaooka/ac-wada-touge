import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

COLUMNS = 4
TALL = 4.0
FOOT = 2.0
SIZE = 2048
NEAR, MIDDLE = 12.0, 30.0
EDGE = 0.002
TONES = np.array([[126, 92, 70], [120, 100, 78], [98, 78, 61], [106, 98, 78]], float)
MOSS = np.array([74, 82, 44], float)
DAMP = np.array([52, 44, 35], float)


def cloud(rng, shape, blur):
    a = gaussian_filter(rng.standard_normal(shape), blur, mode="wrap")
    return (a - a.mean()) / a.std()


def ramp(a, low, high):
    return np.clip((a - low) / (high - low), 0, 1)


def scan(folder, name):
    wide = SIZE // COLUMNS
    return np.asarray(Image.open(Path(folder) / "japanese_cedar_bark" / f"{name}.jpg").convert("RGB").resize((wide, SIZE // 2), Image.LANCZOS), float)


def unscarred(a, share=0.37):
    rows = (np.arange(len(a)) + 0.5) / len(a)
    hide = ramp(0.085 - abs(rows - 0.215), 0, 0.03) + ramp(0.05 - abs(rows - 0.345), 0, 0.02)
    return a + (np.roll(a, int(share * len(a)), 0) - a) * np.clip(hide, 0, 1)[:, None, None]


def pictures(folder, seed=61):
    rng = np.random.default_rng(seed)
    colour, hollow, bump = (scan(folder, n) for n in ("Diffuse", "AO", "nor_dx"))
    colour = np.minimum(colour, gaussian_filter(colour, (6, 3, 0), mode="wrap") * 1.35)
    grain = colour / gaussian_filter(colour, (40, 40, 0), mode="wrap")
    groove = hollow[..., :1] / 255
    shape = (SIZE, SIZE // COLUMNS)
    bark, relief = [], []
    for k, tone in enumerate(TONES):
        shift = int(rng.integers(0, SIZE))
        fine, deep, bumps = (np.roll(np.concatenate([a if k % 2 else unscarred(a), unscarred(a)]), shift, 0) for a in (grain, groove, bump))
        strips = cloud(rng, shape, (90, 2.2))[..., None]
        broad = cloud(rng, shape, (160, 30))[..., None]
        a = tone * (1 + 1.3 * (fine - 1)) * (0.3 + 0.7 * ramp(deep, 0.35, 0.95)) * (1 + 0.13 * strips + 0.09 * broad)
        grey = a.mean(2, keepdims=True)
        a = a + (grey * [1.02, 1.0, 0.95] - a) * 0.55 * ramp(cloud(rng, shape, (70, 12))[..., None], 0.2, 1.6)
        bark.append(a)
        relief.append(bumps)
    bark, relief = np.concatenate(bark, 1), np.concatenate(relief, 1)
    relief[..., :2] = 127.5 + (relief[..., :2] - 127.5) * 1.5
    rows = int(SIZE * FOOT / TALL)
    up = (np.arange(rows) + 0.5)[:, None, None] / rows * FOOT
    foot = bark[:rows].copy()
    patch = np.concatenate([cloud(rng, (rows, SIZE // COLUMNS), (28, 9)) for _ in TONES], 1)[..., None]
    speck = np.concatenate([cloud(rng, (rows, SIZE // COLUMNS), 1.6) for _ in TONES], 1)[..., None]
    light = foot.mean(2, keepdims=True) / 90
    share = np.repeat([0.55, 0.8, 0.5, 1.0], SIZE // COLUMNS)[None, :, None]
    fade = ramp(FOOT - 0.15 - up, 0, 1.3)
    foot += (DAMP * light * 1.1 - foot) * 0.6 * ramp(0.45 - up + 0.12 * patch, 0, 0.45)
    foot += (MOSS * light - foot) * share * fade * ramp(patch + 0.35 * speck + 1.6 * fade - 1.1, 0, 1.1)
    shots = {"cedar_trunk": bark, "cedar_trunk_nm": relief, "cedar_foot": foot, "cedar_foot_nm": relief[:rows]}
    return {name: Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)) for name, a in shots.items()}


def skin(path, radius, heights, sides, seed, lobes):
    rng = np.random.default_rng(seed)
    path, radius = np.asarray(path, float), np.asarray(radius, float)
    y = np.asarray(heights, float)
    centre = np.c_[np.interp(y, path[:, 1], path[:, 0]), y, np.interp(y, path[:, 1], path[:, 2])]
    a = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi, sides + 1)
    above = np.maximum(y, 0)[:, None]
    count, turn, bend = rng.integers(4, 7), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    swell = 1 + lobes * (0.14 * np.exp(-above / 0.45) * np.cos(count * a + turn) + 0.035 * np.cos(2 * a + bend + 0.25 * above) + 0.02 * np.cos(3 * a - bend + 0.9 * above))
    r = np.interp(y, path[:, 1], radius)[:, None] * swell
    p = centre[:, None] + np.stack([np.cos(a) * r, np.zeros_like(r), np.sin(a) * r], -1)
    round_ = np.concatenate([p[:, -2:-1], p, p[:, 1:2]], 1)
    across = round_[:, 2:] - round_[:, :-2]
    along = np.gradient(p, axis=0)
    n = np.cross(along, across)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    out = p - centre[:, None]
    n[(n * out).sum(2) < 0] *= -1
    return p, n


def sheet(p, n, v, column):
    rings, wide = p.shape[:2]
    u = (column + EDGE + np.linspace(0, 1, wide) * (1 - 2 * EDGE)) / COLUMNS
    uv = np.stack(np.broadcast_arrays(u[None], np.asarray(v, float)[:, None]), -1)
    i = np.arange(rings * wide).reshape(rings, wide)
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[3], q[2]], np.c_[q[0], q[2], q[1]]])
    return p.reshape(-1, 3), uv.reshape(-1, 2), n.reshape(-1, 3), t


def snags(path, radius, seed, top, count, reach=1.1):
    rng = np.random.default_rng(seed + 1)
    y = np.sort(rng.uniform(2.3, max(top, 3.0), count))
    heading = np.arange(count) * 2.39996 + rng.normal(0, 0.5, count)
    length = np.clip(rng.lognormal(-1.1, 0.55, count), 0.12, reach)
    parts = []
    for h, a, far in zip(y, heading, length):
        foot = np.array([np.interp(h, path[:, 1], path[:, 0]), h, np.interp(h, path[:, 1], path[:, 2])])
        way = np.array([np.cos(a), rng.uniform(-0.45, 0.15), np.sin(a)])
        side = np.array([-np.sin(a), 0, np.cos(a)])
        rise = np.cross(way, side)
        start = np.interp(h, path[:, 1], radius) * 0.85
        thick = 0.011 + 0.014 * far
        ring = np.linspace(0, 2 * np.pi, 4)
        out = np.cos(ring)[:, None] * side + np.sin(ring)[:, None] * rise
        line = foot + way * start, foot + way * (start + far * 0.55) - [0, 0.04 * far, 0], foot + way * (start + far) - [0, 0.16 * far, 0]
        p = np.stack([at + out * thick * k for at, k in zip(line, (1.0, 0.75, 0.3))])
        n = np.broadcast_to(out / np.linalg.norm(out, axis=1, keepdims=True), p.shape)
        x, uv, m, t = sheet(p, n, h / TALL + np.array([0, far * 0.55, far]) / TALL, int(rng.integers(0, COLUMNS)))
        face = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
        turned = (face * m[t].mean(1)).sum(1) < 0
        t[turned] = t[turned][:, ::-1]
        parts.append((x, uv, m, t))
    return parts


def joined(parts):
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (*(np.concatenate([p[i] for p in parts]) for i in range(3)), np.concatenate([p[3] + b for p, b in zip(parts, base)]))


def trunk(path, radius, seed, distance, crown=0.35):
    path, radius = np.asarray(path, float), np.asarray(radius, float)
    column = int(np.random.default_rng(seed + 2).integers(0, COLUMNS))
    top = path[-1, 1]
    if distance >= MIDDLE:
        p, n = skin(path, radius, path[:, 1], 7, seed, 0.0)
        return {"cedar_trunk": sheet(p, n, path[:, 1] / TALL, column)}
    near = distance < NEAR
    low = [path[0, 1], 0.0, 0.15, 0.4, 0.9, FOOT] if near else [path[0, 1], 0.0, 0.35, FOOT]
    high = np.linspace(FOOT, top, 8 if near else 5)
    p, n = skin(path, radius, np.r_[low, high[1:]], 10 if near else 7, seed, 1.0)
    k = len(low)
    foot = sheet(p[:k], n[:k], np.clip(np.array(low) / FOOT, 0.002, 0.998), column)
    bole = sheet(p[k - 1 :], n[k - 1 :], high / TALL, column)
    return {"cedar_trunk": joined([bole, *snags(path, radius, seed, crown * top, 10 if near else 4, float(np.clip(0.12 * distance, 0.2, 1.1)))]), "cedar_foot": foot}


def dressed(points, distance, rings=6):
    ring = np.asarray(points, float).reshape(rings, -1, 3)[:, :-1]
    middle = ring.mean(1)
    radius = np.linalg.norm(ring[:, 0] - middle, axis=1)
    root = middle[0] + [0, 0.5, 0]
    made = trunk(middle - root, radius, seeded(root[0], root[2]), distance)
    return {name: (part[0] + root, *part[1:]) for name, part in made.items()}


def seeded(x, z):
    return zlib.crc32(np.round([x, z], 1).astype(np.float32).tobytes())
