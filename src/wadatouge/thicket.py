import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from . import bridges, sideroad, signs, summit
from .grid import ORIGIN
from .mesh import dense_edge, inside_road, to_track
from .paint import weeds
from .roadside import outward

CELLS = np.array([[i % 4 / 4, i // 4 / 2, (i % 4 + 1) / 4, (i // 4 + 1) / 2] for i in range(8)])
DENSE, MIXED, LOW = (0, 1, 2, 4), (3, 5, 6), (7,)
SPAN = 60.0
FRONT, BACK = 7.0, 5.0
STRIP = 0.6
OVER = 0.4
TOWN = (3425.0, 3455.0)
BARE = ("net", "mortar", "frame", "lattice", "bank")
STONE = ("masonry", "blocks", "rubble", "v_")
KEPT_CLEAR = {"mirror": 1.2, "grate": 1.5, "manhole": 1.2, "stairs": 1.2, "gate": 6.0, "junction": 2.0, "pole": 0.7, "barrier": 3.0, "board": 1.0, "trailside": 1.0, "house": 1.0, "summit": 1.5}
BOTH = ("gate", "barrier", "junction", "grate")
OPEN = ("shoulder", "pulloff")
UP = np.array([0.0, 1.0, 0.0])
EDGE = 0.42
TILE = 3.0
LIFT = 0.02
QUAD = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])


def between(road, row, margin):
    return (road.s >= row["start"] - margin) & (road.s <= row["end"] + margin)


def growth(road, rows, side):
    much = np.full(len(road.s), 0.72)
    for row in rows:
        if row["side"] != side:
            continue
        style = row.get("style", "")
        if row["kind"] == "wall":
            much[between(road, row, 0.0)] = 0.38 if any(k in style for k in BARE) else 1.0 if style.startswith(STONE) else 0.8
        elif row["kind"] in ("rail", "kerb", "fence"):
            here = between(road, row, 0.0)
            much[here] = np.maximum(much[here], 0.95)
    return much * (1 - np.clip((road.s - TOWN[0]) / (TOWN[1] - TOWN[0]), 0, 1))


def kept_clear(road, rows, side):
    out = np.zeros(len(road.s), bool)
    for row in rows:
        margin = KEPT_CLEAR.get(row["kind"])
        if margin is not None and (row["side"] == side or row["kind"] in BOTH):
            out |= between(road, row, margin)
    for bridge in bridges.BRIDGES:
        if bridge[side]:
            out |= (road.s >= bridge[side]["deck"][0] - 0.5) & (road.s <= bridge[side]["deck"][1] + 0.5)
    return out


def open_ground(road, rows, side):
    out = np.zeros(len(road.s), bool)
    for row in rows:
        if row["kind"] in OPEN and row["side"] == side:
            out |= between(road, row, 0.5)
    return out


def card(root, high, wide, turn, cell, lean):
    side = np.array([np.cos(turn), 0.0, np.sin(turn)]) * wide / 2
    top = UP * high + lean
    p = np.array([root - side - UP * 0.04, root + side - UP * 0.04, root + side + top, root - side + top])
    u0, v0, u1, v1 = CELLS[cell]
    uv = np.array([[u0, v1 - 0.004], [u1, v1 - 0.004], [u1, v0 + 0.004], [u0, v0 + 0.004]])
    n = np.tile(UP * 0.9 + np.array([np.sin(turn), 0.0, -np.cos(turn)]) * 0.2, (4, 1))
    return p, uv, n / np.linalg.norm(n, axis=1, keepdims=True), QUAD


def clump(rng, size, count=3):
    parts = []
    first = rng.uniform(0, np.pi)
    for k in range(count):
        high = size * rng.uniform(0.75, 1.15)
        root = np.r_[rng.normal(0, 0.08 * size), 0.0, rng.normal(0, 0.08 * size)]
        cell = rng.choice(DENSE if rng.random() < 0.7 else MIXED)
        parts.append(card(root, high, high * rng.uniform(1.0, 1.3), first + k * np.pi / count + rng.normal(0, 0.2), cell, np.r_[rng.normal(0, 0.1 * high), 0.0, rng.normal(0, 0.1 * high)]))
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (*(np.concatenate([p[i] for p in parts]) for i in range(3)), np.concatenate([p[3] + b for p, b in zip(parts, base, strict=True)]))


def spots(road, rows, side, rng):
    edge, out, _ = outward(road, side)
    length = road.s[-1] - road.s[0]
    much, clear, bare = growth(road, rows, side), kept_clear(road, rows, side), open_ground(road, rows, side)
    made = []
    for front, count in ((True, int(length * FRONT)), (False, int(length * BACK))):
        at = rng.uniform(2, len(road.s) - 3, count)
        i, f = at.astype(int), (at % 1)[:, None]
        base, way = edge[i] * (1 - f) + edge[i + 1] * f, out[i] * (1 - f) + out[i + 1] * f
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        away = rng.uniform(0.06, STRIP, count) if front else STRIP + rng.gamma(2.0, 0.6, count)
        spot = base + way * away[:, None]
        thick = weeds(spot[:, 0], spot[:, 1])
        chance = much[i] * ((0.5 + 0.7 * thick) if front else (0.45 + 0.6 * thick))
        keep = (rng.random(count) < chance) & ~clear[i] & ~bare[i] & (away < 3.6)
        tall = rng.random(count) < (0.2 if front else 0.5)
        high = np.where(tall, rng.uniform(0.6, 0.95, count), rng.uniform(0.3, 0.6, count)) * (0.8 + 0.4 * thick)
        if not front:
            high = high * 1.4
        made.append((spot[keep], base[keep], way[keep], away[keep], high[keep], road.s[i][keep], np.full(int(keep.sum()), front)))
    return tuple(np.concatenate(v) for v in zip(*made, strict=True))


def overgrowth(road, ground, rows=(), pads=(), sides=(), solids=None, seed=47, origin=ORIGIN):
    rng = np.random.default_rng(seed)
    centre = cKDTree(road.centre)
    found = []
    for side in ("left", "right"):
        spot, base, way, away, high, s, front = spots(road, rows, side, rng)
        z0 = ground.sample(*base.T)
        start = to_track(np.c_[base, np.nan_to_num(z0) + np.where(front, 0.45, 1.0)], origin)
        root, good = np.zeros((len(spot), 3)), np.zeros(len(spot), bool)
        for nearer in (1.0, 0.45, 0.2):
            k = np.flatnonzero(~good & (front | (nearer == 1.0)))
            if not len(k):
                break
            reach = np.maximum(away[k] * nearer, 0.05)
            here = base[k] + way[k] * reach[:, None]
            z = ground.sample(*here.T)
            gap, i = centre.query(here)
            ok = np.isfinite(z) & np.isfinite(z0[k]) & (gap > road.width[i] / 2 + 0.04) & ~inside_road(road, here)
            ok &= np.abs(np.nan_to_num(z - z0[k])) < np.where(front[k], 0.5, 2.5)
            if len(pads):
                ok &= ~summit.covered(here, pads, 0.3)
            if len(sides):
                ok &= ~sideroad.covered(sides, here, 0.4)
            if len(rows):
                ok &= ~signs.hidden(road, rows, here, 4.0, 0.9)
            foot = to_track(np.c_[here, np.nan_to_num(z)], origin)
            if solids is not None:
                ok &= ~(solids.top(foot[:, 0], foot[:, 2]) > foot[:, 1] + 0.03) & ~solids.crossed(start[k], foot + UP * 0.12)
            root[k[ok]], away[k[ok]] = foot[ok], reach[ok]
            good[k[ok]] = True
        root, way, away, high, s, front = (v[good] for v in (root, way, away, high, s, front))
        inward = -np.c_[way[:, 0], np.zeros(len(way)), -way[:, 1]]
        along = np.arctan2(inward[:, 0], -inward[:, 2])
        for k in range(len(root)):
            wide = high[k] * rng.uniform(1.1, 1.5)
            turn = along[k] + rng.normal(0, 0.35 if front[k] else 1.2)
            swing = abs(np.sin(turn - along[k])) * wide / 2
            reach = OVER + away[k]
            if swing > reach:
                wide *= reach / swing
                swing = reach
            lean = min(rng.uniform(0.0, 0.5) * high[k], max(reach - swing, 0.0))
            cell = int(rng.choice(LOW if high[k] < 0.22 else DENSE if rng.random() < (0.72 if front[k] else 0.6) else MIXED))
            cards = [card(root[k], high[k], wide, turn, cell, inward[k] * lean)]
            if not front[k] or rng.random() < 0.4:
                small = 0.8 if front[k] else 1.0
                cross = min(wide * small, 2 * reach)
                cards.append(card(root[k], high[k] * small, cross, turn + np.pi / 2 + rng.normal(0, 0.25), int(rng.choice(DENSE)), inward[k] * min(lean, max(reach - cross / 2, 0.0))))
            for n, made in enumerate(cards):
                if solids is not None and solids.crossed(np.tile(root[k] + UP * 0.12, (2, 1)), made[0][2:]).any():
                    if n or not front[k]:
                        continue
                    made = card(root[k], high[k], wide, along[k], cell, inward[k] * max(lean, min(0.08, reach)))
                    if solids.crossed(np.tile(root[k] + UP * 0.12, (2, 1)), made[0][2:]).any():
                        continue
                found.append((("band" if front[k] else "brush", int(s[k] // SPAN)), made))
    if not found:
        return {}
    corners = np.concatenate([made[0] for _, made in found])
    flat = np.c_[corners[:, 0] + origin[0], origin[1] - corners[:, 2]]
    deep = np.zeros(len(flat))
    over = inside_road(road, flat)
    if over.any():
        deep[over] = cKDTree(np.concatenate([dense_edge(road.left, 0.1), dense_edge(road.right, 0.1)])).query(flat[over])[0]
    groups = {}
    for (key, made), far in zip(found, deep.reshape(-1, 4).max(1), strict=True):
        if far <= OVER:
            groups.setdefault(key, []).append(made)
    return groups


def litter(road, origin=ORIGIN, until=TOWN[0], seed=53):
    rng = np.random.default_rng(seed)
    keep = np.flatnonzero(road.s < until)
    groups = {}
    for side, fractions in (("right", (0.0, 1.0)), ("left", (1.0, 0.0))):
        inner = np.clip(EDGE / road.width[keep], 0.0, 0.3)
        f = np.stack([np.full(len(keep), fractions[0]), fractions[0] + (fractions[1] - fractions[0]) * inner], 1)
        xy = road.right[keep, None] * (1 - f[..., None]) + road.left[keep, None] * f[..., None]
        cols = road.heights.shape[1] - 1
        g = f * cols
        j = np.minimum(g.astype(int), cols - 1)
        w = g - j
        z = road.heights[keep[:, None], j] * (1 - w) + road.heights[keep[:, None], j + 1] * w + LIFT
        shift = rng.uniform(0, 1)
        for chunk in np.unique((road.s[keep] // SPAN).astype(int)):
            k = np.flatnonzero((road.s[keep] // SPAN).astype(int) == chunk)
            k = np.r_[k, k[-1] + 1] if k[-1] + 1 < len(keep) else k
            if len(k) < 2:
                continue
            p = to_track(np.c_[xy[k].reshape(-1, 2), z[k].ravel()], origin)
            uv = np.c_[np.repeat(road.s[keep][k] / TILE + shift, 2), np.tile([0.0, 1.0], len(k))]
            a = 2 * np.arange(len(k) - 1)
            t = np.concatenate([np.c_[a, a + 1, a + 3], np.c_[a, a + 3, a + 2]])
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
            groups.setdefault(int(chunk), []).append((p, uv, np.tile(UP, (len(p), 1)), t))
    return groups


def cloud(rng, shape, sigma):
    f = gaussian_filter(rng.standard_normal(shape), sigma, mode=("nearest", "wrap"))
    return f / f.std()


def litter_picture(folder, size=(2048, 256), seed=59):
    rng = np.random.default_rng(seed)
    wide, high = size
    leaves = np.asarray(Image.open(folder / "dry_decay_leaves" / "Diffuse.jpg").convert("RGB").resize((wide, wide), Image.LANCZOS)).astype(np.float32)[:high]
    light = leaves @ np.array([0.3, 0.59, 0.11], np.float32)
    local = gaussian_filter(light, 6, mode=("nearest", "wrap"))
    shape = light - local
    shape = gaussian_filter(shape, 1.2, mode=("nearest", "wrap")) / max(shape.std(), 1e-6)
    v = ((np.arange(high) + 0.5) / high)[:, None]
    drift = 0.55 * cloud(rng, (high, wide), (30, 90)) + 0.35 * cloud(rng, (high, wide), (6, 14))
    need = -1.3 + 3.4 * v**0.8 - drift
    alpha = np.clip((shape - need) / 0.25, 0, 1)
    colour = (0.45 * leaves + 0.55 * light[..., None]) * np.array([0.66, 0.57, 0.47], np.float32) * (0.5 + 0.5 * np.clip(light / max(light.mean(), 1e-6), 0.4, 1.6))[..., None]
    y, x = np.mgrid[:high, :wide]
    for _ in range(26):
        cx, cy, a, long = rng.uniform(0, wide), rng.uniform(0, high * 0.75), rng.uniform(0, np.pi), rng.uniform(25, 110)
        dx, dy = (x - cx + wide / 2) % wide - wide / 2, y - cy
        t, d = dx * np.cos(a) + dy * np.sin(a), np.abs(-dx * np.sin(a) + dy * np.cos(a) + 4 * np.sin(dx / 23.0))
        twig = np.clip(1.6 - d / 1.3, 0, 1) * (np.abs(t) < long / 2)
        colour = colour * (1 - twig[..., None]) + np.array([46.0, 36.0, 28.0]) * (0.8 + 0.4 * rng.random()) * twig[..., None]
        alpha = np.maximum(alpha, twig)
    alpha[-3:] = 0
    return Image.fromarray(np.dstack([np.clip(colour, 0, 255), alpha * 255]).astype(np.uint8), "RGBA")
