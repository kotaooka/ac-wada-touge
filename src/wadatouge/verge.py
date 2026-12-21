import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from . import bridges, sideroad, summit
from .grid import ORIGIN
from .mesh import SHOULDER, inside_road, to_track
from .paint import weeds
from .roadside import outward

CELLS = 4
PER_METRE = 17.0
HARD = ("shoulder", "kerb", "pulloff")
SPAN = 60.0
UP = np.array([0.0, 1.0, 0.0])


def picture(size=256, seed=5):
    rng = np.random.default_rng(seed)
    image = Image.new("RGBA", (CELLS * size, size), (46, 64, 30, 0))
    draw = ImageDraw.Draw(image)
    for cell in range(CELLS):
        for _ in range(12 + 4 * cell):
            foot = cell * size + size / 2 + rng.uniform(-0.3, 0.3) * size
            lean, high, wide = rng.uniform(-0.4, 0.4), size * rng.uniform(0.5, 0.97), size * rng.uniform(0.012, 0.028)
            tone = rng.uniform(0.75, 1.15)
            colour = (84, 80, 50) if rng.random() < 0.14 else (46, 64, 30)
            f = np.linspace(0, 1, 11)
            middle = foot + lean * high * f * f
            outline = [*zip(middle - wide * (1 - f), size - high * f, strict=True), *zip((middle + wide * (1 - f))[::-1], (size - high * f)[::-1], strict=True)]
            draw.polygon(outline, fill=(*(int(c * tone) for c in colour), 255))
    a = np.asarray(image, float)
    a[..., :3] *= np.linspace(1.2, 0.78, size)[:, None, None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


def hard(road, rows, side):
    out = np.zeros(len(road.s), bool)
    for row in rows:
        if row["kind"] in HARD and row["side"] == side:
            out |= (road.s >= row["start"] - 0.5) & (road.s <= row["end"] + 0.5)
    for bridge in bridges.BRIDGES:
        if bridge[side]:
            out |= (road.s >= bridge[side]["deck"][0] - 0.5) & (road.s <= bridge[side]["deck"][1] + 0.5)
    return out


def spots(road, rows, side, rng):
    edge, out, _ = outward(road, side)
    count = int((road.s[-1] - road.s[0]) * PER_METRE)
    at = rng.uniform(2, len(road.s) - 3, count)
    i, f = at.astype(int), (at % 1)[:, None]
    base, way = edge[i] * (1 - f) + edge[i + 1] * f, out[i] * (1 - f) + out[i + 1] * f
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    strip = rng.random(count) < 0.62
    away = np.where(strip, rng.uniform(0.07, SHOULDER + 0.1, count), SHOULDER + 0.1 + rng.gamma(1.5, 0.55, count))
    spot = base + way * away[:, None]
    thick = weeds(spot[:, 0], spot[:, 1])
    keep = (rng.random(count) < 0.08 + 0.92 * thick) & ~(hard(road, rows, side)[i] & (away < 4.5)) & (away < 3.2)
    high = np.where(strip, rng.uniform(0.08, 0.2, count), rng.uniform(0.14, 0.4, count)) * (0.6 + 0.6 * thick)
    return spot[keep], base[keep], high[keep], road.s[i][keep]


def card(root, high, turn, cell, wide):
    side = np.array([np.cos(turn), 0.0, np.sin(turn)]) * wide / 2
    p = np.array([root - side - UP * 0.03, root + side - UP * 0.03, root + side + UP * high, root - side + UP * high])
    u0, u1 = cell / CELLS, (cell + 1) / CELLS
    uv = np.array([[u0, 1.0], [u1, 1.0], [u1, 0.02], [u0, 0.02]])
    n = np.tile(UP * 0.9 + np.array([np.sin(turn), 0.0, -np.cos(turn)]) * 0.2, (4, 1))
    return p, uv, n / np.linalg.norm(n, axis=1, keepdims=True), np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])


def tufts(road, ground, rows=(), pads=(), sides=(), solids=None, seed=33, origin=ORIGIN):
    rng = np.random.default_rng(seed)
    centre = cKDTree(road.centre)
    groups = {}
    for side in ("left", "right"):
        spot, base, high, s = spots(road, rows, side, rng)
        z, z0 = ground.sample(*spot.T), ground.sample(*base.T)
        gap, i = centre.query(spot)
        good = np.isfinite(z) & np.isfinite(z0) & (gap > road.width[i] / 2 + 0.04) & ~inside_road(road, spot)
        good &= ~summit.covered(spot, pads, 0.25) & ~sideroad.covered(sides, spot, 0.3)
        spot, base, high, s, z, z0 = (v[good] for v in (spot, base, high, s, z, z0))
        root, start = to_track(np.c_[spot, z], origin), to_track(np.c_[base, z0 + 0.22], origin)
        if solids is not None and len(root):
            clear = ~(solids.top(root[:, 0], root[:, 2]) > root[:, 1] + 0.03) & ~solids.crossed(start, root + UP * 0.1)
            root, high, s = root[clear], high[clear], s[clear]
        for k in range(len(root)):
            turn = rng.uniform(0, np.pi)
            for extra in (0.0, np.pi / 2) if high[k] > 0.16 else (0.0,):
                groups.setdefault(int(s[k] // SPAN), []).append(card(root[k], high[k], turn + extra + rng.normal(0, 0.2), rng.integers(CELLS), high[k] * rng.uniform(1.2, 1.9)))
    return groups
