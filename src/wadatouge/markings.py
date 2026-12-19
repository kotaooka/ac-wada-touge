import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from . import sideroad
from .grid import ORIGIN
from .lettering import fitted
from .mesh import inside_road, to_track
from .road import resample, smooth_line
from .scenery import join

CORNER = np.array([-58400.0, -37200.0])
START = 3380.0
LINE = 0.15
INSET = 0.3
STOP = 0.45
LIFT = 0.018
TILE = 4.0
SOLID = (("left", 69.6, 95.9), ("right", 80.3, 1e9), ("left", 130.2, 1e9))
DASHES = (("left", 98.6, 101.0), ("left", 106.8, 109.2), ("left", 114.9, 117.1))
RED = 133.6
STOP_ROAD = "3528"
STOP_BACK = 1.2
TEXT = (1.35, 4.4, 1.0)
PAINT = np.array([212.0, 210.0, 200.0])


class Surface:
    def __init__(self, road, dem, sides=(), origin=ORIGIN):
        self.dem, self.origin = dem, origin
        k = np.flatnonzero(road.s >= START)
        cols = road.heights.shape[1]
        xy = road.position(np.linspace(0, 1, cols))[k]
        grid = np.concatenate([xy, road.heights[k][..., None]], -1)
        i = np.arange(len(k) * cols).reshape(len(k), cols)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        self.sheets = [self.sheet(grid.reshape(-1, 3), np.concatenate([np.c_[a, c, b], np.c_[a, d, c]]))]
        for row in sides:
            p, _, _, t = sideroad.ribbon(road, dem, row, origin)
            self.sheets.append(self.sheet(np.c_[p[:, 0] + origin[0], origin[1] - p[:, 2], p[:, 1]], t))

    @staticmethod
    def sheet(points, tris):
        corners = points[tris]
        return corners, cKDTree(corners[:, :, :2].mean(1))

    def height(self, spots):
        spots = np.asarray(spots, float)
        flat = spots.reshape(-1, 2)
        best = np.full(len(flat), -np.inf)
        for corners, tree in self.sheets:
            _, near = tree.query(flat, k=min(20, len(corners)), distance_upper_bound=4.0)
            for j in range(near.shape[1]):
                ok = near[:, j] < len(corners)
                tri = corners[near[ok, j]]
                a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
                q = flat[ok] - a[:, :2]
                det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                det = np.where(np.abs(det) < 1e-12, np.inf, det)
                u = (q[:, 0] * e2[:, 1] - q[:, 1] * e2[:, 0]) / det
                v = (e1[:, 0] * q[:, 1] - e1[:, 1] * q[:, 0]) / det
                hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
                z = a[:, 2] + u * e1[:, 2] + v * e2[:, 2]
                where = np.flatnonzero(ok)[hit]
                best[where] = np.maximum(best[where], z[hit])
        missing = ~np.isfinite(best)
        if missing.any():
            best[missing] = self.dem.sample(flat[missing, 0], flat[missing, 1])
        if not np.isfinite(best).all():
            raise ValueError("no surface under a road marking")
        return best.reshape(spots.shape[:-1])

    def put(self, spots, lift=LIFT):
        spots = np.asarray(spots, float)
        z = self.height(spots) + lift
        return to_track(np.c_[spots.reshape(-1, 2), z.ravel()], self.origin).reshape(*spots.shape[:-1], 3)


def lattice(surface, grid, uv, lift=LIFT):
    p = surface.put(grid, lift).reshape(-1, 3)
    rows, cols = grid.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
    return p, np.asarray(uv, float).reshape(-1, 2), np.tile([0.0, 1.0, 0.0], (len(p), 1)), t


def normals(path):
    way = np.gradient(path, axis=0)
    way /= np.hypot(*way.T)[:, None]
    return np.c_[way[:, 1], -way[:, 0]]


def band(surface, path, wide, tile=TILE, cols=2, lift=LIFT, start=0.0):
    path = resample(np.asarray(path, float), 0.25)
    across = np.linspace(-0.5, 0.5, cols)
    grid = path[:, None] + normals(path)[:, None] * across[None, :, None] * wide
    along = start + np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    uv = np.stack(np.broadcast_arrays(along[:, None] / tile, (across + 0.5)[None]), -1)
    return lattice(surface, grid, uv, lift)


def edge_path(road, side, inset=INSET, sigma=1.2, step=0.25):
    k = road.s >= START
    edge, other = (road.left[k], road.right[k]) if side == "left" else (road.right[k], road.left[k])
    across = other - edge
    across /= np.hypot(*across.T)[:, None]
    return smooth_line(resample(edge + across * inset, step), sigma / step)


def cut(path, low, high):
    x = path[:, 0] - CORNER[0]
    k = np.flatnonzero((x >= low) & (x <= high))
    return path[k[0] : k[-1] + 1]


def edge_lines(road, surface):
    paths = {side: edge_path(road, side) for side in ("left", "right")}
    made = []
    for side, low, high in SOLID + DASHES:
        part = cut(paths[side], low, high)
        made.append(band(surface, part, LINE, start=float(part[0] @ [0.37, 0.61])))
    return {"mark_line": join(made)}


def red_paving(road, surface, lift=0.008):
    k = np.flatnonzero((road.centre[:, 0] - CORNER[0] >= RED) & (road.s >= START))
    cols = road.heights.shape[1]
    xy = road.position(np.linspace(0, 1, cols))[k]
    p = to_track(np.c_[xy.reshape(-1, 2), road.heights[k].ravel() + lift], surface.origin)
    i = np.arange(len(k) * cols).reshape(len(k), cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, c, b], np.c_[a, d, c]])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
    return {"v_redpave": (p, xy.reshape(-1, 2) / 2.0, np.tile([0.0, 1.0, 0.0], (len(p), 1)), t)}


def stop_marks(road, surface, sides):
    row = next((r for r in sides if r["name"].startswith(STOP_ROAD)), None)
    if row is None:
        return {}
    line = resample(sideroad.middle(row), 0.05)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    clear = along[np.flatnonzero(~inside_road(road, line))[0]]

    def at(distance):
        k = int(np.searchsorted(along, distance))
        way = line[k + 6] - line[k - 6]
        return line[k], way / np.hypot(*way)

    spot, way = at(clear + STOP_BACK)
    side = np.array([way[1], -way[0]])
    half = row["width"] / 2 - 0.12
    bar = band(surface, [spot - side * half, spot + side * half], STOP, tile=2 * half, cols=4)
    wide, long, gap = TEXT
    spot, way = at(clear + STOP_BACK + STOP / 2 + gap + long / 2)
    side = np.array([way[1], -way[0]])
    t, u = np.linspace(-0.5, 0.5, 23), np.linspace(-0.5, 0.5, 8)
    grid = spot + t[:, None, None] * long * way - u[None, :, None] * wide * side
    uv = np.stack(np.broadcast_arrays((u + 0.5)[None], (t + 0.5)[:, None]), -1)
    return {"mark_stop": bar, "mark_tomare": lattice(surface, grid, uv)}


def gather(road, dem, sides=(), origin=ORIGIN):
    surface = Surface(road, dem, sides, origin)
    return {k: [v] for k, v in {**edge_lines(road, surface), **red_paving(road, surface), **stop_marks(road, surface, sides)}.items()}


def cloud(rng, shape, sigma, wrap=True):
    f = gaussian_filter(rng.standard_normal(shape), sigma, mode=("nearest", "wrap") if wrap else "nearest")
    return f / f.std()


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def worn(cover, seed, texel, wear=0.0, moss=0.25, wrap=True):
    rng = np.random.default_rng(seed)
    shape = cover.shape
    mm = 1 / texel

    def n(size):
        return cloud(rng, shape, (size * mm[0], size * mm[1]), wrap)

    chips = n(6) * 0.55 + n(18) * 0.5 + n(60) * 0.55 + n(2) * 0.25
    solid = ramp(chips + 1.9 - 2.6 * wear, 0.0, 0.5)
    rows, cols = shape
    cracks = np.ones(shape)
    x = 0.0
    while x < cols:
        x += rng.uniform(140, 620) * mm[1]
        wander = np.cumsum(rng.normal(0, 0.5, rows)) * mm[1] * 1.2
        line = np.abs((np.arange(cols)[None] - x - wander[:, None] + cols / 2) % cols - cols / 2)
        cracks *= ramp(line, 0.5 * mm[1], 2.4 * mm[1])
    alpha = cover * solid * cracks
    soft = gaussian_filter(cover, 9 * mm.mean(), mode=("nearest", "wrap") if wrap else "nearest")
    rim = 1 - ramp(soft, 0.55, 0.98)
    grime = np.clip(0.2 + 0.2 * n(40) + 0.14 * n(8) + 0.55 * rim + 0.3 * (1 - solid), 0, 0.85)
    colour = PAINT * (1 + 0.035 * n(3))[..., None]
    colour = colour * (1 - grime[..., None]) + np.array([112.0, 106.0, 92.0]) * grime[..., None]
    green = (moss * ramp(n(30) + 0.5 * n(6) + 2.2 * rim, 1.5, 2.6))[..., None]
    colour = colour * (1 - green) + np.array([78.0, 92.0, 52.0]) * green
    return Image.fromarray(np.dstack([np.clip(colour, 0, 255), np.clip(alpha, 0, 1) * 255]).astype(np.uint8), "RGBA")


def ragged(shape, seed, texel, margin, wrap=True):
    rng = np.random.default_rng(seed)
    rows = shape[0]
    y = np.arange(rows)[:, None] + 0.5
    edge = np.minimum(y, rows - y) * texel[0]
    bite = margin * (1 + 0.6 * cloud(rng, shape, (30 / texel[0], 30 / texel[1]), wrap) + 0.5 * cloud(rng, shape, (5 / texel[0], 5 / texel[1]), wrap))
    return ramp(edge - np.maximum(bite, 0.5), 0.0, 1.5)


def pictures(font):
    line = np.array([LINE * 1000 / 128, TILE * 1000 / 2048])
    stop = np.array([STOP * 1000 / 256, 3160 / 1024])
    tracks = np.exp(-((np.abs(np.linspace(-1.58, 1.58, 1024)) - 0.75) / 0.3) ** 2)[None] * np.ones((256, 1))
    wide, long, _ = TEXT
    mask = Image.new("L", (256, 1024), 0)
    for k, text in enumerate("止まれ"):
        fitted(mask, font, text, (14, 14 + 336 * k, 242, 338 + 336 * k), 255, "road")
    text = np.array([long * 1000 / 1024, wide * 1000 / 256])
    sides = np.exp(-((np.abs(np.linspace(-wide / 2, wide / 2, 256)) - 0.75) / 0.3) ** 2)[None] * np.ones((1024, 1))
    return {
        "mark_line": worn(ragged((128, 2048), 911, line, 5.0), 912, line, 0.1),
        "mark_stop": worn(ragged((256, 1024), 921, stop, 6.0, False), 922, stop, 0.12 + 0.45 * tracks, 0.12, False),
        "mark_tomare": worn(maximum_filter(np.asarray(mask, float) / 255, (15, 7)), 931, text, 0.1 + 0.4 * sides, 0.1, False),
    }
