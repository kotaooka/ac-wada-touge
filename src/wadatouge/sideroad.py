import csv

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .kn5 import Mesh
from .mesh import dense_edge, inside_road, to_track
from .road import left_normal, resample, smooth_line

LIFT = 0.04
HIDE = 0.25
TILE = 3.1
STEP = 0.5
TRACK = 9.8
PROUD = 0.01
LOOKS = {"asphalt": ("lane", "ROAD", 0.0), "gravel": ("gravel", "ROAD", 0.0), "grassy": ("grasstrack", "SHOULDER", -0.05)}
ACROSS = np.array([-1.0, -0.98, -0.5, 0.0, 0.5, 0.98, 1.0])


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["width"] = float(row["width"])
        knots = [[float(x) for x in p.split()] for p in row["points"].split(";")]
        row["points"] = np.array([k[:2] for k in knots])
        if len(knots[0]) > 2:
            row["widths"] = np.array([k[2] for k in knots])
    return rows


def middle(row):
    return smooth_line(resample(row["points"], STEP), 5)


def halves(row, line):
    wide = row.get("widths")
    if wide is None:
        return np.full(len(line), row["width"] / 2)
    knots = np.r_[0, np.cumsum(np.hypot(*np.diff(row["points"], axis=0).T))]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return np.interp(along / along[-1] * knots[-1], knots, wide) / 2


def covered(rows, spots, margin=0.0):
    out = np.zeros(len(spots), bool)
    for row in rows:
        line = middle(row)
        gap, k = cKDTree(line).query(np.asarray(spots)[:, :2])
        out |= gap < halves(row, line)[k] + margin
    return out


def columns(row):
    wide = row.get("widths")
    if wide is None:
        return ACROSS
    count = int(np.ceil(wide.max() / 0.7)) | 1
    return np.r_[-1.0, np.linspace(-0.98, 0.98, max(count, 5)), 1.0]


def levelled(dem, flat, reach=0.6):
    steps = np.linspace(-reach, reach, 5)
    return np.mean([dem.sample(flat[..., 0] + x, flat[..., 1] + y) for x in steps for y in steps], axis=0)


def across(road, spots):
    i = cKDTree(road.centre).query(np.asarray(spots)[:, :2])[1]
    shift = ((np.asarray(spots)[:, :2] - road.centre[i]) * (road.left[i] - road.right[i]) / road.width[i][:, None]).sum(1)
    return shift, (i > 0) & (i < len(road.centre) - 1), road.width[i] / 2


def opposite(road, row, spots):
    shift, beside, half = across(road, middle(row))
    clear = beside & (abs(shift) > half)
    if not clear.any():
        return np.zeros(len(spots), bool)
    side = np.sign(np.median(shift[clear]))
    shift, beside, _ = across(road, spots)
    return beside & (shift * side < 0)


def carve(rows, points, road=None):
    out = np.array(points, float)
    low = np.zeros(len(out), bool)
    for row in rows:
        under = covered([row], out, 0.2)
        if road is not None and under.any():
            under[under] = ~opposite(road, row, out[under])
        low |= under
    out[low, 2] -= HIDE
    return out


def rim(road):
    cols = np.linspace(0, 1, road.heights.shape[1])
    flat = road.position(cols)
    way = np.gradient(road.centre, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    out = (road.left - road.right) / road.width[:, None]
    lines = [np.c_[road.left, road.heights[:, -1], out], np.c_[road.right, road.heights[:, 0], -out]]
    lines += [np.c_[flat[k], road.heights[k], np.tile(way[k] * turn, (len(cols), 1))] for k, turn in ((0, -1.0), (-1, 1.0))]
    return np.concatenate([dense_edge(line, 0.02) for line in lines])


def mouth(road, row, flat, z):
    spots = flat.reshape(-1, 2)
    shift, beside, half = across(road, spots)
    hidden = (inside_road(road, spots) | (beside & (abs(shift) < half - 0.05)) | opposite(road, row, spots)).reshape(z.shape)
    lip = hidden & binary_dilation(~hidden, np.ones((3, 3), bool))
    if not lip.any():
        return flat, z, hidden
    edge = rim(road)
    _, k = cKDTree(edge[:, :2]).query(flat[lip])
    flat, z = flat.copy(), z.copy()
    flat[lip] = edge[k, :2] + edge[k, 3:] * PROUD
    z[lip] = edge[k, 2]
    return flat, z, hidden & ~lip


def ribbon(road, dem, row, origin=ORIGIN):
    line = middle(row)
    across = columns(row)
    flat = line[:, None] + left_normal(line)[:, None] * across[None, :, None] * halves(row, line)[:, None, None]
    z = dem.sample(flat[..., 0], flat[..., 1])
    if not np.isfinite(z).all():
        raise ValueError(f"no elevation data under {row['name']}")
    ground = z
    style = row.get("style", "asphalt")
    smooth = levelled(dem, flat) if "widths" in row else gaussian_filter1d(gaussian_filter1d(z, 3, axis=0, mode="nearest"), 0.7, axis=1, mode="nearest")
    z = smooth + LIFT + LOOKS[style][2]
    z[:, [0, -1]] -= 0.5
    flat, z, hidden = mouth(road, row, flat, z)
    q = flat.reshape(-1, 2)
    z = np.where(hidden, ground - HIDE, z)
    p = to_track(np.c_[q, z.ravel()], origin)
    k = len(across)
    i = np.arange(len(p)).reshape(-1, k)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
    t = t[abs(face[:, 1]) > 1e-9]
    uv = np.c_[np.tile((across + 1) / 2, len(line)), np.repeat(np.arange(len(line)) * STEP / TRACK, k)] if style == "grassy" else q / TILE
    return p, uv, np.tile([0.0, 1.0, 0.0], (len(p), 1)), t


def meshes(road, dem, rows):
    return [Mesh(f"1{LOOKS[row['style']][1]}_SIDE_{n:02d}", *part[:2], part[3], LOOKS[row["style"]][0], normal=part[2])
            for n, row in enumerate(rows) for part in [ribbon(road, dem, row)]]
