import csv

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .kn5 import Mesh
from .mesh import inside_road, to_track
from .road import left_normal, resample, smooth_line

LIFT = 0.04
HIDE = 0.25
TILE = 3.1
ACROSS = np.array([-1.0, -0.98, -0.5, 0.0, 0.5, 0.98, 1.0])


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["width"] = float(row["width"])
        row["points"] = np.array([[float(x) for x in p.split()] for p in row["points"].split(";")])
    return rows


def middle(row):
    return smooth_line(resample(row["points"], 0.5), 5)


def covered(rows, spots, margin=0.0):
    out = np.zeros(len(spots), bool)
    for row in rows:
        out |= cKDTree(middle(row)).query(np.asarray(spots)[:, :2])[0] < row["width"] / 2 + margin
    return out


def carve(rows, points):
    out = np.array(points, float)
    out[covered(rows, out, 0.2), 2] -= HIDE
    return out


def ribbon(road, dem, row, origin=ORIGIN):
    line = middle(row)
    flat = line[:, None] + left_normal(line)[:, None] * ACROSS[None, :, None] * row["width"] / 2
    z = dem.sample(flat[..., 0], flat[..., 1])
    if not np.isfinite(z).all():
        raise ValueError(f"no elevation data under {row['name']}")
    ground = z
    z = gaussian_filter1d(gaussian_filter1d(z, 3, axis=0, mode="nearest"), 0.7, axis=1, mode="nearest") + LIFT
    z[:, [0, -1]] -= 0.5
    q = flat.reshape(-1, 2)
    z = np.where(inside_road(road, q).reshape(z.shape), ground - HIDE, z)
    p = to_track(np.c_[q, z.ravel()], origin)
    k = len(ACROSS)
    i = np.arange(len(p)).reshape(-1, k)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
    return p, q / TILE, np.tile([0.0, 1.0, 0.0], (len(p), 1)), t


def meshes(road, dem, rows):
    looks = {"asphalt": "lane", "gravel": "gravel"}
    return [Mesh(f"1ROAD_SIDE_{n:02d}", *part[:2], part[3], looks[row["style"]], normal=part[2])
            for n, row in enumerate(rows) for part in [ribbon(road, dem, row)]]
