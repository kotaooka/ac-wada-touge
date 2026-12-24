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
DEEP = 0.6
RAMP = 7.0
STEEP = 0.25
FALL = 0.04
MEET = 0.6
JOIN = 2.5
BLEND = 0.6
SKIN = 0.03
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
        row["style"], _, flag = (row.get("style") or "asphalt").partition("+")
        row["graded"] = flag == "graded"
        row["flush"] = flag == "flush"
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


def crossfall(z, cols, half):
    inner = abs(cols) <= 0.5
    level = gaussian_filter1d(np.median(z[:, inner], axis=1), 3, mode="nearest")
    tilt = gaussian_filter1d(np.polyfit(cols[inner], z[:, inner].T, 1)[0], 3, mode="nearest")
    return level, np.clip(tilt, -FALL * half, FALL * half)


def joined(road, spots, z):
    spots = np.asarray(spots, float).reshape(-1, 2)
    shift, beside, half = across(road, spots)
    i = cKDTree(road.centre).query(spots)[1]
    rim = np.where(shift > 0, road.heights[i, -1], road.heights[i, 0])
    f = np.clip((abs(shift) - half) / JOIN, 0, 1)
    return np.where(beside, rim + (np.ravel(z) - rim) * f * f * (3 - 2 * f), np.ravel(z)).reshape(np.shape(z))


def lane(dem, row):
    line, cols = middle(row), columns(row)
    half, out = halves(row, line), left_normal(line)
    flat = line[:, None] + out[:, None] * cols[None, :, None] * half[:, None, None]
    return line, out, half, *crossfall(dem.sample(flat[..., 0], flat[..., 1]), cols, half)


def meet(row, points, dem, road=None):
    out = np.array(points, float)
    line, left, half, level, tilt = lane(dem, row)
    gap, k = cKDTree(line).query(out[:, :2])
    side = ((out[:, :2] - line[k]) * left[k]).sum(1)
    past = np.sqrt(np.maximum(gap**2 - side**2, 0.0))
    beyond = np.where(abs(side) > half[k], np.hypot(abs(side) - half[k], past), np.maximum(abs(side) - half[k], past))
    near = np.isfinite(level[k]) & (beyond < MEET + BLEND)
    if road is not None and near.any():
        near[near] = ~opposite(road, row, out[near])
    top = level[k] + tilt[k] * np.clip(side / half[k], -1, 1)
    if road is not None:
        top = joined(road, out[:, :2], top)
    share = np.clip(1 - (beyond - MEET) / BLEND, 0, 1)
    out[near, 2] = (out[:, 2] * (1 - share) + (top - SKIN) * share)[near]
    return out


def carve(rows, points, road=None, dem=None):
    out = np.array(points, float)
    low = np.zeros(len(out))
    for row in rows:
        if row.get("flush") and dem is not None:
            out = meet(row, out, dem, road)
            continue
        under = covered([row], out, 0.2)
        if road is not None and under.any():
            under[under] = ~opposite(road, row, out[under])
        deep = np.full(int(under.sum()), HIDE)
        if row.get("graded"):
            deep[:] = DEEP
            if road is not None and under.any():
                shift, beside, half = across(road, out[under])
                deep += np.where(beside, DEEP * fade(abs(shift) - half), 0.0)
        low[under] = np.maximum(low[under], deep)
    out[:, 2] -= low
    return out


def eased(road, flat, reach=1.5):
    shift, beside, half = across(road, flat.reshape(-1, 2))
    return np.where(beside, np.clip((abs(shift) - half) / reach, 0.5, 1), 1.0).reshape(flat.shape[:-1])


def fade(beyond):
    f = np.clip(1 - np.asarray(beyond, float) / RAMP, 0, 1)
    return f * f * (3 - 2 * f)


def graded(road, dem, flat, z, cols, sigma=4.0):
    tilt, level = (gaussian_filter1d(f, sigma, mode="nearest") for f in np.polyfit(cols[1:-1], z[:, 1:-1].T, 1))
    out = level[:, None] + tilt[:, None] * cols[None]
    spots = flat.reshape(-1, 2)
    shift, beside, half = across(road, spots)
    i = cKDTree(road.centre).query(spots)[1]
    left = shift > 0
    edge = np.where(left[:, None], road.left[i], road.right[i])
    rim = np.where(left, road.heights[i, -1], road.heights[i, 0])
    over, beyond = levelled(dem, edge) - rim, np.maximum(abs(shift) - half, 0.0)
    out = out - (np.where(beside & np.isfinite(over), over, 0.0) * fade(beyond)).reshape(out.shape)
    return np.minimum(out, np.where(beside, rim + STEEP * beyond + 1.5 * np.maximum(beyond - 1.5, 0.0), np.inf).reshape(out.shape))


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
    if row.get("graded"):
        smooth = graded(road, dem, flat, z, across)
    elif row.get("flush"):
        level, tilt = crossfall(z, across, halves(row, line))
        smooth = joined(road, flat, level[:, None] + tilt[:, None] * across[None])
    else:
        smooth = levelled(dem, flat) if "widths" in row else gaussian_filter1d(gaussian_filter1d(z, 3, axis=0, mode="nearest"), 0.7, axis=1, mode="nearest")
    z = smooth + (LIFT * eased(road, flat) if row.get("flush") else LIFT) + LOOKS[style][2]
    z[:, [0, -1]] -= 2 * DEEP if row.get("graded") else 0.5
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


def meshes(road, dem, rows, origin=ORIGIN):
    outer, inner = [], []
    for n, row in enumerate(rows):
        p, uv, normal, t = ribbon(road, dem, row, origin)
        look, key, _ = LOOKS[row["style"]]
        flat = np.c_[p[:, 0] + origin[0], origin[1] - p[:, 2]]
        on = (inside_road(road, flat)[t].sum(1) > 1) | inside_road(road, flat[t].mean(1))
        outer.append(Mesh(f"1{key}_SIDE_{n:02d}", p, uv, t[~on], look, normal=normal))
        if on.any():
            inner.append(Mesh(f"SIDEMOUTH_{n:02d}", p, uv, t[on], look, normal=normal))
    return outer + inner
