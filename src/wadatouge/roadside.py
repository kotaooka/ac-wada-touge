import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d

from .grid import ORIGIN
from .mesh import to_track
from .scenery import join, tube

RAIL_TOP = 0.78
RAIL_OUT = 0.35
WAVE = np.array([
    [0.000, 0.780], [0.035, 0.765], [0.080, 0.715], [0.080, 0.680], [0.030, 0.625],
    [0.030, 0.585], [0.080, 0.530], [0.080, 0.495], [0.035, 0.445], [0.000, 0.430],
])


def outward(road, side):
    edge, other = (road.left, road.right) if side == "left" else (road.right, road.left)
    n = gaussian_filter1d(edge - other, 3, axis=0, mode="nearest")
    return edge, n / np.linalg.norm(n, axis=1, keepdims=True), road.heights[:, -1 if side == "left" else 0]


def valley_side(road, dem, reach=(2.5, 4.0), drop=0.9):
    out = {}
    for side in ("left", "right"):
        edge, n, z = outward(road, side)
        fall = np.stack([z - dem.sample(*(edge + n * r).T) for r in reach])
        fall = np.nan_to_num(fall, nan=0.0).mean(0)
        out[side] = gaussian_filter1d(fall, 6, mode="nearest") > drop
    return out


def seen_rails(s, guess, rows):
    out = {side: flag.copy() for side, flag in guess.items()}
    for row in rows:
        if row["kind"] in ("rail", "norail"):
            out[row["side"]][(s >= row["start"]) & (s <= row["end"])] = row["kind"] == "rail"
    return out


def left_open(s, side, rows):
    out = np.zeros(len(s), bool)
    for row in rows:
        if row["side"] == side and row["kind"] in ("rail", "norail"):
            out[(s >= row["start"]) & (s <= row["end"])] = row["kind"] == "norail"
    return out


def spans(s, flag, shortest=12.0, gap=15.0, open_at=None):
    step = float(np.median(np.diff(s)))
    k = max(round(gap / step), 1)
    padded = np.pad(flag, k)
    joined = binary_closing(padded, np.ones(k + 1))[k:-k] | flag
    if open_at is not None:
        joined &= ~open_at
    out = []
    edges = np.flatnonzero(np.diff(np.r_[0, joined.astype(int), 0]))
    for a, b in edges.reshape(-1, 2):
        if s[b - 1] - s[a] >= shortest:
            out.append((float(s[a]), float(s[b - 1])))
    return out


def sweep(path, inward, profile, tile):
    up = np.array([0.0, 1.0, 0.0])
    p = path[:, None] + inward[:, None] * profile[None, :, :1] + up * profile[None, :, 1:]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    across = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(along[:, None] / tile, (across / across[-1])[None]), -1)
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    if (n * inward[:, None]).sum(-1).mean() < 0:
        n = -n
    rows, k = p.shape[:2]
    i = np.arange(rows * k).reshape(rows, k)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    q = p.reshape(-1, 3)
    face = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
    flip = (face * n.reshape(-1, 3)[t[:, 0]]).sum(1) < 0
    t[flip] = t[flip][:, ::-1]
    front = (q, uv.reshape(-1, 2), n.reshape(-1, 3), t)
    back = (q, uv.reshape(-1, 2), -n.reshape(-1, 3), t[:, ::-1])
    return join([front, back])


def guardrail(road, dem, side, start, end, origin=ORIGIN, spacing=4.0):
    edge, n, z = outward(road, side)
    k = (road.s >= start) & (road.s <= end)
    line = gaussian_filter1d(edge[k] + n[k] * (RAIL_OUT + 0.08), 4, axis=0, mode="nearest")
    level = gaussian_filter1d(z[k], 4, mode="nearest")
    path = to_track(np.c_[line, level], origin)[::2]
    facing = np.c_[-n[k][:, 0], np.zeros(k.sum()), n[k][:, 1]][::2]
    beam = sweep(path, facing, WAVE, 4.0)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    posts = []
    for d in np.arange(1.0, length[-1] - 0.5, spacing):
        foot = np.array([np.interp(d, length, path[:, j]) for j in range(3)])
        back = np.array([np.interp(d, length, facing[:, j]) for j in range(3)])
        foot = foot - back * 0.07
        posts.append(tube([foot - [0, 0.9, 0], foot + [0, RAIL_TOP + 0.02, 0]], [0.057, 0.057], 8, (1.0, 1.0)))
        posts.append(tube([foot + [0, RAIL_TOP + 0.02, 0], foot + [0, RAIL_TOP + 0.045, 0]], [0.057, 0.002], 8, (1.0, 1.0)))
    for end_index, sign in ((0, -1), (-1, 1)):
        direction = path[end_index] - path[end_index - sign]
        direction /= np.linalg.norm(direction)
        turn = [path[end_index] + direction * 0.18 * np.sin(a) - facing[end_index] * 0.14 * (1 - np.cos(a)) for a in np.linspace(0, np.pi, 7)]
        normal = [facing[end_index] * np.cos(a) + direction * np.sin(a) for a in np.linspace(0, np.pi, 7)]
        posts.append(sweep(np.array(turn), np.array(normal), WAVE * [0.6, 1], 4.0))
    return {"rail": beam, "rail_post": join(posts)}


KERB = np.array([[0.0, -0.4], [0.0, 0.16], [-0.02, 0.18], [-0.28, 0.18], [-0.30, 0.16], [-0.30, -0.6]])


def kerb(road, side, start, end, origin=ORIGIN):
    edge, n, z = outward(road, side)
    k = (road.s >= start) & (road.s <= end)
    path = to_track(np.c_[edge[k] + n[k] * 0.08, z[k]], origin)
    facing = np.c_[-n[k][:, 0], np.zeros(k.sum()), n[k][:, 1]]
    return sweep(path, facing, KERB, 3.0)
