import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d

from . import hardware
from .grid import ORIGIN
from .mesh import to_track
from .scenery import join

RAIL_TOP = hardware.BEAM_TOP
RAIL_OUT = 0.35
KERB_OUT = 0.08
KERB_TOP = 0.18
KERB_SHIFT = RAIL_OUT + KERB_OUT - 0.16
JOINED = 12.0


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


def kept(s, side, rows):
    out = np.zeros(len(s), bool)
    for row in rows:
        if row["side"] == side and row["kind"] == "rail" and row.get("style") == "short":
            out[(s >= row["start"]) & (s <= row["end"])] = True
    return out


def spans(s, flag, shortest=12.0, gap=15.0, open_at=None, keep=None):
    step = float(np.median(np.diff(s)))
    k = max(round(gap / step), 1)
    padded = np.pad(flag, k)
    joined = binary_closing(padded, np.ones(k + 1))[k:-k] | flag
    if open_at is not None:
        joined &= ~open_at
    out = []
    edges = np.flatnonzero(np.diff(np.r_[0, joined.astype(int), 0]))
    for a, b in edges.reshape(-1, 2):
        if s[b - 1] - s[a] >= shortest or (keep is not None and keep[a:b].any()):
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


def on_kerb(s, side, rows, fade=5.0):
    out = np.zeros(len(s))
    for row in rows:
        if row["kind"] == "kerb" and row["side"] == side:
            t = np.clip(1 - np.maximum(row["start"] - s, s - row["end"]) / fade, 0, 1)
            out = np.maximum(out, t * t * (3 - 2 * t))
    return out


def kinked(s, side, rows, line, out):
    line, out = np.array(line, float), np.array(out, float)
    for row in rows:
        if row["kind"] != "rail" or row["side"] != side or row.get("style") != "kink" or not len(s) or not s[0] <= row["start"] < row["end"] <= s[-1]:
            continue
        at, push = (float(x) for x in row["size"].split(";"))
        a, b, c = (int(np.argmin(abs(s - x))) // 2 * 2 for x in (row["start"], row["end"], at))
        if not a < c < b:
            continue
        corner = line[c] + out[c] * push
        for i, j, p, q in ((a, c, line[a].copy(), corner), (c, b, corner, line[b].copy())):
            line[i : j + 1] = p + np.linspace(0, 1, j - i + 1)[:, None] * (q - p)
            way = (q - p) / np.linalg.norm(q - p)
            square = np.array([-way[1], way[0]])
            out[i + 1 : j] = square * np.sign(square @ out[(i + j) // 2])
        out[c] = (out[c - 1] + out[c + 1]) / np.linalg.norm(out[c - 1] + out[c + 1])
    return line, out


def rail_line(road, side, start, end, origin=ORIGIN, rows=()):
    edge, n, z = outward(road, side)
    k = (road.s >= start) & (road.s <= end)
    seat = on_kerb(road.s[k], side, rows)
    reach = RAIL_OUT + KERB_OUT - KERB_SHIFT * seat
    line = gaussian_filter1d(edge[k] + n[k] * (RAIL_OUT + KERB_OUT), 4, axis=0, mode="nearest") - n[k] * (KERB_SHIFT * seat)[:, None]
    line += n[k] * np.maximum(reach - 0.02 - ((line - edge[k]) * n[k]).sum(1), 0)[:, None]
    line, out = kinked(road.s[k], side, rows, line, n[k])
    level = gaussian_filter1d(z[k], 4, mode="nearest")
    return to_track(np.c_[line, level], origin)[::2], np.c_[-out[:, 0], np.zeros(k.sum()), out[:, 1]][::2], seat[::2] * KERB_TOP


def open_ends(start, end, rows=()):
    return tuple(all(abs(s - row["start"]) > JOINED for row in rows if row["kind"] == "junction") for s in (start, end))


def rail_parts(road, side, start, end, origin=ORIGIN, spacing=2.0, rows=()):
    path, facing, base = rail_line(road, side, start, end, origin, rows)
    return hardware.rail(path, facing, spacing, ends=open_ends(start, end, rows), base=base)


def guardrail(road, dem, side, start, end, origin=ORIGIN, spacing=2.0, rows=()):
    return {name: join(parts) for name, parts in rail_parts(road, side, start, end, origin, spacing, rows).items()}


KERB = np.array([[0.0, -0.4], [0.0, 0.16], [-0.02, 0.18], [-0.28, 0.18], [-0.30, 0.16], [-0.30, -0.6]])


def kerb(road, side, start, end, origin=ORIGIN):
    edge, n, z = outward(road, side)
    k = (road.s >= start) & (road.s <= end)
    path = to_track(np.c_[edge[k] + n[k] * KERB_OUT, z[k]], origin)
    facing = np.c_[-n[k][:, 0], np.zeros(k.sum()), n[k][:, 1]]
    body = sweep(path, facing, KERB, 2 * np.hypot(*np.diff(KERB, axis=0).T).sum())
    return join([body, *(cap(path[i], facing[i], KERB) for i in (0, -1))])


def cap(at, inward, profile):
    p = at + inward * profile[:, :1] + np.array([0.0, 1.0, 0.0]) * profile[:, 1:]
    n = np.tile(np.cross(inward, [0.0, 1.0, 0.0]), (len(p), 1))
    k = np.arange(1, len(p) - 1)
    t = np.c_[np.zeros(len(k), int), k, k + 1]
    uv = profile - profile.min(0)
    return join([(p, uv, n, t), (p, uv, -n, t[:, ::-1])])
