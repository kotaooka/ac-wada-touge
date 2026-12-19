import csv

import numpy as np
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .mesh import to_track
from .roadside import outward
from .scenery import join, tube

KINDS = ("wall", "mirror", "gate", "grate", "sign", "kerb", "board", "rail", "norail", "monument", "shelter")


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["start"], row["end"] = float(row["start"]), float(row["end"])
    return rows


def wall_style(rows, s, left):
    out = np.full(len(s), "cliff", dtype="<U12")
    for row in rows:
        if row["kind"] == "wall":
            side = left if row["side"] == "left" else ~left
            out[(s >= row["start"]) & (s <= row["end"]) & side] = row["style"]
    return out


def clear_walls(road, rows, spots, reach=5.0):
    out = np.array(spots, float)
    d, i = cKDTree(road.centre).query(out)
    side = road.left[i] - road.right[i]
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    left = ((out - road.centre[i]) * side).sum(1) > 0
    beyond = d - road.width[i] / 2
    move = (wall_style(rows, road.s[i], left) != "cliff") & (beyond < reach)
    away = np.where(left[:, None], side, -side)
    out[move] += away[move] * (reach - beyond[move])[:, None]
    return out


def quad(corners, uv=((0, 1), (1, 1), (1, 0), (0, 0)), double=True):
    c = np.asarray(corners, float)
    n = np.cross(c[1] - c[0], c[2] - c[0])
    n = np.tile(n / np.linalg.norm(n), (4, 1))
    front = (c, np.array(uv, float), n, np.array([[0, 1, 2], [0, 2, 3]]))
    back = (c, np.array(uv, float), -n, np.array([[0, 2, 1], [0, 3, 2]]))
    return join([front, back]) if double else front


def stand(road, s, side, gap, origin):
    i = int(np.argmin(abs(road.s - s)))
    edge, n, z = outward(road, side)
    foot = to_track(np.r_[edge[i] + n[i] * gap, z[i]][None], origin)[0]
    return foot, np.array([-n[i, 0], 0, n[i, 1]]), i


def disc(centre, facing, radius, count=28, bulge=0.0):
    side = np.cross([0, 1, 0], facing)
    side /= np.linalg.norm(side)
    up = np.cross(facing, side)
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    rim = centre + radius * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * up)
    p = np.r_[[centre + facing * bulge], rim]
    uv = np.r_[[[0.5, 0.5]], np.c_[0.5 + 0.5 * np.cos(a), 0.5 - 0.5 * np.sin(a)]]
    n = np.tile(facing, (len(p), 1))
    i = np.arange(count)
    t = np.c_[np.zeros(count, int), 1 + i, 1 + (i + 1) % count]
    return p, uv, n, t


def mirror(road, s, side, origin=ORIGIN):
    foot, facing, _ = stand(road, s, side, 0.75, origin)
    top = foot + [0, 2.95, 0]
    head = foot + [0, 2.35, 0] + facing * 0.12
    tilt = facing - [0, 0.14, 0]
    tilt /= np.linalg.norm(tilt)
    pole = tube([foot - [0, 0.8, 0], top], [0.038, 0.038], 10)
    shell = disc(head - tilt * 0.015, -tilt, 0.43)
    ring = disc(head, tilt, 0.43)
    glass = disc(head + tilt * 0.012, tilt, 0.39, bulge=0.04)
    return {"orange": join([pole, shell, ring]), "mirror": glass}


def grate(road, s, origin=ORIGIN, width=0.34):
    i = int(np.argmin(abs(road.s - s)))
    f = np.linspace(0.02, 0.98, 13)
    t = road.centre[i + 1] - road.centre[i - 1]
    t = t / np.linalg.norm(t) * width / 2
    xy, z = road.position(f)[i], road.surface(f)
    slope = (z[i + 1] - z[i - 1]) / np.linalg.norm(road.centre[i + 1] - road.centre[i - 1]) * width / 2
    a = to_track(np.c_[xy - t, z[i] - slope + 0.006], origin)
    b = to_track(np.c_[xy + t, z[i] + slope + 0.006], origin)
    p = np.concatenate([a, b])
    u = f * road.width[i] / 1.0
    uv = np.r_[np.c_[u, np.zeros(13)], np.c_[u, np.ones(13)]]
    k = np.arange(12)
    tri = np.concatenate([np.c_[k, k + 1, k + 14], np.c_[k, k + 14, k + 13]])
    n = np.cross(p[tri[0, 1]] - p[tri[0, 0]], p[tri[0, 2]] - p[tri[0, 0]])
    if n[1] < 0:
        tri = tri[:, ::-1]
    return p, uv, np.tile([0.0, 1.0, 0.0], (26, 1)), tri


def gate(road, s, origin=ORIGIN):
    a, _, _ = stand(road, s, "left", 0.7, origin)
    b, _, _ = stand(road, s, "right", 0.7, origin)
    height = max(a[1], b[1]) + 4.7
    across = (b - a) * [1, 0, 1]
    across /= np.linalg.norm(across)
    poles = [tube([p - [0, 0.8, 0], [p[0], height + 0.3, p[2]]], [0.07, 0.06], 10) for p in (a, b)]
    beam = tube([[a[0], height + 0.2, a[2]], [b[0], height + 0.2, b[2]]], [0.04, 0.04], 8)
    mid = (a + b) / 2
    half = min(np.linalg.norm((b - a) * [1, 0, 1]) / 2 - 0.15, 2.6)
    low, high = height - 0.45, height + 0.12
    left, right = mid - across * half, mid + across * half
    off = np.cross(across, [0, 1, 0]) * 0.05
    faces = []
    for sign in (1, -1):
        l, r = (left, right) if sign > 0 else (right, left)
        corners = [[l[0], low, l[2]], [r[0], low, r[2]], [r[0], high, r[2]], [l[0], high, l[2]]]
        q = quad(corners, double=False)
        shift = q[2][0] * np.linalg.norm(off)
        faces.append((q[0] + shift, *q[1:]))
    return {"steel": join([*poles, beam]), "banner": join(faces)}


def trail_sign(road, s, side, origin=ORIGIN):
    foot, facing, _ = stand(road, s, side, 1.0, origin)
    along = np.cross([0, 1, 0], facing)
    post = tube([foot - [0, 0.4, 0], foot + [0, 1.75, 0]], [0.075, 0.075], 12)
    board = []
    for x in (1, -1):
        a, b = foot + along * 0.08 * x + facing * 0.02, foot + along * 0.92 * x + facing * 0.02
        l, r = (a, b) if np.dot(np.cross(b - a, [0, 1, 0]), facing) > 0 else (b, a)
        uv = ((0, 1), (1, 1), (1, 0), (0, 0))
        board.append(quad([l + [0, 1.3, 0], r + [0, 1.3, 0], r + [0, 1.55, 0], l + [0, 1.55, 0]], uv))
    return {"wood": post, "trail": join(board)}


def box(base, along, size, tilt=0.0):
    long, high, deep = size
    u = np.asarray(along, float) / np.linalg.norm(along)
    w = np.cross(u, [0.0, 1.0, 0.0])
    up = np.array([0.0, 1.0, 0.0]) + w * tilt
    points, uvs, normals, tris = [], [], [], []
    axes = [(u, long, up, high, w, deep), (w, deep, up, high, u, long), (u, long, w, deep, up, high)]
    centre = np.asarray(base, float) + up * high / 2
    for a, la, b, lb, c, lc in axes:
        for sign in (1, -1):
            q = centre + c * lc / 2 * sign + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.stack([a * la / 2, b * lb / 2])
            n = np.cross(q[1] - q[0], q[2] - q[0])
            k = np.array([[0, 1, 2], [0, 2, 3]])
            if np.dot(n, c * sign) < 0:
                k, n = k[:, ::-1], -n
            tris.append(k + 4 * len(points))
            points.append(q)
            normals.append(np.tile(n / np.linalg.norm(n), (4, 1)))
            uvs.append(np.array([[0, lb], [la, lb], [la, 0], [0, 0]]))
    return np.concatenate(points), np.concatenate(uvs), np.concatenate(normals), np.concatenate(tris)


def monument(road, s, side, origin=ORIGIN):
    foot, facing, _ = stand(road, s, side, 1.3, origin)
    along = np.cross([0, 1, 0], facing)
    plinth = box(foot - [0, 0.3, 0], along, (1.5, 0.95, 0.9))
    slab = box(foot + [0, 0.65, 0], along, (0.95, 2.5, 0.28))
    return {"granite": join([plinth, slab])}


def shelter(road, s, side, origin=ORIGIN, long=6.0, deep=2.4):
    foot, facing, _ = stand(road, s, side, 2.2 + deep / 2, origin)
    along = np.cross([0, 1, 0], facing)
    wood = []
    for x in (-long / 2 + 0.15, 0, long / 2 - 0.15):
        for y in (-deep / 2 + 0.15, deep / 2 - 0.15):
            wood.append(box(foot + along * x + facing * y - [0, 0.3, 0], along, (0.12, 2.6, 0.12)))
    for x in (-long / 4, long / 4):
        wood.append(box(foot + along * x + [0, 0.66, 0], along, (1.8, 0.07, 0.75)))
        wood.append(box(foot + along * x, along, (0.12, 0.66, 0.5)))
        for y in (-0.7, 0.7):
            wood.append(box(foot + along * x + facing * y + [0, 0.36, 0], along, (1.8, 0.06, 0.3)))
            wood.append(box(foot + along * x + facing * y, along, (0.1, 0.36, 0.25)))
    roof = box(foot + [0, 2.35, 0], along, (long + 0.7, 0.07, deep + 0.7))
    return {"wood": join(wood), "roofing": roof}
