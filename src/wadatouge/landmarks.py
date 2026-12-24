import csv

import numpy as np
from scipy.spatial import cKDTree

from . import hardware, seat
from .grid import ORIGIN
from .mesh import to_track
from .roadside import outward
from .scenery import join, spar, tube

KINDS = ("pulloff", "wall", "mirror", "gate", "grate", "sign", "kerb", "board", "rail", "norail", "barrier", "summit", "fence", "railing", "pole", "manhole", "drum", "house", "level", "edge", "clearing", "shoulder", "trailside", "junction", "stairs", "taper", "height", "bench", "toe")


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["start"], row["end"] = float(row["start"]), float(row["end"])
    return rows


def level_spots(rows):
    sizes = [(row, [float(x) for x in (row["size"] or "4").split(";")]) for row in rows if row["kind"] == "level" and row["style"] not in ("fan", "flat")]
    return [(row["start"], row["end"], size[0] / 100, *size[1:]) for row, size in sizes]


def fan_spots(rows):
    return [(row["side"], row["start"], row["end"], *(float(x) for x in (row["size"] or "6").split(";"))) for row in rows if row["kind"] == "level" and row["style"] == "fan"]


def flat_spots(rows):
    return [(row["side"], row["start"], row["end"], *(float(x) for x in (row["size"] or "4").split(";"))) for row in rows if row["kind"] == "level" and row["style"] == "flat"]


def edge_fixes(rows):
    return [(r["side"], r["start"], r["end"], r["style"] == "straight") for r in rows if r["kind"] == "edge" and r["style"] not in ("smooth", "inset")]


def edge_eases(rows):
    return [(r["side"], r["start"], r["end"]) for r in rows if r["kind"] == "edge" and r["style"] == "smooth"]


def edge_insets(rows):
    sizes = [(r, [float(x) for x in (r["size"] or "0.5").split(";")]) for r in rows if r["kind"] == "edge" and r["style"] == "inset"]
    return [(r["side"], r["start"], r["end"], *size) for r, size in sizes]


LOW_WALLS = ("lattice", "masonry", "blocks", "mosswall")


def wall_style(rows, s, left, banks=False):
    out = np.full(len(s), "cliff", dtype="<U12")
    for row in rows:
        if row["kind"] == "wall":
            side = left if row["side"] == "left" else ~left
            style = row["style"].removesuffix("+net")
            out[(s >= row["start"]) & (s <= row["end"]) & side] = "cliff" if banks and style in LOW_WALLS and not row.get("size") else style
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
    d, i = cKDTree(road.centre).query(out)
    out[move & (d - road.width[i] / 2 < 0.8)] = np.nan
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
    spot = edge[i] + n[i] * gap
    foot = to_track(np.r_[spot, seat.raised(spot[0], spot[1], float(z[i]))][None], origin)[0]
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


def mirror(road, s, side, origin=ORIGIN, gap=0.75, plate="", double=False):
    foot, facing, _ = stand(road, s, side, gap, origin)
    made = hardware.double_mirror(foot, facing) if double else hardware.curve_mirror(foot, facing)
    right = np.cross([0, 1, 0], facing)
    low, high, wide, name = (1.05, 1.7, 0.085, f"mirror_{plate}") if plate else (1.5, 1.62, 0.04, "paint_white")
    corner = [foot + facing * 0.052 + right * x * wide + [0, y, 0] for x, y in ((-1, low), (1, low), (1, high), (-1, high))]
    made[name] = quad(corner)
    return made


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
    poles = [tube([p - [0, 0.8, 0], [p[0], height + 0.3, p[2]]], [0.1, 0.09], 14) for p in (a, b)]
    beam = spar([[a[0], height + 0.2, a[2]], [b[0], height + 0.2, b[2]]], 0.04, 8)
    mid = (a + b) / 2
    half = min(np.linalg.norm((b - a) * [1, 0, 1]) / 2 - 0.15, 2.6)
    low, high = height - 0.45, height + 0.12
    left, right = mid - across * half, mid + across * half
    i = int(np.argmin(abs(road.s - s)))
    lower = to_track(np.r_[road.centre[i + 4] - road.centre[i], 0.0][None], (0.0, 0.0))[0]
    corners = [[p[0], z, p[2]] for p, z in ((left, low), (right, low), (right, high), (left, high))]
    front = quad(corners, double=False)
    if front[2][0] @ lower < 0:
        front = quad([corners[k] for k in (1, 0, 3, 2)], double=False)
    face = front[0] + front[2][0] * 0.05, *front[1:]
    long = 2 * half
    back = [box([mid[0], z, mid[2]] - front[2][0] * 0.02, across, (long, size, deep)) for z, size, deep in ((low, high - low, 0.05), (low - 0.02, 0.05, 0.08), (high - 0.03, 0.05, 0.08))]
    arms = [spar([[p[0], z, p[2]], [q[0], z, q[2]]], 0.03, 8) for p, q in ((a, left), (b, right)) for z in (low + 0.1, high - 0.1)]
    return {"steel": join([*poles, beam, *arms]), "v_plyold": join(back), "banner": face}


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



def barrier(road, s, ahead, origin=ORIGIN, length=2.0, count=13):
    i = int(np.clip(np.argmin(abs(road.s - s)), 2, len(road.s) - 3))
    track = to_track(np.c_[road.centre, road.heights.mean(1)], origin)
    way = (track[i + 2] - track[i - 2]) * [1, 0, 1]
    way /= np.linalg.norm(way)
    across = np.cross(way, [0, 1, 0])
    middle = track[i] + way * ahead
    blocks = [box(middle + across * length * (k - (count - 1) / 2) - [0, 1.0, 0], across, (length - 0.06, 1.7, 0.5)) for k in range(count)]
    return {"concrete": join(blocks)}
