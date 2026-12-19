from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .landmarks import box, quad, stand
from .mesh import to_track
from .roadside import outward
from .scenery import join, tube
from .summit import cover

GAP = 0.3
BATTER = 0.28
CAP = 0.5
TILE = 3.0
POLE_HIGH = 8.0
WIRE_HEIGHTS = (7.7, 7.7, 6.6)
WIRE_REACH = (-0.6, 0.6, 0.0)
LONGEST_WIRE = 75.0


def numbers(row, *default):
    given = [float(x) for x in (row.get("size") or "").split(";") if x]
    return (*given, *default[len(given) :])


def line(road, side, start, end, gap, origin=ORIGIN):
    edge, n, z = outward(road, side)
    k = np.flatnonzero((road.s >= start) & (road.s <= end))
    if len(k) < 2:
        raise ValueError(f"{start}-{end} m is too short")
    path = to_track(np.c_[edge[k] + n[k] * gap, gaussian_filter1d(z, 2, mode="nearest")[k]], origin)
    return path, np.c_[-n[k][:, 0], np.zeros(len(k)), n[k][:, 1]], road.s[k]


def strip(path, low, high):
    p = np.stack([path + low, path + high], 1)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    size = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    uv = np.stack([np.c_[along, np.zeros(len(along))], np.c_[along, -size]], 1) / TILE
    i = np.arange(len(path) * 2).reshape(-1, 2)
    t = np.concatenate([np.c_[i[:-1, 0], i[:-1, 1], i[1:, 1]], np.c_[i[:-1, 0], i[1:, 1], i[1:, 0]]])
    q = p.reshape(-1, 3)
    n = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
    normal = np.zeros_like(q)
    for c in range(3):
        np.add.at(normal, t[:, c], n)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    return q, uv.reshape(-1, 2), normal, t


def towards(part, way):
    p, uv, n, t = part
    if (n * way).sum(1).mean() < 0:
        return p, uv, -n, t[:, ::-1]
    return part


def revetment(road, side, start, end, height, origin=ORIGIN):
    path, facing, s = line(road, side, start, end, GAP, origin)
    h = height * np.clip(np.minimum(s - start, end - s) / 0.8 + 0.25, 0, 1)[:, None]
    up = np.array([0.0, 1.0, 0.0])
    foot, top = -up * 0.5 + facing * 0.5 * BATTER, up * h - facing * BATTER * h
    back = top - facing * CAP
    each = np.repeat(facing, 2, axis=0)
    return join([
        towards(strip(path, foot, top), each),
        towards(strip(path, top, back), up),
        towards(strip(path, back, back - up * (h + 0.5)), -each),
    ])


def carve(road, rows, points):
    out = np.array(points, float)
    d, i = cKDTree(road.centre).query(out[:, :2])
    across = (road.left[i] - road.right[i]) / road.width[i][:, None]
    shift = ((out[:, :2] - road.centre[i]) * across).sum(1)
    beyond = abs(shift) - road.width[i] / 2
    level = road.heights[i].mean(1)
    for row in rows:
        if row["kind"] != "wall" or not row.get("size"):
            continue
        height = numbers(row)[0]
        near = (d < 15) & (road.s[i] >= row["start"]) & (road.s[i] <= row["end"]) & ((shift > 0) == (row["side"] == "left"))
        near &= (beyond > 0.02) & (beyond < GAP + BATTER * height + CAP)
        limit = level + np.clip((beyond - GAP) / BATTER, 0, height) - 0.2
        out[near, 2] = np.minimum(out[near, 2], np.maximum(limit[near], level[near] - 0.02 - 0.18 * (beyond[near] > GAP)))
    return out


def fence(road, side, start, end, high=1.2, base=0.0, gap=GAP, origin=ORIGIN):
    path, _, s = line(road, side, start, end, gap, origin)
    up = np.array([0.0, 1.0, 0.0])
    low, top = up * base, up * (base + high)
    p, uv, n, t = strip(path, low, top)
    mesh = join([(p, uv * TILE, n, t), (p, uv * TILE, -n, t[:, ::-1])])
    posts = []
    for d in np.arange(s[0], s[-1], 2.0):
        foot = np.array([np.interp(d, s, path[:, j]) for j in range(3)])
        posts.append(tube([foot + low - up * 0.3, foot + top], [0.025, 0.025], 6))
    rails = [tube(path + e, np.full(len(path), 0.018), 5) for e in (low + up * 0.04, top)]
    return {"chain": mesh, "steel": join([*posts, *rails])}


def bridge_rail(road, side, start, end, colour, high=1.0, origin=ORIGIN):
    path, _, s = line(road, side, start, end, 0.2, origin)
    up = np.array([0.0, 1.0, 0.0])
    parts = [tube(path + up * high * k, np.full(len(path), r), 8) for k, r in ((1.0, 0.06), (0.66, 0.035), (0.34, 0.035))]
    for d in np.linspace(s[0], s[-1], max(int((s[-1] - s[0]) / 2.0) + 1, 2)):
        foot = np.array([np.interp(d, s, path[:, j]) for j in range(3)])
        parts.append(tube([foot - up * 0.3, foot + up * high], [0.055, 0.055], 8))
    return {f"paint_{colour}": join(parts)}


def pole(road, s, side, style="concrete", gap=0.6, origin=ORIGIN):
    foot, facing, _ = stand(road, s, side, gap, origin)
    up = np.array([0.0, 1.0, 0.0])
    kind = "cedar_bark" if "wood" in style else "concrete"
    made = {kind: tube([foot - up, foot + up * POLE_HIGH], [0.16, 0.1], 12, (1.0, 3.0))}
    steel = [box(foot + up * 7.6, facing, (1.5, 0.08, 0.08)), box(foot + up * 6.55, facing, (0.3, 0.06, 0.06))]
    if "lamp" in style:
        arm = [foot + up * 4.6, foot + up * 5.0 + facing * 0.25, foot + up * 5.2 + facing * 0.8]
        steel.append(tube(arm, [0.022] * 3, 6))
        made["whiteboard"] = box(foot + up * 5.1 + facing * 1.05, facing, (0.6, 0.1, 0.2))
    return {**made, "steel": join(steel)}


def wires(road, rows, origin=ORIGIN):
    poles = sorted((r for r in rows if r["kind"] == "pole"), key=lambda r: r["start"])
    up = np.array([0.0, 1.0, 0.0])
    parts = []
    for a, b in pairwise(poles):
        if b["start"] - a["start"] > LONGEST_WIRE:
            continue
        ends = [stand(road, r["start"], r["side"], numbers(r, 0.6)[0], origin)[:2] for r in (a, b)]
        t = np.linspace(0, 1, 13)[:, None]
        for high, reach in zip(WIRE_HEIGHTS, WIRE_REACH):
            side = [f * reach * (1 if r["side"] == a["side"] else -1) for (_, f), r in zip(ends, (a, b))]
            p, q = (foot + up * high + e for (foot, _), e in zip(ends, side))
            sag = 0.018 * np.linalg.norm(q - p)
            parts.append(tube(p * (1 - t) + q * t - up * sag * 4 * t * (1 - t), np.full(13, 0.012), 4))
    return {"wire": join(parts)} if parts else {}


def manhole(road, s, across=0.0, origin=ORIGIN):
    return {"manhole": cover(road, int(np.argmin(abs(road.s - s))), across, 0.4, origin)}


def drum(road, s, side, gap=0.5, origin=ORIGIN):
    foot, _, _ = stand(road, s, side, gap, origin)
    up = np.array([0.0, 1.0, 0.0])
    body = tube([foot - up * 0.1, foot + up * 0.85, foot + up * 0.9], [0.3, 0.3, 0.02], 18)
    band = [tube([foot + up * z, foot + up * (z + 0.16)], [0.305, 0.305], 18) for z in (0.2, 0.55)]
    return {"paint_yellow": body, "paint_green": join(band)}


def board(road, s, side, picture, wide=0.45, high=1.5, low=0.5, gap=0.6, face="up", origin=ORIGIN):
    foot, facing, i = stand(road, s, side, gap, origin)
    way = to_track(np.r_[road.centre[i - 2], 0.0][None], origin)[0] - to_track(np.r_[road.centre[i + 2], 0.0][None], origin)[0]
    way = way * [1, 0, 1] / np.linalg.norm(way[[0, 2]])
    look = {"up": -way, "down": way, "road": facing}[face]
    look = look + facing * 0.25 if face != "road" else look
    look = look / np.linalg.norm(look)
    right = np.cross([0.0, 1.0, 0.0], look)
    up = np.array([0.0, 1.0, 0.0])
    a, b = foot - right * wide / 2 + look * 0.04, foot + right * wide / 2 + look * 0.04
    corners = [a + up * low, b + up * low, b + up * (low + high), a + up * (low + high)]
    front = quad(corners, double=False)
    if front[2][0] @ look < 0:
        front = quad([corners[k] for k in (1, 0, 3, 2)], double=False)
    back = quad([c - look * 0.02 for c in (front[0][1], front[0][0], front[0][3], front[0][2])], double=False)
    legs = [0.0] if wide < 0.7 else [-wide * 0.38, wide * 0.38]
    posts = [tube([foot + right * x - up * 0.5, foot + right * x + up * (low + high)], [0.03, 0.03], 8) for x in legs]
    return {picture: front, "steel": join([*posts, back])}


def house(road, s, side, gap, wide, deep, high, colour="woodwall", roof="roofing", origin=ORIGIN):
    foot, facing, _ = stand(road, s, side, gap + deep / 2, origin)
    along = np.cross([0.0, 1.0, 0.0], facing)
    up = np.array([0.0, 1.0, 0.0])
    body = box(foot - up * 1.5, along, (wide, high + 1.5, deep))
    ridge = foot + up * (high + deep * 0.22)
    slopes, ends = [], []
    for sign in (1, -1):
        eave = foot + facing * sign * (deep / 2 + 0.5) + up * (high - 0.1)
        c = [eave - along * (wide / 2 + 0.4), eave + along * (wide / 2 + 0.4), ridge + along * (wide / 2 + 0.4), ridge - along * (wide / 2 + 0.4)]
        slopes.append(quad(c, uv=np.array([(0, 1), (wide / 2, 1), (wide / 2, 0), (0, 0)]) / 1.5))
        tip = foot + along * sign * wide / 2
        c = [tip - facing * deep / 2 + up * high, tip + facing * deep / 2 + up * high, tip + up * (high + deep * 0.22), tip + up * (high + deep * 0.22)]
        ends.append(gable(c[0], c[1], c[2]))
    p, uv, n, t = body
    return {colour: join([(p, uv / 2.0, n, t), *ends]), roof: join(slopes)}


def gable(a, b, c):
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    p, uv = np.array([a, b, c]), np.array([[0.0, 0.0], [1.0, 0.0], [0.5, -0.4]])
    return join([(p, uv, np.tile(n, (3, 1)), np.array([[0, 1, 2]])), (p, uv, np.tile(-n, (3, 1)), np.array([[0, 2, 1]]))])


def wall_parts(road, row):
    return {row["style"]: revetment(road, row["side"], row["start"], row["end"], numbers(row)[0])} if row.get("size") else {}


def fence_parts(road, row):
    return fence(road, row["side"], row["start"], row["end"], *numbers(row, 1.2, 0.0, GAP))


def board_parts(road, row):
    picture, _, face = row["style"].partition("/")
    return board(road, row["start"], row["side"], picture, *numbers(row, 0.45, 1.5, 0.5, 0.6), face or "up")


def house_parts(road, row):
    colour, _, roof = row["style"].partition("/")
    return house(road, row["start"], row["side"], *numbers(row, 1.5, 8.0, 5.0, 3.0), colour or "woodwall", roof or "roofing")


PARTS = {
    "wall": wall_parts,
    "fence": fence_parts,
    "railing": lambda road, r: bridge_rail(road, r["side"], r["start"], r["end"], r["style"], *numbers(r, 1.0)),
    "pole": lambda road, r: pole(road, r["start"], r["side"], r["style"], *numbers(r, 0.6)),
    "manhole": lambda road, r: manhole(road, r["start"], *numbers(r, 0.0)),
    "drum": lambda road, r: drum(road, r["start"], r["side"], *numbers(r, 0.5)),
    "board": board_parts,
    "house": house_parts,
}
