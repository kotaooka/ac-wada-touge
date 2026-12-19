from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import lettering

UP = np.array([0.0, 1.0, 0.0])
SIZE = 1024
K = 2
FRONT = (0, 0, 576, 960)
SIDE = (592, 0, 880, 704)
LABELS = tuple((592 + 48 * i, 720, 640 + 48 * i, 832) for i in range(8))
FLAP = (592, 848, 848, 944)
PAINT, DARK, STEEL, INNER, BLACK, LIT = ((896 + 64 * (i % 2), 64 * (i // 2), 960 + 64 * (i % 2), 64 + 64 * (i // 2)) for i in range(6))
HIGH, FOOT, DEEP = 1.83, 0.13, 0.74
BIN_FRONT, BIN_SIDE = (0, 0, 256, 512), (256, 0, 448, 512)
BIN_HOLE, BIN_LID, BIN_BODY = (448, 0, 512, 64), (448, 64, 512, 128), (448, 128, 512, 192)
BIN_WIDE, BIN_DEEP, BIN_HIGH, BIN_LID_AT = 0.47, 0.35, 0.9, 0.67
ROWS = {"paint_white": tuple((0, 64 * i, 512, 64 + 64 * i) for i in range(4)), "steel": tuple((0, 256 + 64 * i, 512, 320 + 64 * i) for i in range(3))}
FRAME, BOLT = (0, 448, 512, 480), (0, 480, 32, 512)
DRINKS = (
    ((36, 92, 188), (230, 232, 236), 0), ((214, 120, 34), (240, 200, 60), 0), ((70, 150, 70), (196, 214, 150), 0), ((170, 40, 44), (60, 30, 24), 1),
    ((60, 50, 44), (212, 180, 120), 1), ((112, 190, 220), (236, 240, 244), 0), ((224, 204, 60), (236, 226, 150), 0), ((90, 60, 130), (150, 60, 110), 1),
)


def face(points, normal, uv=None, paint=None):
    p = np.asarray(points, float)
    n = np.asarray(normal, float)
    return p, np.tile(n, (len(p), 1)) if n.ndim == 1 else n, uv, paint


def cuboid(low, high, skip=()):
    low, high = np.asarray(low, float), np.asarray(high, float)
    made = []
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        for sign, name in ((1, "+"), (-1, "-")):
            if name + "xyz"[axis] in skip:
                continue
            corners = np.zeros((4, 3))
            corners[:, axis] = high[axis] if sign > 0 else low[axis]
            corners[:, a] = [low[a], high[a], high[a], low[a]]
            corners[:, b] = [low[b], low[b], high[b], high[b]]
            made.append(face(corners, np.eye(3)[axis] * sign))
    return made


def rounded(x0, x1, z0, z1, radius, steps):
    points, normals = [], []
    for k, (cx, cz) in enumerate(((x1 - radius, z1 - radius), (x0 + radius, z1 - radius), (x0 + radius, z0 + radius), (x1 - radius, z0 + radius))):
        for a in np.linspace(0, np.pi / 2, steps + 1) + k * np.pi / 2:
            normals.append((np.cos(a), np.sin(a)))
            points.append((cx + radius * np.cos(a), cz + radius * np.sin(a)))
    return np.array(points), np.array(normals)


def prism(ring, normals, y0, y1, skip=None, ends=False):
    made = []
    count = len(ring)
    for i in range(count):
        j = (i + 1) % count
        if np.linalg.norm(ring[i] - ring[j]) < 1e-7:
            continue
        n = np.array([[normals[k][0], 0.0, normals[k][1]] for k in (i, j, j, i)])
        if skip and skip(n.mean(0)):
            continue
        made.append(face([(ring[i][0], y0, ring[i][1]), (ring[j][0], y0, ring[j][1]), (ring[j][0], y1, ring[j][1]), (ring[i][0], y1, ring[i][1])], n))
    if ends:
        for y, sign in ((y0, -1.0), (y1, 1.0)):
            made.append(face([(x, y, z) for x, z in ring], UP * sign))
    return made


def cabinet(x0, x1, z0, z1, y0, y1, radius, bevel, steps=3, skip=None):
    ring, normals = rounded(x0, x1, z0, z1, radius, steps)
    made = prism(ring, normals, y0, y1 - bevel, skip)
    inner, _ = rounded(x0 + bevel, x1 - bevel, z0 + bevel, z1 - bevel, max(radius - bevel, 1e-3), steps)
    count = len(ring)
    for i in range(count):
        j = (i + 1) % count
        if np.linalg.norm(ring[i] - ring[j]) < 1e-7:
            continue
        side = [np.array([normals[k][0], 0.35, normals[k][1]]) / np.hypot(1, 0.35) for k in (i, j)]
        n = np.array([side[0], side[1], UP * 0.94 + side[1] * 0.3, UP * 0.94 + side[0] * 0.3])
        made.append(face([(ring[i][0], y1 - bevel, ring[i][1]), (ring[j][0], y1 - bevel, ring[j][1]), (inner[j][0], y1, inner[j][1]), (inner[i][0], y1, inner[i][1])], n))
    made.append(face([(x, y1, z) for x, z in inner], UP))
    return made


def lathe(profile, sides, rect=None, size=SIZE, lid=True):
    profile = np.asarray(profile, float)
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    spin = np.c_[np.cos(angles), np.zeros(sides + 1), np.sin(angles)]
    top, low = profile[:, 0].max(), profile[:, 0].min()
    made = []
    for (ya, ra), (yb, rb) in pairwise(profile):
        out, lift = yb - ya, ra - rb
        long = np.hypot(out, lift)
        if long < 1e-9:
            continue
        for k in range(sides):
            pts = [spin[k] * ra + UP * ya, spin[k + 1] * ra + UP * ya, spin[k + 1] * rb + UP * yb, spin[k] * rb + UP * yb]
            n = np.array([spin[i] * out / long + UP * lift / long for i in (k, k + 1, k + 1, k)])
            uv = None
            if rect:
                uv = np.array([spot(rect, i / sides, (top - y) / (top - low), size) for i, y in ((k, ya), (k + 1, ya), (k + 1, yb), (k, yb))])
            made.append(face(pts, n, uv))
    if lid:
        pts = [spin[k] * profile[-1, 1] + UP * profile[-1, 0] for k in range(sides)]
        uv = np.array([spot(rect, 0.5, 0.01, size)] * sides) if rect else None
        made.append(face(pts, UP, uv))
    return made


def moved(faces, origin, x, y, z):
    turn = np.stack([np.asarray(v, float) for v in (x, y, z)])
    return [(np.asarray(origin, float) + p @ turn, n @ turn, uv, paint) for p, n, uv, paint in faces]


def spot(rect, s, t, size=SIZE):
    x0, y0, x1, y1 = rect
    return (x0 + 1.5 + (x1 - x0 - 3) * np.clip(s, 0, 1)) / size, (y0 + 1.5 + (y1 - y0 - 3) * np.clip(t, 0, 1)) / size


def plain(rect, size=SIZE):
    return lambda p, n: np.tile(spot(rect, 0.5, 0.5, size), (len(p), 1))


def skinned(faces, rule, paint):
    return [(p, n, rule(p, n.mean(0)) if uv is None else uv, paint) for p, n, uv, _ in faces]


def assembled(faces, foot, right, front):
    turn = np.stack([right, UP, front])
    groups = {}
    for p, n, uv, paint in faces:
        flat = np.cross(p[1] - p[0], p[2] - p[0])
        if flat @ n.mean(0) < 0:
            p, n, uv = p[::-1], n[::-1], uv[::-1]
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        fan = np.array([[0, k, k + 1] for k in range(1, len(p) - 1)])
        groups.setdefault(paint, []).append((foot + p @ turn, np.asarray(uv, float), n @ turn, fan))
    made = {}
    for paint, parts in groups.items():
        base = np.cumsum([0] + [len(q[0]) for q in parts[:-1]])
        made[paint] = (*(np.concatenate([q[i] for q in parts]) for i in range(3)), np.concatenate([q[3] + b for q, b in zip(parts, base, strict=True)]))
    return made


def look(degrees):
    a = np.radians(degrees)
    return np.array([np.cos(a), 0.0, -np.sin(a)])


def standing(ground, x, y, degrees, wide=0.0, deep=0.0):
    front = look(degrees)
    right = np.cross(UP, front)
    foot = ground.put([(x, y)])[0]
    if wide:
        corners = [(x + right[0] * a + front[0] * b, y - right[2] * a - front[2] * b) for a in (-wide / 2, wide / 2) for b in (-deep / 2, deep / 2)]
        foot[1] = max(foot[1], ground.put(corners)[:, 1].max())
    return foot, right, front


def metres(p, n):
    k = int(np.argmax(abs(n)))
    a, b = [i for i in range(3) if i != k]
    return np.c_[p[:, a], -p[:, b] if b == 1 else p[:, b]]


def layout(wide):
    x0, x1 = -wide / 2 + 0.05, wide / 2 - 0.19
    tiers = [1.74 - 0.24 * i for i in range(3)]
    middle = wide / 2 - 0.105
    return {
        "window": (x0, x1), "tiers": tiers, "cells": [(x0, x1, top - 0.18, top) for top in tiers], "rails": [(x0, x1, top - 0.24, top - 0.18) for top in tiers],
        "slots": int((x1 - x0) / 0.078), "column": (wide / 2 - 0.17, wide / 2 - 0.04), "middle": middle,
        "delivery": (-wide / 2 + 0.12, wide / 2 - 0.3, 0.25, 0.47), "cup": (middle - 0.045, middle + 0.045, 0.6, 0.68),
        "coin": (middle - 0.03, middle + 0.03, 1.4, 1.47), "bill": (middle - 0.05, middle + 0.05, 1.25, 1.32), "lever": (middle - 0.02, middle + 0.02, 1.13, 1.19),
    }


def machine_rule(wide):
    def rule(p, n):
        if n[2] > 0.6:
            return np.array([spot(FRONT, (q[0] + wide / 2) / wide, (HIGH - q[1]) / (HIGH - FOOT)) for q in p])
        if abs(n[0]) > 0.6:
            return np.array([spot(SIDE, (q[2] + DEEP / 2) / DEEP, (HIGH - q[1]) / (HIGH - FOOT)) for q in p])
        return np.tile(spot(PAINT, 0.5, 0.5), (len(p), 1))

    return rule


def plate(xs, ys, holes, z):
    made = []
    xs, ys = sorted(set(xs)), sorted(set(ys))
    for xa, xb in pairwise(xs):
        for ya, yb in pairwise(ys):
            cx, cy = (xa + xb) / 2, (ya + yb) / 2
            if any(h[0] < cx < h[1] and h[2] < cy < h[3] for h in holes):
                continue
            made.append(face([(xa, ya, z), (xb, ya, z), (xb, yb, z), (xa, yb, z)], (0, 0, 1)))
    return made


def recess(hole, z, deep):
    x0, x1, y0, y1 = hole
    walls = cuboid((x0, y0, z - deep), (x1, y1, z), skip=("+z", "-z"))
    walls = [(p, -n, uv, paint) for p, n, uv, paint in walls]
    return walls, [face([(x0, y0, z - deep), (x1, y0, z - deep), (x1, y1, z - deep), (x0, y1, z - deep)], (0, 0, 1))]


def drink(kind, rect, rng):
    if kind:
        profile = [(0.0, 0.026), (0.004, 0.031), (0.112, 0.031), (0.12, 0.026)]
    else:
        profile = [(0.0, 0.027), (0.004, 0.03), (0.108, 0.03), (0.138, 0.013), (0.162, 0.013)]
    made = lathe(profile, 6, rect)
    a = rng.uniform(-0.25, 0.25) - np.pi / 3
    return moved(made, (0, 0, 0), (np.cos(a), 0, np.sin(a)), UP, (-np.sin(a), 0, np.cos(a)))


def machine(ground, x, y, degrees, colour, wide=1.03, seed=0):
    name, lit = f"v_vend_{colour}", f"v_machine_lit_{colour}"
    foot, right, front = standing(ground, x, y, degrees, wide, DEEP)
    plan = layout(wide)
    rule, z = machine_rule(wide), DEEP / 2
    radius, bevel = 0.03, 0.022
    faces = skinned(cabinet(-wide / 2, wide / 2, -z, z, FOOT, HIGH, radius, bevel, skip=lambda n: n[2] > 0.999), rule, name)
    faces += skinned(cuboid((-wide / 2 + 0.025, 0.04, -z + 0.025), (wide / 2 - 0.025, FOOT, z - 0.03), skip=("+y", "-y")), plain(DARK), name)
    holes = [*plan["cells"], plan["delivery"], plan["cup"]]
    solid = [*plan["rails"], plan["coin"], plan["bill"], plan["lever"]]
    xs = [-wide / 2 + radius, wide / 2 - radius] + [h[k] for h in holes + solid for k in (0, 1)]
    ys = [FOOT, HIGH - bevel] + [h[k] for h in holes + solid for k in (2, 3)]
    faces += skinned(plate(xs, ys, holes, z), rule, name)
    for hole, deep, wall in [(c, 0.1, INNER) for c in plan["cells"]] + [(plan["delivery"], 0.08, BLACK), (plan["cup"], 0.04, BLACK)]:
        walls, back = recess(hole, z, deep)
        glow = lit if wall == INNER else name
        faces += skinned(walls, plain(wall), glow) + skinned(back, rule, glow)
    for x0, x1, y0, y1 in plan["rails"]:
        faces += skinned(cuboid((x0, y0 + 0.004, z), (x1, y1 - 0.004, z + 0.009), skip=("-z",)), lambda p, n: rule(p, n) if n[2] > 0.6 else plain(STEEL)(p, n), lit)
    for key, out in (("coin", 0.012), ("bill", 0.022), ("lever", 0.03)):
        x0, x1, y0, y1 = plan[key]
        faces += skinned(cuboid((x0, y0, z), (x1, y1, z + out), skip=("-z",)), lambda p, n: rule(p, n) if n[2] > 0.6 else plain(DARK)(p, n), name)
    x0, x1 = plan["window"]
    faces += skinned(cuboid((x0 - 0.025, 1.752, z), (x1 + 0.025, 1.778, z + 0.03), skip=("-z",)), plain(PAINT), name)
    dx0, dx1, dy0, dy1 = plan["delivery"]
    flap = face([(dx0 + 0.004, dy0 + 0.012, z - 0.045), (dx1 - 0.004, dy0 + 0.012, z - 0.045), (dx1 - 0.004, dy1 - 0.004, z - 0.006), (dx0 + 0.004, dy1 - 0.004, z - 0.006)], (0, 0.2, 0.98))
    faces += skinned([flap], lambda p, n: np.array([spot(FLAP, (q[0] - dx0) / (dx1 - dx0), (dy1 - q[1]) / (dy1 - dy0)) for q in p]), name)
    rng = np.random.default_rng(seed + 11)
    pitch = (x1 - x0) / plan["slots"]
    for cx0, _, cy0, _ in plan["cells"]:
        kind, left = int(rng.integers(len(DRINKS))), 0
        for k in range(plan["slots"]):
            if left == 0:
                kind, left = int(rng.integers(len(DRINKS))), int(rng.integers(1, 4))
            left -= 1
            faces += [(p + [cx0 + pitch * (k + 0.5), cy0 + 0.003, z - 0.055], n, uv, lit) for p, n, uv, _ in drink(DRINKS[kind][2], LABELS[kind], rng)]
    faces += skinned(cuboid((-wide / 2 - 0.025, -0.35, -z - 0.05), (wide / 2 + 0.025, 0.045, z + 0.09), skip=("-y",)), metres, "v_base")
    return assembled(faces, foot, right, front)


def bin_rule(p, n):
    if abs(n[2]) > 0.6:
        return np.array([spot(BIN_FRONT, (q[0] * np.sign(n[2]) + BIN_WIDE / 2) / BIN_WIDE, (BIN_HIGH - q[1]) / BIN_HIGH, 512) for q in p])
    if abs(n[0]) > 0.6:
        return np.array([spot(BIN_SIDE, (q[2] + BIN_DEEP / 2) / BIN_DEEP, (BIN_HIGH - q[1]) / BIN_HIGH, 512) for q in p])
    return np.tile(spot(BIN_LID, 0.5, 0.5, 512), (len(p), 1))


def recycle(ground, x, y, degrees, name="v_recycle"):
    foot, right, front = standing(ground, x, y, degrees, BIN_WIDE, BIN_DEEP)
    w, d = BIN_WIDE / 2, BIN_DEEP / 2
    faces = skinned(cabinet(-w + 0.012, w - 0.012, -d + 0.012, d - 0.012, -0.25, BIN_LID_AT + 0.01, 0.03, 0.004), bin_rule, name)
    holes = [(-0.115, 0.79), (0.115, 0.79)]
    lid = cabinet(-w, w, -d, d, BIN_LID_AT, BIN_HIGH, 0.04, 0.03, steps=4, skip=lambda n: n[2] > 0.999)
    faces += skinned(lid, bin_rule, name)
    faces += skinned([face([(-w, BIN_LID_AT, -d), (w, BIN_LID_AT, -d), (w, BIN_LID_AT, d), (-w, BIN_LID_AT, d)], -UP)], plain(BIN_LID, 512), name)
    cuts = [h[0] + e * 0.075 for h in holes for e in (-1, 1)]
    xs, ys = [-w + 0.04, w - 0.04, *cuts], [BIN_LID_AT, BIN_HIGH - 0.03, 0.715, 0.865]
    faces += skinned(plate(xs, ys, [(cuts[0], cuts[1], 0.715, 0.865), (cuts[2], cuts[3], 0.715, 0.865)], d), bin_rule, name)
    for cx, cy in holes:
        sides = 16
        angles = np.linspace(0, 2 * np.pi, sides + 1)
        circle = np.c_[np.cos(angles), np.sin(angles)]
        for k in range(sides):
            a, b = circle[k], circle[k + 1]
            outer = []
            for q in (a, b):
                scale = 0.075 / max(abs(q[0]), abs(q[1]))
                outer.append((cx + q[0] * scale, cy + q[1] * scale, d))
            inner = [(cx + q[0] * 0.066, cy + q[1] * 0.066, d) for q in (a, b)]
            faces += skinned([face([outer[0], outer[1], inner[1], inner[0]], (0, 0, 1))], bin_rule, name)
        collar = lathe([(0.0, 0.066), (0.012, 0.062), (0.012, 0.054), (-0.05, 0.054)], sides, lid=False)
        faces += skinned(moved(collar, (cx, cy, d), (1, 0, 0), (0, 0, 1), (0, 1, 0)), plain(BIN_BODY, 512), name)
        faces += skinned([face([(cx + q[0] * 0.054, cy + q[1] * 0.054, d - 0.05) for q in circle[:-1]], (0, 0, 1))], plain(BIN_HOLE, 512), name)
    return assembled(faces, foot, right, front)


def plank(long, wide, thick, rect, turn=0):
    ring, normals = rounded(-wide / 2, wide / 2, -thick / 2, thick / 2, 0.006, 1)

    def rule(p, n):
        across = 0.5 + p[:, 0] / wide * 0.9
        return np.array([spot(rect, (q[1] / long if not turn else 1 - q[1] / long), t, 512) for q, t in zip(p, across, strict=True)])

    return skinned(prism(ring, normals, 0.0, long, ends=True), rule, "v_benchkit")


def bolt(at, axis_y, axis_z):
    axis_x = np.cross(axis_y, axis_z)
    return skinned(moved(lathe([(0.0, 0.012), (0.004, 0.012), (0.007, 0.007)], 6), at, axis_x, axis_y, axis_z), plain(BOLT, 512), "v_benchkit")


def bar(a, b, wide, deep, long_axis=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    s = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    s = s - u * (s @ u)
    s /= np.linalg.norm(s)
    made = moved(cuboid((0, -wide / 2, -deep / 2), (np.linalg.norm(b - a), wide / 2, deep / 2)), a, u, s, np.cross(u, s))

    def rule(p, n):
        along = (p - a) @ u
        side = (p - a) @ s + (p - a) @ np.cross(u, s)
        return np.array([spot(FRAME, 0.05 + 0.45 * q, 0.5 + 8 * t, 512) for q, t in zip(along, side, strict=True)])

    return skinned(made, rule, "v_benchkit")


def bench(ground, x, y, degrees, wide, seat, board=None, seed=0):
    foot, right, front = standing(ground, x, y, degrees)
    rows = ROWS.get(seat, ROWS["steel"])
    rng = np.random.default_rng(seed + int(wide * 100))
    lean = np.radians(11.0)
    rise, back = np.array([0.0, np.cos(lean), -np.sin(lean)]), np.array([0.0, np.sin(lean), np.cos(lean)])
    faces = []
    top = 0.43
    spots = [-0.4 * wide, 0.4 * wide] if wide < 2.2 else [-0.42 * wide, 0.0, 0.42 * wide]
    for k, z in enumerate((-0.135, -0.04, 0.055, 0.15)):
        faces += moved(plank(wide, 0.085, 0.028, rows[int(rng.integers(len(rows)))], k % 2), (-wide / 2, top - 0.014, z), (0, 0, 1), (1, 0, 0), (0, 1, 0))
        faces += [f for sx in spots for f in bolt((sx, top, z), UP, (0, 0, 1))]
    hinge = np.array([0.0, top - 0.06, -0.2])
    if board:
        low = 0.62 - hinge[1]
        slab = moved(cuboid((-wide / 2, low, 0.018), (wide / 2, low + 0.27, 0.036)), hinge, (1, 0, 0), rise, back)
        for p, n, _, _ in slab:
            if n.mean(0) @ back > 0.9:
                local = (p - hinge) @ np.stack([np.array([1.0, 0, 0]), rise]).T
                faces.append((p, n, np.c_[(local[:, 0] + wide / 2) / wide, 1 - (local[:, 1] - low) / 0.27], board))
            else:
                faces.append((p, n, np.full((len(p), 2), 0.5), "paint_green"))
        heights = [low + 0.05, low + 0.22]
    else:
        heights = []
        for k, h in enumerate((0.2, 0.31, 0.42)):
            faces += moved(plank(wide, 0.085, 0.028, rows[int(rng.integers(len(rows)))], k % 2), hinge + rise * h + back * 0.032 - np.array([wide / 2, 0, 0]), rise, (1, 0, 0), back)
            heights.append(h)
    for sx in spots:
        side = np.array([sx, 0.0, 0.0])
        faces += bar(side + hinge - rise * ((hinge[1] + 0.25) / np.cos(lean)), side + hinge + rise * 0.5, 0.04, 0.035)
        faces += bar(side + [0, -0.25, 0.16], side + [0, top - 0.03, 0.16], 0.04, 0.035)
        faces += bar(side + [0, top - 0.047, -0.215], side + [0, top - 0.047, 0.2], 0.04, 0.035)
        faces += bar(side + [0, 0.11, -0.13], side + [0, 0.11, 0.16], 0.03, 0.025)
        for z in (-0.125, 0.16):
            faces += skinned(cuboid((sx - 0.045, 0.0, z - 0.045), (sx + 0.045, 0.008, z + 0.045), skip=("-y",)), plain(BOLT, 512), "v_benchkit")
            faces += bolt((sx + 0.028, 0.008, z + 0.028), UP, (0, 0, 1))
        for h in heights:
            faces += bolt(side + hinge + rise * h + back * (0.036 if board else 0.046), back, rise)
    faces += bar((spots[0], top - 0.06, 0.0), (spots[-1], top - 0.06, 0.0), 0.03, 0.03)
    faces += bar((spots[0], 0.11, 0.015), (spots[-1], 0.11, 0.015), 0.025, 0.025)
    return assembled(faces, foot, right, front)


def cloud(rng, size, cells, blur=0):
    small = Image.fromarray((rng.random((max(2, cells * size[1] // size[0]), cells)) * 255).astype(np.uint8))
    big = small.resize(size, Image.BICUBIC)
    if blur:
        big = big.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(big).astype(np.float32) / 255


def pen(font, size):
    places = [Path(font)] if font else []
    places += [Path(folder) / name for folder in lettering.FOLDERS for name in ("ZenMaruGothic-Bold.ttf", "ZenMaruGothic-Medium.ttf")]
    for place in places:
        if place.exists():
            return ImageFont.truetype(str(place), int(size))
    return ImageFont.load_default(int(size))


class Sheet:
    def __init__(self, draw, rect, x0, x1, y0, y1):
        self.draw, self.rect, self.span = draw, [v * K for v in rect], (x0, x1, y0, y1)

    def at(self, x, y):
        x0, x1, y0, y1 = self.span
        left, top, right, bottom = self.rect
        return left + (x - x0) / (x1 - x0) * (right - left), top + (y1 - y) / (y1 - y0) * (bottom - top)

    def scale(self):
        return (self.rect[2] - self.rect[0]) / (self.span[1] - self.span[0])

    def box(self, x0, x1, y0, y1, fill, radius=0.0, outline=None, width=0.0):
        a, b = self.at(x0, y1), self.at(x1, y0)
        self.draw.rounded_rectangle((*a, *b), radius * self.scale(), fill=fill, outline=outline, width=max(1, int(width * self.scale())) if outline else 0)

    def ring(self, x, y, radius, fill, outline=None, width=0.0):
        c, r = self.at(x, y), radius * self.scale()
        self.draw.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=fill, outline=outline, width=max(1, int(width * self.scale())) if outline else 0)

    def text(self, x, y, words, high, fill, font, anchor="mm"):
        self.draw.text(self.at(x, y), words, font=pen(font, high * self.scale()), fill=fill, anchor=anchor)


def shade(colour, factor):
    return tuple(int(np.clip(c * factor, 0, 255)) for c in colour)


def front_art(draw, font, wide, body, accent, trim, words, seed):
    rng = np.random.default_rng(seed)
    plan = layout(wide)
    s = Sheet(draw, FRONT, -wide / 2, wide / 2, FOOT, HIGH)
    s.box(-wide / 2, wide / 2, FOOT, HIGH, body)
    s.box(-wide / 2, wide / 2, 0.5, 1.0, accent)
    s.box(-wide / 2, wide / 2, 0.985, 1.0, trim)
    s.box(-wide / 2, wide / 2, 0.5, 0.515, trim)
    left = -wide / 2 + 0.06
    s.ring(left + 0.15, 0.76, 0.15, shade(accent, 1.18))
    s.ring(left + 0.15, 0.76, 0.115, trim)
    s.text(left + 0.15, 0.775, words[0], 0.075, accent, font)
    s.text(left + 0.15, 0.7, "のみもの", 0.036, accent, font)
    s.text(left + 0.33, 0.83, words[1], 0.06, trim, font, "lm")
    s.text(left + 0.33, 0.745, words[2], 0.04, trim, font, "lm")
    s.box(left + 0.33, plan["column"][0] - 0.05, 0.655, 0.695, trim, 0.02)
    s.text((left + 0.33 + plan["column"][0] - 0.05) / 2, 0.675, "つめた〜い・あったか〜い", 0.024, accent, font)
    s.box(left, left + 0.2, 0.535, 0.585, (236, 236, 228), 0.004)
    for k in range(3):
        s.box(left + 0.012, left + 0.17 - 0.03 * k, 0.568 - 0.013 * k, 0.573 - 0.013 * k, (70, 72, 76))
    x0, x1 = plan["window"]
    s.box(x0 - 0.028, x1 + 0.028, plan["rails"][-1][2] - 0.02, plan["tiers"][0] + 0.03, (30, 32, 36), 0.012)
    s.box(x0 - 0.02, x1 + 0.02, plan["rails"][-1][2] - 0.012, plan["tiers"][0] + 0.022, (58, 60, 64), 0.008)
    pitch = (x1 - x0) / plan["slots"]
    for row, ((cx0, cx1, cy0, cy1), (_, _, ry0, ry1)) in enumerate(zip(plan["cells"], plan["rails"], strict=True)):
        for k in range(24):
            f = k / 23
            s.box(cx0, cx1, cy0 + (cy1 - cy0) * f, cy0 + (cy1 - cy0) * (f + 0.05), shade((226, 234, 236), 0.72 + 0.3 * f))
        s.box(cx0, cx1, cy0, cy0 + 0.012, (150, 156, 160))
        warm = plan["slots"] - int(rng.integers(3, 6)) if row == 2 else plan["slots"]
        s.box(cx0, cx1, ry0, ry1, (206, 208, 206))
        for k in range(plan["slots"]):
            a, b = cx0 + pitch * k, cx0 + pitch * (k + 1)
            hot = k >= warm
            s.box(a, b, ry1 - 0.02, ry1 - 0.004, (204, 46, 40) if hot else (34, 104, 196))
            s.box(a + 0.008, b - 0.008, ry0 + 0.022, ry1 - 0.022, (244, 244, 236), 0.002)
            s.text((a + b) / 2, (ry0 + ry1) / 2 - 0.001, str(int(rng.choice((110, 130, 140, 150, 160)))), 0.014, (30, 30, 34), font)
            s.box(a + 0.014, b - 0.014, ry0 + 0.005, ry0 + 0.019, (52, 56, 62), 0.003)
            s.box(a + 0.026, b - 0.026, ry0 + 0.009, ry0 + 0.015, (255, 120, 90) if hot else (120, 200, 255), 0.002)
        for k in range(0, plan["slots"], 3):
            hot = k >= warm
            s.text(cx0 + pitch * (k + 1.5), ry1 - 0.012, "あったか〜い" if hot else "つめた〜い", 0.013, (255, 250, 240), font)
    c0, c1 = plan["column"]
    m = plan["middle"]
    s.box(c0, c1, 1.06, 1.75, (176, 178, 176), 0.012, (120, 122, 122), 0.004)
    s.box(c0 + 0.015, c1 - 0.015, 1.63, 1.72, (20, 22, 24), 0.004)
    s.text(m, 1.675, "130", 0.045, (255, 70, 50), font)
    s.box(c0 + 0.015, c1 - 0.015, 1.5, 1.6, (36, 40, 46), 0.008)
    s.ring(m, 1.55, 0.03, None, (110, 190, 240), 0.006)
    s.text(m, 1.55, "IC", 0.026, (200, 230, 250), font)
    x0, x1, y0, y1 = plan["coin"]
    s.box(x0, x1, y0, y1, (60, 62, 66), 0.006)
    s.box(m - 0.004, m + 0.004, y0 + 0.012, y1 - 0.012, (8, 8, 8))
    s.text(m, y1 + 0.02, "硬貨", 0.022, (40, 40, 44), font)
    x0, x1, y0, y1 = plan["bill"]
    s.box(x0, x1, y0, y1, (44, 46, 52), 0.006)
    s.box(x0 + 0.01, x1 - 0.01, y0 + 0.028, y0 + 0.036, (6, 6, 6))
    s.box(x0 + 0.01, x1 - 0.01, y0 + 0.045, y0 + 0.058, (80, 220, 120))
    x0, x1, y0, y1 = plan["lever"]
    s.box(x0, x1, y0, y1, (214, 216, 216), 0.006, (120, 120, 124), 0.004)
    s.text(m, y0 - 0.022, "返却", 0.022, (40, 40, 44), font)
    x0, x1, y0, y1 = plan["cup"]
    s.box(x0 - 0.015, x1 + 0.015, y0 - 0.015, y1 + 0.015, (176, 178, 176), 0.01, (110, 112, 112), 0.004)
    s.box(x0, x1, y0, y1, (10, 10, 12))
    s.ring(m, 0.85, 0.02, (200, 202, 200), (90, 92, 96), 0.005)
    s.box(m - 0.003, m + 0.003, 0.838, 0.862, (40, 40, 44))
    x0, x1, y0, y1 = plan["delivery"]
    s.box(x0 - 0.03, x1 + 0.03, y0 - 0.03, y1 + 0.03, shade(body, 0.8), 0.02)
    s.box(x0 - 0.018, x1 + 0.018, y0 - 0.018, y1 + 0.018, (34, 36, 40), 0.012)
    s.box(x0, x1, y0, y1, (8, 8, 10))
    s.text((x0 + x1) / 2, y1 + 0.007, "取り出し口", 0.02, (200, 202, 204), font, "mb")
    s.box(x1 + 0.06, x1 + 0.2, 0.3, 0.44, (240, 240, 232), 0.004)
    s.box(x1 + 0.06, x1 + 0.2, 0.41, 0.44, (30, 110, 70))
    for k in range(4):
        s.box(x1 + 0.07, x1 + 0.19 - 0.02 * (k % 2), 0.383 - 0.02 * k, 0.39 - 0.02 * k, (80, 84, 88))


def side_art(draw, body, seed):
    s = Sheet(draw, SIDE, -DEEP / 2, DEEP / 2, FOOT, HIGH)
    s.box(-DEEP / 2, DEEP / 2, FOOT, HIGH, body)
    s.box(-DEEP / 2 + 0.05, DEEP / 2 - 0.12, 0.2, 1.76, None, 0.01, shade(body, 0.82), 0.006)
    s.box(-DEEP / 2 + 0.056, DEEP / 2 - 0.114, 0.194, 1.754, None, 0.01, shade(body, 1.1), 0.003)
    s.box(DEEP / 2 - 0.074, DEEP / 2 - 0.066, FOOT, HIGH, shade(body, 0.35))
    for k in range(9):
        y = 0.3 + 0.032 * k
        s.box(-DEEP / 2 + 0.1, -DEEP / 2 + 0.36, y, y + 0.014, shade(body, 0.3), 0.004)
        s.box(-DEEP / 2 + 0.1, -DEEP / 2 + 0.36, y + 0.014, y + 0.02, shade(body, 1.15), 0.002)
    s.box(0.0, 0.2, 1.5, 1.62, (238, 238, 230), 0.004)
    s.box(0.0, 0.2, 1.595, 1.62, (200, 60, 40))
    for k in range(4):
        s.box(0.012, 0.185 - 0.03 * (k % 2), 1.57 - 0.018 * k, 1.576 - 0.018 * k, (90, 92, 96))
    for hinge in (0.4, 1.0, 1.6):
        s.box(DEEP / 2 - 0.066, DEEP / 2 - 0.04, hinge - 0.04, hinge + 0.04, shade(body, 0.7), 0.004)


def label_art(draw, rect, drink):
    paint, liquid, can = drink
    left, top, right, bottom = (v * K for v in rect)
    wide, high = right - left, bottom - top
    if can:
        draw.rectangle((left, top, right, bottom), fill=paint)
        draw.rectangle((left, top, right, top + high * 0.07), fill=(196, 198, 200))
        draw.rectangle((left, bottom - high * 0.05, right, bottom), fill=(176, 178, 180))
        draw.rectangle((left, top + high * 0.34, right, top + high * 0.56), fill=liquid)
        draw.ellipse((left + wide * 0.1, top + high * 0.3, left + wide * 0.42, top + high * 0.62), fill=shade(paint, 0.6))
    else:
        draw.rectangle((left, top, right, bottom), fill=liquid)
        draw.rectangle((left, top, right, top + high * 0.13), fill=shade(paint, 1.1) if sum(paint) > 200 else (236, 236, 232))
        draw.rectangle((left, top + high * 0.13, right, top + high * 0.2), fill=shade(liquid, 1.12))
        draw.rectangle((left, top + high * 0.42, right, top + high * 0.8), fill=paint)
        draw.rectangle((left, top + high * 0.56, right, top + high * 0.63), fill=(244, 244, 238))
        draw.ellipse((left + wide * 0.1, top + high * 0.46, left + wide * 0.4, top + high * 0.76), fill=shade(paint, 1.5))
    for at, gain, size in ((0.22, 1.5, 0.05), (0.72, 0.62, 0.1), (0.97, 0.62, 0.06), (0.0, 0.7, 0.04)):
        x = left + wide * at
        strip = Image.new("RGB", (max(1, int(wide * size)), int(high)), (255, 255, 255) if gain > 1 else (0, 0, 0))
        draw._image.paste(strip, (int(x), int(top)), Image.new("L", strip.size, 70))


def weather(image, rect, seed, floor=0.75, streaks=0.1):
    rng = np.random.default_rng(seed)
    left, top, right, bottom = rect
    wide, high = right - left, bottom - top
    part = np.asarray(image.crop(rect)).astype(np.float32)
    rows = np.linspace(0, 1, high)[:, None]
    dirt = 1 - (1 - floor) * np.clip((rows - 0.78) / 0.22, 0, 1) ** 1.5 * (0.6 + 0.8 * cloud(rng, (wide, high), 9))
    runs = cloud(rng, (wide, 1), 40)[0][None] ** 3 * np.clip(rows * 1.4, 0, 1) * cloud(rng, (wide, high), 5)
    dirt *= 1 - streaks * 2.2 * runs
    dirt *= 0.94 + 0.1 * cloud(rng, (wide, high), 6)
    grey = part.mean(2, keepdims=True)
    part = (part * 0.94 + grey * 0.06) * dirt[..., None] + (1 - dirt[..., None]) * np.array([60, 52, 40]) * 0.5
    image.paste(Image.fromarray(np.clip(part, 0, 255).astype(np.uint8)), (left, top))


def vending(font, body, accent, trim, words, seed, wide):
    big = Image.new("RGB", (SIZE * K, SIZE * K), body)
    draw = ImageDraw.Draw(big)
    front_art(draw, font, wide, body, accent, trim, words, seed)
    side_art(draw, body, seed)
    for rect, drink in zip(LABELS, DRINKS, strict=True):
        label_art(draw, rect, drink)
    left, top, right, bottom = (v * K for v in FLAP)
    for k in range(40):
        f = k / 39
        draw.rectangle((left, top + (bottom - top) * f, right, top + (bottom - top) * (f + 0.03)), fill=shade((70, 76, 84), 0.45 + 0.9 * f))
    draw.polygon([(left + 60, bottom), (left + 180, top), (left + 260, top), (left + 140, bottom)], fill=(104, 112, 122))
    draw.rounded_rectangle((left + 8, top + 8, right - 8, bottom - 8), 12, outline=(26, 28, 32), width=6)
    for rect, colour in ((PAINT, body), (DARK, (34, 36, 40)), (STEEL, (188, 190, 188)), (INNER, (232, 238, 240)), (BLACK, (10, 10, 12)), (LIT, (250, 252, 250))):
        draw.rectangle([v * K for v in rect], fill=colour)
    image = big.resize((SIZE, SIZE), Image.LANCZOS)
    weather(image, FRONT, seed + 1)
    weather(image, SIDE, seed + 2, floor=0.68, streaks=0.16)
    return image


def recycle_art(font, seed=5):
    body, lid = (186, 188, 184), (38, 98, 176)
    big = Image.new("RGB", (512 * K, 512 * K), body)
    draw = ImageDraw.Draw(big)
    for rect, wide in ((BIN_FRONT, BIN_WIDE), (BIN_SIDE, BIN_DEEP)):
        s = Sheet(draw, rect, -wide / 2, wide / 2, 0.0, BIN_HIGH)
        s.box(-wide / 2, wide / 2, 0.0, BIN_HIGH, body)
        s.box(-wide / 2, wide / 2, BIN_LID_AT, BIN_HIGH, lid)
        s.box(-wide / 2, wide / 2, BIN_LID_AT - 0.012, BIN_LID_AT, shade(body, 0.55))
        s.box(-wide / 2, wide / 2, 0.0, 0.035, shade(body, 0.7))
        for k in range(1, 4):
            x = -wide / 2 + wide * k / 4
            s.box(x - 0.004, x + 0.004, 0.05, BIN_LID_AT - 0.04, shade(body, 0.86))
            s.box(x + 0.004, x + 0.007, 0.05, BIN_LID_AT - 0.04, shade(body, 1.08))
    s = Sheet(draw, BIN_FRONT, -BIN_WIDE / 2, BIN_WIDE / 2, 0.0, BIN_HIGH)
    s.box(-0.17, 0.17, 0.3, 0.6, (244, 244, 238), 0.008)
    s.box(-0.17, 0.17, 0.53, 0.6, (30, 120, 76), 0.008)
    s.text(0.0, 0.565, "リサイクルボックス", 0.03, (250, 250, 244), font)
    s.text(0.0, 0.49, "あきかん・ペットボトル", 0.026, (30, 40, 50), font)
    s.text(0.0, 0.45, "専用", 0.03, (200, 40, 36), font)
    s.box(-0.11, -0.05, 0.325, 0.415, (170, 176, 182), 0.006, (60, 64, 70), 0.004)
    s.box(-0.11, -0.05, 0.4, 0.415, (120, 124, 130), 0.004)
    s.box(0.05, 0.1, 0.325, 0.39, (150, 200, 226), 0.012, (50, 80, 110), 0.004)
    s.box(0.063, 0.087, 0.39, 0.42, (150, 200, 226), 0.004, (50, 80, 110), 0.004)
    s.text(0.0, 0.705, "ここに入れてください", 0.02, (236, 240, 248), font)
    for cx in (-0.115, 0.115):
        s.box(cx - 0.075, cx + 0.075, 0.715, 0.865, shade(lid, 0.9))
        s.ring(cx, 0.79, 0.07, shade(lid, 1.25))
    for rect, colour in ((BIN_HOLE, (8, 8, 10)), (BIN_LID, lid), (BIN_BODY, shade(lid, 1.2))):
        draw.rectangle([v * K for v in rect], fill=colour)
    image = big.resize((512, 512), Image.LANCZOS)
    weather(image, BIN_FRONT, seed, floor=0.6, streaks=0.2)
    weather(image, BIN_SIDE, seed + 1, floor=0.6, streaks=0.2)
    return image


def bench_art(seed=9):
    rng = np.random.default_rng(seed)
    out = np.zeros((512, 512, 3), np.float32)
    wood = np.array([112, 98, 82], np.float32)
    for name, colour, bare in (("paint_white", (214, 214, 206), 0.22), ("steel", (150, 146, 132), 0.3)):
        for left, top, right, bottom in ROWS[name]:
            wide, high = right - left, bottom - top
            grain = cloud(rng, (wide, high), 3) * 0.5 + np.asarray(Image.fromarray((rng.random((high, 24)) * 255).astype(np.uint8)).resize((wide, high), Image.BICUBIC)).astype(np.float32) / 510
            lines = np.repeat(rng.random((high, 1)), wide, 1) * 0.5 + grain
            under = wood[None, None] * (0.62 + 0.5 * lines[..., None])
            chips = cloud(rng, (wide, high), 26) * 0.6 + cloud(rng, (wide, high), 90) * 0.4
            rows = abs(np.linspace(-1, 1, high))[:, None]
            cols = abs(np.linspace(-1, 1, wide))[None]
            worn = chips + 0.22 * rows**3 + 0.3 * np.clip(cols - 0.9, 0, 1) * 10 * 0.2 + 0.1 * np.exp(-((cols - 0.3) ** 2) * 30)
            mask = np.clip((worn - (1 - bare)) * 14, 0, 1)[..., None]
            coat = np.array(colour, np.float32)[None, None] * (0.86 + 0.2 * cloud(rng, (wide, high), 7))[..., None]
            coat *= (1 - 0.1 * (np.repeat(rng.random((high, 1)), wide, 1) > 0.86))[..., None]
            strip = coat * (1 - mask) + under * mask
            strip *= (1 - 0.35 * np.clip(rows - 0.86, 0, 1) * 7)[..., None]
            strip *= (1 - 0.3 * np.clip(cols - 0.985, 0, 1) * 60)[..., None]
            out[top:bottom, left:right] = strip
    left, top, right, bottom = FRAME
    wide, high = right - left, bottom - top
    rust = np.clip((cloud(rng, (wide, high), 40) * 0.6 + cloud(rng, (wide, high), 120) * 0.4 - 0.66) * 12, 0, 1)[..., None]
    paint = np.array([74, 80, 78], np.float32) * (0.85 + 0.3 * cloud(rng, (wide, high), 12))[..., None]
    out[top:bottom, left:right] = paint * (1 - rust) + np.array([98, 62, 44], np.float32) * rust
    out[480:512, 0:32] = (150, 150, 146)
    out[480:512, 32:512] = (74, 80, 78)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def pictures(font):
    red = vending(font, (190, 26, 32), (226, 226, 220), (190, 26, 32), ("冷", "おいしい", "いつでも ひえてます"), 21, 1.03)
    white = vending(font, (228, 228, 222), (32, 74, 150), (236, 236, 230), ("茶", "お茶・コーヒー", "ほっと ひといき"), 22, 1.16)
    return {
        "v_vend_red": red, "v_vend_white": white, "v_machine_lit_red": red, "v_machine_lit_white": white,
        "v_recycle": recycle_art(font),
        "v_benchkit": bench_art(),
    }
