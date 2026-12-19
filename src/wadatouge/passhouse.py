from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .grid import ORIGIN
from .landmarks import box, quad
from .mesh import to_track
from .scenery import cylinder, join, tube
from .signs import UP, sheet
from .street import pipe
from .summit import (
    GATE_AT,
    HOUSE,
    MONUMENT,
    OUTLINE,
    STELE_FACES,
    TOILET,
    Place,
    facing,
    frame,
    slab,
    stone,
    world,
)

FRONT, BACK, LEFT, RIGHT = 0.0, 4.6, -2.7, 4.3
EAVE, RIDGE = 2.62, 3.7
SMALL = np.array([(-30, 0), (-31, 30), (-29, 62), (-28, 100), (-25, 124), (-12, 133), (4, 131), (14, 137), (23, 128), (27, 112), (29, 80), (25, 52), (31, 34), (30, 0)]) * 0.0108
BOARD = np.array([(-220, 4), (-214, 22), (-221, 46), (-205, 62), (-150, 60), (-90, 64), (-30, 57), (40, 60), (110, 52), (170, 56), (214, 50), (221, 30), (215, 14), (220, 2), (160, -3), (90, 3), (10, -4), (-80, 2), (-150, -3)]) * 0.0104
FULL = [(0, 1), (1, 1), (1, 0), (0, 0)]


def collect(*parts):
    groups = {}
    for part in parts:
        for name, made in part.items():
            groups.setdefault(name, []).extend(made if isinstance(made, list) else [made])
    return {name: join(made) for name, made in groups.items() if made}


def shifted(spot, x, y, z=0.0):
    other = object.__new__(Place)
    other.foot, other.x, other.y = spot.at(x, y, z), spot.x, spot.y
    return other


def seen(corners, towards, uv=None):
    uv = uv or FULL
    face = quad(corners, uv=uv, double=False)
    return face if face[2][0] @ towards > 0 else quad([corners[k] for k in (1, 0, 3, 2)], uv=uv, double=False)


def monument(road, origin=ORIGIN):
    spot = Place(road, MONUMENT, (STELE_FACES[1], -STELE_FACES[0]), origin)
    out = to_track(np.r_[world(road, np.add(MONUMENT, STELE_FACES)), 0.0][None], origin)[0] - spot.foot
    f = 1 if out @ spot.y > 0 else -1
    turn = np.arctan2(-spot.x[2], spot.x[0])
    rng = np.random.default_rng(4)
    ring = []
    for k, a in enumerate(np.linspace(0, 2 * np.pi, 17)[:-1]):
        size = rng.uniform((0.34, 0.24, 0.3), (0.62, 0.36, 0.5)) * (1.15 if np.sin(a) * f > 0.2 else 0.9)
        ring.append(stone(spot.at(np.cos(a) * 1.16, np.sin(a) * 0.86, rng.uniform(0.04, 0.2)), size, 10 + k, 0.78, 0.07, rng.uniform(0, 3)))
    for k, (x, y, wide) in enumerate(((0.95, 0.86, 0.5), (0.35, 0.92, 0.44), (-0.5, 0.9, 0.4), (-1.0, 0.82, 0.44))):
        ring.append(stone(spot.at(x, f * y, 0.08), (wide, wide * 0.6, wide * 0.75), 40 + k, 0.7, 0.07, 0.6 * k))
    bed = stone(spot.at(0, 0, 0.16), (2.35, 0.74, 1.75), 1, 0.55, 0.035, turn, 12, 24)
    plinth = stone(spot.at(0.02, 0, 0.78), (1.78, 0.62, 0.86), 2, 0.42, 0.06, turn, 14, 26)
    face, rest = slab(spot, OUTLINE, 1.03, 0.2, f)
    return collect({"cobble": ring, "granite": bed, "plinth": [plinth, rest], "stele": face}, small_stone(road, origin))


def small_stone(road, origin=ORIGIN):
    small = Place(road, (2.1, -3.2), (1.0, -0.2), origin)
    way = to_track(np.r_[world(road, (2.4, 2.0)), 0.0][None], origin)[0] - small.foot
    f = 1 if way @ small.y > 0 else -1
    face, rest = slab(small, SMALL, 0.1, 0.36, f)
    rope = []
    for t in np.linspace(0, 2 * np.pi, 33):
        c, s = np.cos(t), np.sin(t)
        rope.append(small.at(0.345 * np.sign(c) * abs(c) ** 0.5, 0.215 * np.sign(s) * abs(s) ** 0.5, 1.02 - 0.05 * c + 0.015 * np.sin(5 * t)))
    tail, end = small.at(0.36, f * 0.12, 1.0), small.at(0.56, f * 0.24, 0.93)
    ropes = [pipe(np.array(rope), 0.042, 10), tube([tail, (tail + end) / 2, end], [0.045, 0.05, 0.03], 10)]
    base = stone(small.at(0, 0, 0.04), (1.25, 0.24, 0.85), 51, 0.5, 0.05, 0.2)
    post = shifted(small, -0.5 * f, -f * 0.3)
    return {"sutra": face, "cobble": [rest, base], "rope": ropes, "wood": post.box(0, 0, -0.4, 0.13, 0.05, 2.0), "sutra_post": post.board(0, f * 0.03, 1.02, 0.12, 0.56, f)}


def lattice(a, b, high, pitch=0.42, rod=0.011):
    long = np.linalg.norm(b - a)
    way = (b - a) / long
    chords = [box((a + b) / 2 + UP * h, way, (long, 0.045, 0.06)) for h in (0.0, high)]
    count = max(int(long / pitch), 1) * 2
    zig = [a + (b - a) * k / count + UP * (high if k % 2 else 0.02) for k in range(count + 1)]
    return [*chords, *(tube([p, q], [rod, rod], 5) for p, q in pairwise(zig))]


def log_table(part, x, y, long, deep=0.75):
    made = {"tea_plank": [part(x, y, 0.67, long, deep, 0.08)], "tea_log": []}
    made["tea_log"] += [part(x + e * long * 0.36, y, 0.0, 0.24, deep * 0.7, 0.67) for e in (-1, 1)]
    for d in (-deep / 2 - 0.36, deep / 2 + 0.36):
        made["tea_plank"].append(part(x, y + d, 0.37, long * 0.96, 0.28, 0.08))
        made["tea_log"] += [part(x + e * long * 0.36, y + d, 0.0, 0.2, 0.24, 0.37) for e in (-1, 1)]
    return made


class Home:
    def __init__(self, road, origin):
        corners = np.asarray(HOUSE, float)
        self.place = Place(road, corners.mean(0), corners[0] - corners[1], origin)
        way = to_track(np.r_[world(road, (5.0, 0.0)), 0.0][None], origin)[0] - self.place.foot
        self.f = 1 if way @ self.place.y > 0 else -1

    def part(self, x, y, z, wide, deep, high, slope=0.0):
        return self.place.box(x, -self.f * y, z, wide, deep, high, -self.f * slope)

    def spot(self, x, y, z):
        return self.place.at(x, -self.f * y, z)

    def front(self, x, y, z, wide, high, side=1):
        return self.place.board(x, -self.f * y, z, wide, high, self.f * side)

    def end(self, y0, y1, z0, z1, x, sign):
        return seen([self.spot(x, y, z) for y, z in ((y0, z0), (y1, z0), (y1, z1), (y0, z1))], self.place.x * sign)


def shop(home):
    part, spot = home.part, home.spot
    middle, wide, deep, ridge = (LEFT + RIGHT) / 2, RIGHT - LEFT, BACK - FRONT, (FRONT + BACK) / 2
    made = {"bluewall": [part(middle, ridge, 0.12, wide, deep, EAVE - 0.12), part(middle, FRONT - 0.14, 2.16, wide + 0.1, 0.34, 0.44)]}
    made["bluewall"] += [part(x, FRONT - 0.03, 0.95, 0.1, 0.1, 1.25) for x in (LEFT + 0.06, -0.95, 0.8, 2.55, RIGHT - 0.06)]
    for k, name in enumerate("abcd"):
        made[f"tea_bay_{name}"] = [home.front(LEFT + 0.88 + 1.75 * k, FRONT - 0.015, 0.98, 1.62, 1.18)]
    made["tea_plank"] = [part(middle, FRONT - 0.22, 0.92, wide - 0.1, 0.42, 0.05)]
    rng = np.random.default_rng(5)
    for k, x in enumerate(np.linspace(LEFT + 0.5, RIGHT - 0.6, 18)):
        size = rng.uniform((0.06, 0.06, 0.1), (0.2, 0.14, 0.24))
        made.setdefault(("v_red", "v_cream", "paint_green", "paint_blue")[k * 7 % 4], []).append(part(x, FRONT - 0.18 - rng.uniform(0, 0.1), 0.97, *size))
    made["tea_gable"] = [quad([spot(x, y, z) for y, z in ((FRONT, EAVE), (BACK, EAVE), (ridge, RIDGE), (ridge, RIDGE))], uv=[(0, 1), (1, 1), (0.5, 0.3), (0.5, 0.3)]) for x in (RIGHT, LEFT)]
    run = (RIDGE - EAVE) / (ridge - FRONT)
    level, span = (EAVE + RIDGE) / 2 - 0.2 * run + 0.05, ridge - FRONT + 0.45
    made["redroof"] = [part(middle, FRONT - 0.2 + (ridge - FRONT) / 2, level, wide + 1.0, span, 0.05, run), part(middle, BACK + 0.2 - (BACK - ridge) / 2, level, wide + 1.0, span, 0.05, -run)]
    made["v_redbox"] = []
    for x in (RIGHT + 0.5, LEFT - 0.5):
        for y in (FRONT - 0.42, BACK + 0.42):
            low, top = spot(x, y, EAVE - 0.42 * run), spot(x, ridge, RIDGE)
            made["v_redbox"].append(box((low + top) / 2 - UP * 0.07, top - low, (np.linalg.norm(top - low), 0.16, 0.04)))
    made["bluewall"] += [part(RIGHT + 0.14, 1.2, 2.14, 0.34, 2.0, 0.44), part(RIGHT + 0.14, 3.85, 2.14, 0.34, 1.35, 0.44)]
    made["tea_shutter"] = [home.end(0.25, 2.15, 0.98, 2.16, RIGHT + 0.02, 1), home.end(3.2, 4.5, 1.12, 2.16, RIGHT + 0.02, 1)]
    made["tea_door"] = [home.end(2.3, 3.08, 0.14, 2.1, RIGHT + 0.03, 1)]
    made["tea_notes"] = [home.end(0.1, 2.0, 0.6, 0.95, RIGHT + 0.06, 1)]
    made["tea_log"] = [part(RIGHT + 0.35, 1.1, 0.36, 0.3, 2.0, 0.06), part(RIGHT + 0.35, 0.3, 0.0, 0.24, 0.16, 0.36), part(RIGHT + 0.35, 1.9, 0.0, 0.24, 0.16, 0.36)]
    made["tea_side"] = [home.end(0.5, 4.5, 0.3, 2.55, LEFT - 0.02, -1)]
    made["tea_tarp"] = [home.end(0.02, 0.45, 0.2, 2.55, LEFT - 0.03, -1)]
    made["concrete"] = [part(0, 0.0, -0.5, 9.6, 9.8, 0.54), part(middle, ridge, 0, wide + 0.06, deep + 0.06, 0.24)]
    return made


def porches(home):
    part, spot = home.part, home.spot
    made = {"tea_log": [], "roofing": []}
    for x, wall, last, feet in ((RIGHT + 1.35, RIGHT, 5.0, (0.1, 4.5)), (LEFT - 1.5, LEFT, 3.6, (0.0, 3.2))):
        made["tea_log"] += [tube([spot(x, y, -0.3), spot(x, y, 2.3)], [0.085, 0.07], 10) for y in feet]
        made["tea_log"].append(tube([spot(x, -0.5, 2.34), spot(x, last, 2.34)], [0.085, 0.075], 10))
        centre = (x + wall) / 2 + 0.1 * np.sign(x - wall)
        made["tea_log"] += [part(centre, y, 2.46, 1.6, 0.06, 0.06) for y in np.linspace(0.0, last - 0.4, 4)]
        made["roofing"].append(part(centre, (last - 0.5) / 2, 2.53, 1.85, last + 0.5, 0.04))
    made["tea_tarp"] = [quad([spot(LEFT - 1.46, y, z) for y, z in ((2.2, 0.2), (3.3, 0.0), (3.4, 2.3), (1.6, 2.3))])]
    edge = LEFT - 1.5
    made["tea_warn"] = [home.front(edge, -0.11, 1.0, 0.5, 0.78)]
    made["whiteboard"] = [home.front(edge - 0.95, -0.11, 1.05, 0.5, 0.38)]
    made["steel"] = [part(edge - 0.95, -0.06, -0.2, 0.04, 0.03, 1.3)]
    made["wire"] = [part(edge - 0.95, -0.09, 1.02, 0.56, 0.02, 0.44)]
    return made


def canopy(home):
    part, spot = home.part, home.spot
    iron = [part(x, y, -0.2, 0.11, 0.11, 2.5 + (y + 4.7) * 0.1) for x in (-4.6, 0.0, 4.6) for y in (-4.6, -0.6)]
    for y in (-4.6, -2.6, -0.6):
        level = 2.16 + (y + 4.7) * 0.1
        iron += lattice(spot(-4.95, y, level), spot(4.95, y, level), 0.3)
    iron += [part(x, -2.5, 2.52, 0.06, 5.2, 0.1, 0.1) for x in np.linspace(-4.9, 4.9, 9)]
    face, rest = slab(shifted(home.place, -1.6, home.f * 4.75), BOARD, 1.94, 0.07, home.f)
    flags, poles = [], []
    for x in (-5.1, 5.0):
        flags += [home.front(x + 0.33, -5.1 - 0.012 * d, 0.72, 0.6, 1.8, d) for d in (1, -1)]
        poles += [tube([spot(x, -5.1, 0), spot(x, -5.1, 2.66)], [0.018, 0.014], 8), part(x + 0.33, -5.1, 2.54, 0.7, 0.015, 0.015)]
    return {"tea_iron": iron, "tea_sheet": [part(0, -2.45, 2.66, 10.2, 5.5, 0.025, 0.1)], "roofing": [part(0, -5.22, 2.36, 10.3, 0.06, 0.07)], "teasign": [face], "way_wood": [rest], "nobori": flags, "paint_white": poles}


def teahouse(road, origin=ORIGIN):
    home = Home(road, origin)
    tables = [log_table(home.part, x, -2.5, 1.9) for x in (-3.5, -1.1, 1.5)]
    tables += [log_table(home.part, 3.8, -2.4, 1.7, 0.7), log_table(home.part, -2.9, -6.9, 3.4, 0.85), log_table(home.part, 1.2, -6.9, 3.0, 0.8)]
    return collect(shop(home), porches(home), canopy(home), *tables)


def curved(centre, out, radius, half, low, high, count=8):
    a = np.linspace(-half, half, count + 1)
    ring = np.sin(a)[:, None] * np.cross(UP, out) + np.cos(a)[:, None] * out
    p = np.concatenate([centre + ring * radius + UP * z for z in (low, high)])
    u = np.linspace(0, 1, count + 1)
    k, n = np.arange(count), count + 1
    t = np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]])
    return p, np.concatenate([np.c_[u, np.ones(n)], np.c_[u, np.zeros(n)]]), np.tile(ring, (2, 1)), t


def toilet(road, origin=ORIGIN):
    spot, f = facing(road, TOILET, origin)
    out = spot.y * f
    hand = float(np.sign(np.cross(UP, out) @ spot.x))
    radius = 1.06
    made = {"bark": [], "barkpatch": [], "v_base": [], "v_tin_brown": [], "concrete": [spot.box(0, 0, -0.5, 4.1, 2.6, 0.6), spot.box(0, f * 1.35, -0.4, 3.6, 0.5, 0.56)]}
    for x, high in ((-0.92 * hand, 2.5), (0.92 * hand, 2.44)):
        made["bark"].append(cylinder(spot.at(x, 0, 0.1), radius, high - 0.1, out, 1.0))
        made["v_base"].append(tube([spot.at(x, 0, high - 0.01), spot.at(x, 0, high + 0.004), spot.at(x, 0, high + 0.005)], [radius + 0.01, radius + 0.01, 0.01], 28))
        made["barkpatch"].append(curved(spot.at(x, 0), out, radius + 0.012, 0.44, 2.07, 2.4))
        made["v_tin_brown"] += [spot.box(x + e * 0.41, f * (radius - 0.06), 0.12, 0.06, 0.2, 1.92) for e in (-1, 1)]
        made["v_tin_brown"].append(spot.box(x, f * (radius - 0.06), 1.98, 0.88, 0.2, 0.07))
    made["wcdoor_a"] = [spot.board(-0.92 * hand, f * (radius + 0.015), 0.16, 0.76, 1.82, f)]
    made["wcdoor_b"] = [spot.board(0.92 * hand, f * (radius + 0.015), 0.14, 0.76, 1.84, f)]
    basin = spot.at(0, f * 1.12)
    made["wc_stump"] = [tube([basin, basin + UP * 0.74], [0.24, 0.22], 14)]
    made["cobble"] = [tube([basin + UP * 0.74, basin + UP * 0.8, basin + UP * 0.801, basin + UP * 0.72], [0.22, 0.2, 0.16, 0.02], 14), stone(spot.at(-0.1, f * 1.9, 0.02), (0.6, 0.12, 0.4), 60, 0.6, 0.05)]
    made["paint_white"] = [pipe(np.array([basin + UP * 0.95 - out * 0.02, basin + UP * 2.5 - out * 0.1, basin + UP * 2.58 - out * 0.5]), 0.017, 8), spot.box(0.1, f * 1.2, 0.8, 0.09, 0.07, 0.12)]
    made["wood"] = [box(basin + UP * 1.2 + out * 0.02, spot.x, (0.46, 0.04, 0.04))]
    made["wc_water"] = [spot.board(0, f * 1.16, 0.96, 0.22, 0.24, f)]
    pole, far = spot.at(-2.25 * hand, f * 1.3), spot.at(-4.6 * hand, f * 0.9, 1.05)
    made["steel"] = [tube([pole - UP * 0.4, pole + UP * 1.45], [0.045, 0.045], 10)]
    t = np.linspace(0, 1, 25)[:, None]
    rods = [tube([p, q], [0.012, 0.012], 6) for p, q in pairwise((pole + UP * 1.4) * (1 - t) + far * t - UP * 0.5 * t * (1 - t))]
    made["paint_yellow"], made["wire"] = rods[::2], [*rods[1::2], tube([far - UP * 1.4, far + UP * 0.05], [0.03, 0.03], 7)]
    return collect(made)


STAIR_FOOT, STAIR_TURN, STAIR_LONG, STAIR_RISE = (-3.0, 15.0), 30.0, 24.0, 10.2


def climb():
    t = np.linspace(0.0, STAIR_LONG, 60)
    turn = np.radians(STAIR_TURN)
    return np.c_[STAIR_FOOT[0] + t * np.sin(turn), STAIR_FOOT[1] + t * np.cos(turn), t / STAIR_LONG * STAIR_RISE]


def open_ground(road):
    return world(road, np.array([(-9, -3.6), (6, -4.6), (16, -6.0), (42, -3.0), (42, 24), (12, 19), (-3, 13), (-9, 6)]))


def stairs_clear(road):
    way, side = climb()[:, :2], np.array([1.5, 0.0])
    return world(road, np.vstack([way + side, way[::-1] - side]))


def ascent(road, dem):
    path = climb()
    if dem is None:
        return path[:, :2], frame(road)[3] + path[:, 2]
    t = np.linspace(0, 1, 240)
    way = path[0, :2] * (1 - t[:, None]) + path[-1, :2] * t[:, None]
    spots = world(road, way)
    ground = dem.sample(spots[:, 0], spots[:, 1])
    ground = np.where(np.isfinite(ground), ground, frame(road)[3])
    ground = gaussian_filter1d(np.maximum.accumulate(ground), 14, mode="nearest")
    return way, np.maximum.accumulate(ground) + np.linspace(0, 0.02, len(t))


def trail(road, origin=ORIGIN, dem=None, rise=0.18, wide=1.5):
    way, ground = ascent(road, dem)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
    tops = np.arange(ground[0] + rise, ground[-1], rise)
    front = np.interp(tops - rise, ground, along)
    ahead = way[-1] - way[0]
    wood = []
    for k, (top, start) in enumerate(zip(tops, front)):
        deep = (front[k + 1] - start if k + 1 < len(front) else 0.45) + 0.04
        x, y = (np.interp(start, along, way[:, i]) for i in (0, 1))
        place = Place(road, (x, y), (ahead[1], -ahead[0]), origin, top)
        wood.append(place.box(0, deep / 2, -0.045, wide, deep, 0.045))
        wood.append(place.box(0, 0.02, -rise - 0.03, wide - 0.06, 0.03, rise))
        wood += [place.box(e * (wide / 2 - 0.05), deep / 2, -0.75, 0.09, deep, 0.71) for e in (-1, 1)]
    return {"stairwood": join(wood)}


def stand(road, at, look, origin):
    level = frame(road)[3]
    foot, tip = to_track(np.c_[world(road, [at, np.add(at, look)]), [level, level]], origin)
    way = (tip - foot) / np.linalg.norm(tip - foot)
    return foot, way, np.cross(UP, way)


def fingerpost(road, at, look, arms, plate, origin):
    foot, way, right = stand(road, at, look, origin)
    made = {"way_wood": [tube([foot + UP * 0.1, foot + UP * 1.98, foot + UP * 2.02, foot + UP * 2.03], [0.1, 0.1, 0.085, 0.01], 18)], "concrete": [tube([foot - UP * 0.5, foot + UP * 0.12], [0.103, 0.103], 14)]}
    made[plate] = [sheet(foot - right * 0.055 + way * 0.104, foot + right * 0.055 + way * 0.104, 0.45, 0.88, way)]
    made["whiteboard"] = [sheet(foot - right * 0.06 + way * 0.101, foot + right * 0.06 + way * 0.101, 1.86, 1.95, way)]
    made["steel"] = []
    for name, sign, low, turn in arms:
        along = right * sign * np.cos(turn) + way * np.sin(turn)
        normal = np.cross(along, UP)
        normal = normal if normal @ way > 0 else -normal
        a, b = (foot + along * x + normal * 0.135 for x in (0.12, 0.86))
        if np.cross(UP, normal) @ (b - a) < 0:
            a, b = b, a
        made[name] = [sheet(a, b, low + 0.02, low + 0.26, normal)]
        made["way_wood"].append(box(foot + along * 0.4 + normal * 0.11 + UP * low, along, (1.02, 0.28, 0.045)))
        made["steel"] += [box(foot + along * 0.02 + normal * 0.135 + UP * (low + z), along, (0.035, 0.035, 0.02)) for z in (0.06, 0.18)]
    return collect(made)


def big_board(road, at, look, name, wide, high, low, origin, post="wood", cap=None, thick=0.1):
    foot, way, right = stand(road, at, look, origin)
    a, b = foot - right * wide / 2, foot + right * wide / 2
    made = {name: sheet(a + way * 0.06, b + way * 0.06, low, low + high, way), post: [box(foot + right * x - UP * 0.5 - way * 0.03, right, (thick, low + high + 0.5, thick)) for x in (-wide * 0.42, wide * 0.42)]}
    made["whiteboard"] = box(foot + UP * low + way * 0.035, right, (wide, high, 0.04))
    if cap:
        made[cap] = box(foot + UP * (low + high) + way * 0.03, right, (wide + 0.04, 0.05, 0.12))
    return collect(made)


def natural_park(road, at, look, origin):
    foot, way, right = stand(road, at, look, origin)
    wide, low, high = 2.2, 1.15, 1.15
    logs = [tube([foot + right * x - UP * 0.5, foot + right * x + UP * 2.45], [0.12, 0.1], 10) for x in (-wide / 2 - 0.12, wide / 2 + 0.12)]
    logs += [box(foot + UP * (z - r), right, (wide + 0.6, r * 2, r * 2)) for z, r in ((low + high + 0.1, 0.07), (low - 0.1, 0.09))]
    grey = [box(foot + right * x - way * 0.15 - UP * 0.4, right, (0.07, 2.0, 0.07)) for x in (-wide / 2 - 0.3, wide / 2 + 0.3)] + [box(foot + UP * 0.45, right, (wide + 0.1, 0.14, 0.05))]
    roof = []
    for e in (1, -1):
        eave, top = foot + way * e * 0.38 + UP * (low + high + 0.18), foot + UP * (low + high + 0.32)
        roof.append(quad([eave - right * 1.5, eave + right * 1.5, top + right * 1.5, top - right * 1.5], uv=[(0, 0.3), (1, 0.3), (1, 0), (0, 0)]))
    return collect({"natpark": sheet(foot - right * wide / 2 + way * 0.04, foot + right * wide / 2 + way * 0.04, low, low + high, way), "tea_log": logs, "wood": grey, "v_tin_brown": roof})


def hiking_map(road, origin=ORIGIN):
    foot, way, right = stand(road, (-4.0, -2.75), (0.1, 1.0), origin)
    wide, low, high = 2.35, 0.82, 1.36
    posts = [tube([foot + right * x + UP * z for z in (-0.5, 2.3, 2.34, 2.341)], [0.125, 0.125, 0.11, 0.01], 18) for x in (-0.82, 0.82)]
    slats = [box(foot + UP * (low + high / 6 * k) + way * 0.13, right, (wide, high / 6 - 0.008, 0.06)) for k in range(6)]
    corner = foot - right * 1.04
    return collect({
        "way_wood": [*posts, *slats],
        "wood": box(foot + UP * low + way * 0.12, right, (wide - 0.02, high - 0.01, 0.04)),
        "kantomap": sheet(foot - right * 0.96 + way * 0.172, foot + right * 0.96 + way * 0.172, low + 0.15, low + 1.2, way),
        "trailrun": sheet(corner - right * 0.2 + way * 0.185, corner + right * 0.2 + way * 0.185, low + 0.02, low + 0.6, way),
        "way_ministry": sheet(foot + right * 0.76 + way * 0.128, foot + right * 0.88 + way * 0.128, 0.22, 0.66, way),
        "whiteboard": sheet(foot + right * 0.75 + way * 0.127, foot + right * 0.89 + way * 0.127, 0.7, 0.78, way),
    })


def surroundings(road, origin=ORIGIN):
    foot, way, right = stand(road, (-9.9, 13.2), (0.75, -0.9), origin)
    tip = foot + UP * 1.95 + way * 0.05
    corners = [tip + right * a * 0.36 + UP * b * 0.36 for a, b in ((0, -1), (1, 0), (0, 1), (-1, 0))]
    uv = [(0.5, 1), (1, 0.5), (0.5, 0), (0, 0.5)]
    mark = {"rindo": quad(corners, uv=uv, double=False), "steel": [tube([foot - UP * 0.4, foot + UP * 2.3], [0.03, 0.03], 8), box(foot + UP * 1.28, right, (0.5, 0.14, 0.02))]}
    i = int(np.argmin(abs(road.s + GATE_AT)))
    way = road.centre[i + 8] - road.centre[i]
    way = way / np.hypot(*way)
    across, cones = np.array([-way[1], way[0]]), []
    feet = to_track(np.c_[[road.centre[i] + way * 0.9 + across * x for x in (-2.3, 2.3)], [road.heights[i].mean()] * 2], origin)
    for p in feet:
        cones += [box(p, [1, 0, 0], (0.38, 0.035, 0.38)), tube([p + UP * 0.03, p + UP * 0.7], [0.135, 0.025], 14)]
    cuts = np.linspace(0, 1, 13)[:, None]
    bar = feet[0] * (1 - cuts) + feet[1] * cuts + UP * 0.66
    rods = [tube([p, q], [0.02, 0.02], 7) for p, q in pairwise(bar)]
    return collect(
        {"cone_red": cones, "paint_yellow": rods[::2], "wire": rods[1::2]},
        hiking_map(road, origin),
        fingerpost(road, (-4.3, 13.3), (0.25, -1.0), (("way_jinba", 1, 1.62, 0.35), ("way_traverse", -1, 1.3, 0.25)), "way_wada", origin),
        big_board(road, (16.4, 0.5), (-0.2, -1.0), "parkfee", 2.0, 1.0, 0.95, origin, "wood", "v_eaves"),
        natural_park(road, (31.2, 17.0), (-0.75, -1.0), origin),
        big_board(road, (15.0, 18.0), (0.3, -1.0), "lotboard", 2.2, 1.05, 0.8, origin, "steel", None, 0.06),
        mark,
    )


PARTS = {"teahouse": teahouse, "monument": monument, "toilet": toilet, "trail": trail, "surroundings": surroundings}
