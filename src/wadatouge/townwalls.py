from itertools import pairwise

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, minimum_filter1d

from .landmarks import box
from .mesh import dense_edge, to_track
from .scenery import join
from .solids import METRES, beam, facing, loft
from .street import TILE, corner_section, pipe, turned
from .village import (
    ALLEY_WALL,
    COBBLE,
    EAST,
    EAST_END,
    HEDGE_BANK,
    HEDGE_WEST,
    STAIRS,
    UP,
    Ground,
    beside,
    collect,
    ramp_line,
    stair_steps,
    world,
)

SIZE = 1024
PLANTER = ("right", 44.7, 59.3, 0.45)
RAMP_WALL, RAMP_CURB = (-0.95, 1.2, 9.0), (1.2, 1.5, 6.6)
LANE_WALL = ((41.37, 59.35), (40.8, 57.6), (40.25, 55.6), (39.3, 53.1), (38.25, 50.5), (37.35, 48.0), (36.45, 45.5), (35.6, 43.0), (34.9, 40.8), (33.6, 38.3))
CORNER_CLEAR = 1.2
FENCE_FROM = 4.5
BOARDS_HIGH, FENCE_GAP, FENCE_ROOF = 0.92, 0.2, (0.72, 0.17)


def load(path, size=SIZE):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)


def blotch(seed, scale, size=SIZE):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((size, size)), scale, mode="wrap")
    return f / f.std()


def toned(a, grey, tint, gain=1.0):
    light = a.mean(2, keepdims=True)
    return (a * (1 - grey) + light * grey) * np.asarray(tint, float) * gain


def mossy(a, seed, amount, colour=(74, 88, 52)):
    k = np.clip(blotch(seed, 60) * 0.6 + blotch(seed + 1, 9) * 0.4 + 0.1, 0, 1)[..., None] * amount
    dark = np.clip(1.25 - a.mean(2, keepdims=True) / 110, 0.3, 1)
    return a * (1 - k * dark) + np.asarray(colour, float) * k * dark


def pictures(folder):
    rubble = mossy(toned(load(folder / "rock_wall_10" / "Diffuse.jpg"), 0.72, (0.98, 1.0, 0.97), 1.12), 801, 0.5)
    black = toned(load(folder / "black_painted_planks" / "Diffuse.jpg"), 0.3, (1.0, 0.9, 0.8), 1.5) + np.array([14, 11, 9])
    red = toned(load(folder / "weathered_planks" / "Diffuse.jpg"), 0.2, (1.08, 0.68, 0.58), 0.95)
    coping = mossy(toned(load(folder / "concrete_wall_006" / "Diffuse.jpg"), 0.8, (1.0, 1.0, 0.97), 1.15), 805, 0.35)
    gutter = np.full((16, 16, 3), (96, 88, 80), float)
    made = {"v_wrubble": rubble, "v_wblack": black, "v_wredwood": red, "v_wcoping": coping, "v_wgutter": gutter}
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in made.items()}


def spaced(line, step=0.5):
    q = dense_edge(np.asarray(line, float), step)
    return q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 1e-4]]


def lifted(ground, flat, z):
    return to_track(np.c_[world(flat), z], ground.origin)


def mitred(flat):
    step = np.diff(flat, axis=0)
    step /= np.hypot(*step.T)[:, None]
    left = np.c_[-step[:, 1], step[:, 0]]
    before, after = np.vstack([left[:1], left]), np.vstack([left, left[-1:]])
    out = before + after
    out /= np.hypot(*out.T)[:, None]
    return out / np.maximum((out * after).sum(1), 0.6)[:, None]


def retaining(ground, line, name, free=0.0, least=0.4, thick=0.45, batter=0.12, rough=0.03, seed=0, reach=(1.0, 1.4, 1.9), cover=0.9, smooth=8, even=False, hold=0, corner=None):
    q = spaced(line)
    left = mitred(q)
    probe = [np.mean(ground.level(q + left * e * 1.5)) for e in (1, -1)]
    back = left if probe[0] > probe[1] else -left
    foot = gaussian_filter1d(ground.level(q - back * 0.15), 2, mode="nearest")
    terrace = np.max([ground.level(q + back * r) for r in reach], axis=0)
    terrace[:hold] = terrace[hold]
    shelf = np.full(len(q), np.median(terrace)) if even else gaussian_filter1d(terrace, smooth, mode="nearest")
    top = np.maximum(shelf + free, foot + least)
    low = minimum_filter1d(np.minimum.reduce([foot, ground.level(q - back * 0.15), ground.level(q + back * 0.25)]), 5, mode="nearest") - cover
    if corner is not None:
        top[0] = corner[1][1]
    rows = max(2, int(np.ceil((top - foot).max() / 0.45))) + 2
    rng = np.random.default_rng(seed)
    profile = []
    for f in np.linspace(0, 1, rows):
        z = low + (top - low) * f
        shift = batter * (z - foot)[:, None] * back
        bump = rng.normal(0, rough, len(q)) if 0 < f < 1 else np.zeros(len(q))
        bump[[0, -1]] = 0
        profile.append(lifted(ground, q + shift + back * bump[:, None], z + (rng.normal(0, rough * 0.6, len(q)) if f == 1 else 0)))
    if corner is not None:
        a, b, _ = corner
        for ring in profile:
            level = ring[0, 1]
            ring[0] = a + (b - a) * max((max(level, foot[0]) - a[1]) / (b[1] - a[1]), 0.0)
            ring[0, 1] = level
        profile[-1][0] = b
    crest = profile[-1]
    inner = q + batter * (top - foot)[:, None] * back + back * thick
    profile += [lifted(ground, inner, top), lifted(ground, inner, low)]
    if corner is not None:
        for ring in profile[-2:]:
            ring[0, [0, 2]] = corner[2][[0, 2]]
        profile[-2][0] = corner[2]
        away = np.hypot(*(q - q[0]).T)
        profile = [ring[(away == 0) | (away > CORNER_CLEAR)] for ring in profile]
    centre = lifted(ground, q + batter * (top - foot)[:, None] * back + back * thick / 2, top)
    across = np.c_[back[:, 0], np.zeros(len(q)), -back[:, 1]]
    return {name: loft(np.stack(profile, 1))}, {"line": centre, "back": across, "crest": crest, "flat": q, "top": top}


def stations(path, step):
    flat = path * [1, 0, 1]
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))]
    count = max(1, int(np.rint(run[-1] / step)))
    at = np.linspace(0, run[-1], count + 1)
    return np.stack([np.interp(at, run, path[:, k]) for k in range(3)], 1), at


def directions(path):
    way = np.gradient(path * [1, 0, 1], axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    return way, np.cross(way, UP)


def board_fence(path, front, name, high, bay=1.8, roof=None, cap="v_wredwood", rails=(0.18, 0.78), gap=0.0, bends=()):
    path = np.asarray(path, float)
    cuts = [0, *bends, len(path) - 1]
    legs = [path[a : b + 1] for a, b in pairwise(cuts)]

    def along(step):
        rows = [stations(leg, step)[0] for leg in legs]
        points = np.concatenate([rows[0], *[row[1:] for row in rows[1:]]])
        way, side = directions(points)
        flat = mitred(points[:, [0, 2]])
        flat *= np.where((flat * side[:, [0, 2]]).sum(1) > 0, 1, -1)[:, None]
        return points, way, np.c_[flat[:, 0], np.zeros(len(flat)), flat[:, 1]]

    posts, way, side = along(bay)
    turn = 1 if side[0] @ front > 0 else -1
    side = side * turn
    made = {}
    collect(made, name, loft(np.stack([posts + side * e + UP * h for e, h in ((0.0, 0.02), (0.025, 0.02), (0.025, high), (0.0, high))], 1)))
    collect(made, name, join([box(p - UP * 0.05, w, (0.1, high + gap + 0.12, 0.1)) for p, w in zip(posts, way, strict=True)]))
    for f in rails:
        collect(made, name, beam(posts + side * 0.045, side, 0.04, 0.07, lift=high * f))
    if roof:
        wide, rise = roof
        collect(made, name, beam(posts + side * 0.012, side, 0.09, 0.06, lift=high))
        slats, ways, leans = along(0.22)
        collect(made, name, join([box(p + e * 0.035, w, (0.035, high, 0.03)) for p, w, e in zip(slats, ways, leans * turn, strict=True)]))
        high += gap
        ridge = posts + side * 0.012 + UP * (high + rise)
        eaves = [posts + side * (0.012 + e * wide / 2) + UP * high for e in (-1, 1)]
        collect(made, cap, loft(np.stack([eaves[0], ridge, eaves[1], eaves[1] - UP * 0.03, ridge - UP * 0.035, eaves[0] - UP * 0.03], 1)))
    else:
        collect(made, name, beam(posts + side * 0.012, side, 0.15, 0.04, lift=high))
    return {k: join(v) for k, v in made.items()}


def pipe_fence(path, high=0.8, bay=1.9, name="paint_white"):
    posts, _ = stations(np.asarray(path, float), bay)
    way, _ = directions(posts)
    made = [box(p - UP * 0.05, w, (0.06, high + 0.05, 0.06)) for p, w in zip(posts, way, strict=True)]
    made += [pipe(posts + UP * high * f, 0.021, 6) for f in (0.34, 0.66, 0.98)]
    return {name: join(made)}


def kerb_board(top, name="v_wcoping", high=0.22, wide=0.09, inset=0.3):
    return {name: beam(top["line"] + top["back"] * inset, top["back"], wide, high)}


def band(top, name="v_wcoping", high=0.09, wide=0.52):
    return {name: beam(top["line"] - UP * 0.01, top["back"], wide, high)}


def raised(top, lift):
    return {**top, "line": top["line"] + UP * lift}


def lane_part():
    near = STAIRS["house"]["left"]
    return np.array([*[p for p in COBBLE if p[0] < near[0][0] - 0.3], *near])


def road_part():
    far = STAIRS["house"]["right"]
    return np.array([*far[::-1], *[p for p in COBBLE if p[0] > far[0][0] + 0.3]])


def bank_line(road):
    front, slope = beside(road, *HEDGE_BANK, turn=(2.4, 0.0)), ramp_line(*RAMP_WALL)[0]
    a, along = front[-2], front[-1] - front[-2]
    b, down = slope[0], slope[0] - slope[1]
    f, _ = np.linalg.solve(np.stack([along, -down], 1), b - a)
    corner = a + along * f
    ahead = (front - corner) @ along < -0.05
    return np.array([*front[ahead], corner, *slope])


def plastered(top, skin="v_whitewall", high=0.92, wide=0.16):
    return [{skin: beam(top["line"], top["back"], wide, high)}, {"v_wcoping": beam(top["line"] + UP * high, top["back"], wide + 0.06, 0.05)}]


def flight(ground, name):
    spec = STAIRS[name]
    parts, posts = {}, []
    treads = stair_steps(spec, 0.12)
    for k, (near, far, low, high) in enumerate(treads):
        p = [lifted(ground, near, np.full(2, z)) for z in (low - (0.5 if k == 0 else 0.02), high)]
        top = lifted(ground, far, np.full(2, high))
        rise = top.mean(0) - p[1].mean(0)
        run, long = np.linalg.norm(p[0][1] - p[0][0]) / 2, np.linalg.norm(rise) / 2
        tall = (p[1][0] - p[0][0])[1] / 2
        collect(parts, spec["skin"], facing([p[0][0], p[0][1], p[1][1], p[1][0]], -rise, [(0, 0), (run, 0), (run, tall), (0, tall)]))
        collect(parts, spec["skin"], facing([p[1][0], p[1][1], top[1], top[0]], UP, [(0, 0), (run, 0), (run, long), (0, long)]))
        posts.append((p[1] + top) / 2)
    side = 0 if spec["rail"] == "left" else 1
    line = np.array([p[side] + (p[1 - side] - p[side]) * 0.09 for p in posts])
    rail = [pipe(line + UP * 0.82, 0.02, 8)] + [pipe(np.array([line[k] - UP * 0.05, line[k] + UP * 0.82]), 0.018, 6) for k in sorted(set(np.linspace(0, len(line) - 1, 4).round().astype(int)))]
    return [{k: join(v) for k, v in parts.items()}, {"steel_old": join(rail)}]


def lane_corner(road, rows, origin):
    for row in rows:
        if row["kind"] == "wall" and row["style"] == "v_boulder" and turned(row) is not None:
            return corner_section(road, row, rows, origin)
    return None


def gather(road, dem, origin, rows=()):
    g = Ground(road, dem, origin)
    made = []
    part, top = retaining(g, beside(road, *PLANTER, turn=(1.6, 1.6)), "v_wrubble", free=0.0, least=0.55, seed=2)
    made += [part, kerb_board(top)]
    for line, first, turn in ((lane_part(), FENCE_FROM, STAIRS["house"]["left"][0]), (road_part(), 0.0, STAIRS["house"]["right"][0])):
        part, top = retaining(g, line, "v_wrubble", free=0.0, least=0.8, thick=0.5, batter=0.08, rough=0.03, seed=3)
        made += [part, band(top)]
        top = raised(top, 0.08)
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(top["line"] * [1, 0, 1], axis=0), axis=1))]
        start = int(np.argmax(run >= first))
        bend = int(np.argmin(np.hypot(*(top["flat"] - np.array(turn)).T)))
        made.append(board_fence(top["line"][start:], -top["back"][start], "v_wredwood", BOARDS_HIGH, roof=FENCE_ROOF, cap="v_kawara", gap=FENCE_GAP, bends=(bend - start,)))
    for name in STAIRS:
        made += flight(g, name)
    part, _ = retaining(g, beside(road, *HEDGE_WEST, turn=(0.0, 2.4)), "v_wrubble", free=0.0, least=0.9, batter=0.16, seed=4)
    made.append(part)
    part, top = retaining(g, bank_line(road), "v_wrubble", free=0.0, least=0.2, batter=0.12, seed=4, even=True)
    k = int(np.argmin(np.hypot(*(top["flat"] - ramp_line(*RAMP_WALL)[0][8]).T)))
    made += [part, {"steel_old": pipe([top["line"][k] - top["back"][k] * 0.3 + UP * h for h in (0.05, -1.35)], 0.045, 8)}]
    part, _ = retaining(g, ramp_line(*RAMP_CURB)[0], "v_wrubble", free=0.03, least=0.12, thick=0.34, batter=0.05, rough=0.02, seed=8, reach=(0.5, 0.7))
    made.append(part)
    part, _ = retaining(g, LANE_WALL, "v_boulder", free=0.0, least=0.25, thick=0.5, batter=0.06, seed=9, smooth=3, hold=5, corner=lane_corner(road, rows, origin))
    points, marks, *rest = part["v_boulder"]
    made.append({"v_boulder": (points, marks * METRES / TILE, *rest)})
    for line in (beside(road, *EAST, turn=(7.0, 2.2)), beside(road, *EAST_END, turn=(2.2, 0.0)), ALLEY_WALL):
        skin = "v_base" if line is ALLEY_WALL else "v_whitewall"
        part, top = retaining(g, line, "v_wrubble", free=0.0, least=0.8, thick=0.5, batter=0.1, seed=5)
        made += [part, band(top), *plastered(raised(top, 0.08), skin)]
    parts = {}
    for group in made:
        for name, piece in group.items():
            collect(parts, name, piece)
    return parts
