import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, minimum_filter1d

from .landmarks import box
from .mesh import dense_edge, to_track
from .scenery import join
from .solids import beam, loft
from .street import pipe
from .village import CORNER, UP, Ground, collect, world

SIZE = 1024
LONG_WALL = ("right", 11.6, 41.3, 0.4)
PLANTER = ("right", 44.7, 59.3, 0.45)
COBBLE = ((66.4, 35.6), (72.1, 40.4), (78.6, 45.2), (80.9, 45.85), (84.1, 47.4), (87.95, 49.1))
HEDGE_BANK = ("right", 88.4, 98.5, 0.7)
EAST = ("right", 123.5, 140.4, 0.7)
FENCE_FROM = 15.5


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
    cobble = toned(load(folder / "rock_wall_13" / "Diffuse.jpg"), 0.5, (1.0, 0.99, 0.95), 1.0)
    cobble = mossy(255 * (np.clip(cobble, 0, 255) / 255) ** 0.58, 803, 0.25)
    black = toned(load(folder / "black_painted_planks" / "Diffuse.jpg"), 0.3, (1.0, 0.9, 0.8), 1.5) + np.array([14, 11, 9])
    red = toned(load(folder / "weathered_planks" / "Diffuse.jpg"), 0.2, (1.08, 0.68, 0.58), 0.95)
    coping = mossy(toned(load(folder / "concrete_wall_006" / "Diffuse.jpg"), 0.8, (1.0, 1.0, 0.97), 1.15), 805, 0.35)
    gutter = np.full((16, 16, 3), (96, 88, 80), float)
    made = {"v_wrubble": rubble, "v_wcobble": cobble, "v_wblack": black, "v_wredwood": red, "v_wcoping": coping, "v_wgutter": gutter}
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in made.items()}


def beside(road, side, start, end, gap, turn=(0.0, 0.0)):
    here = (road.right if side == "right" else road.left) - CORNER
    there = (road.left if side == "right" else road.right) - CORNER
    keep = np.flatnonzero((road.s > 3400) & (here[:, 0] >= start) & (here[:, 0] <= end))
    out = here[keep] - there[keep]
    out /= np.hypot(*out.T)[:, None]
    line = here[keep] + out * gap
    head = [line[0] + out[0] * turn[0]] if turn[0] else []
    tail = [line[-1] + out[-1] * turn[1]] if turn[1] else []
    return np.array([*head, *line, *tail])


def spaced(line, step=0.5):
    q = dense_edge(np.asarray(line, float), step)
    return q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 1e-4]]


def lifted(ground, flat, z):
    return to_track(np.c_[world(flat), z], ground.origin)


def retaining(ground, line, name, free=0.0, least=0.4, thick=0.45, batter=0.12, rough=0.03, seed=0, reach=(1.0, 1.4, 1.9), cover=0.9, smooth=8, even=False):
    q = spaced(line)
    way = np.gradient(q, axis=0)
    way /= np.hypot(*way.T)[:, None]
    left = np.c_[-way[:, 1], way[:, 0]]
    probe = [np.mean(ground.level(q + left * e * 1.5)) for e in (1, -1)]
    back = left if probe[0] > probe[1] else -left
    foot = gaussian_filter1d(ground.level(q - back * 0.15), 2, mode="nearest")
    terrace = np.max([ground.level(q + back * r) for r in reach], axis=0)
    shelf = np.full(len(q), np.median(terrace)) if even else gaussian_filter1d(terrace, smooth, mode="nearest")
    top = np.maximum(shelf + free, foot + least)
    low = minimum_filter1d(np.minimum.reduce([foot, ground.level(q - back * 0.15), ground.level(q + back * 0.25)]), 5, mode="nearest") - cover
    rows = max(2, int(np.ceil((top - foot).max() / 0.45))) + 2
    rng = np.random.default_rng(seed)
    profile = []
    for f in np.linspace(0, 1, rows):
        z = low + (top - low) * f
        shift = batter * (z - foot)[:, None] * back
        bump = rng.normal(0, rough, len(q)) if 0 < f < 1 else np.zeros(len(q))
        bump[[0, -1]] = 0
        profile.append(lifted(ground, q + shift + back * bump[:, None], z + (rng.normal(0, rough * 0.6, len(q)) if f == 1 else 0)))
    crest = profile[-1]
    inner = q + batter * (top - foot)[:, None] * back + back * thick
    profile += [lifted(ground, inner, top), lifted(ground, inner, low)]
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


def board_fence(path, front, name, high, bay=1.8, roof=None, cap="v_wredwood", rails=(0.18, 0.78)):
    posts, _ = stations(np.asarray(path, float), bay)
    way, side = directions(posts)
    side = np.where((side @ front > 0)[:, None], side, -side)
    made = {}
    collect(made, name, loft(np.stack([posts + side * e + UP * h for e, h in ((0.0, 0.02), (0.025, 0.02), (0.025, high), (0.0, high))], 1)))
    collect(made, name, join([box(p - UP * 0.05, w, (0.1, high + 0.12, 0.1)) for p, w in zip(posts, way, strict=True)]))
    for f in rails:
        collect(made, name, beam(posts + side * 0.045, side, 0.04, 0.07, lift=high * f))
    if roof:
        wide, rise = roof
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


def gather(road, dem, origin):
    g = Ground(road, dem, origin)
    made = []
    part, _ = retaining(g, beside(road, *LONG_WALL, turn=(0.0, 2.4)), "v_wrubble", free=0.05, seed=1, even=True)
    made.append(part)
    part, top = retaining(g, beside(road, *PLANTER, turn=(1.6, 1.6)), "v_wrubble", free=0.0, least=0.55, seed=2)
    made += [part, kerb_board(top)]
    part, top = retaining(g, COBBLE, "v_wcobble", free=0.0, least=0.8, thick=0.5, batter=0.08, rough=0.012, seed=3)
    top = raised(top, 0.08)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(top["line"] * [1, 0, 1], axis=0), axis=1))]
    made += [part, band(top), board_fence(top["line"][run >= FENCE_FROM] + top["back"][run >= FENCE_FROM] * 0.05, -top["back"][-1], "v_wredwood", 0.92)]
    part, _ = retaining(g, beside(road, *HEDGE_BANK, turn=(0.0, 2.2)), "v_wrubble", free=0.0, least=0.9, batter=0.16, seed=4)
    made.append(part)
    part, top = retaining(g, beside(road, *EAST, turn=(1.8, 0.0)), "v_wrubble", free=0.0, least=0.8, thick=0.5, batter=0.1, seed=5)
    made += [part, band(top), pipe_fence(raised(top, 0.08)["line"][4:])]
    parts = {}
    for group in made:
        for name, piece in group.items():
            collect(parts, name, piece)
    return parts
