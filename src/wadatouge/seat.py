from itertools import combinations

import numpy as np

from .grid import ORIGIN

UP = np.array([0.0, 1.0, 0.0])
LOOSE = ("drums", "plank", "lid")
LAND = [None]


def use(land):
    LAND[0] = land


def level(east, north, default=None):
    if LAND[0] is None:
        return default
    z = LAND[0].sample(np.atleast_1d(np.asarray(east, float)), np.atleast_1d(np.asarray(north, float)))
    return z if default is None else np.where(np.isfinite(z), z, default)


def raised(east, north, z, most=6.0):
    land = level(east, north, z)
    if land is None:
        return z
    land = float(np.ravel(land)[0])
    return land if z < land < z + most else z


def flattest(centre, reach, dem, origin, search, steepest, allowed, spare=None):
    ring = np.linspace(0, 2 * np.pi, 9)[:-1]
    offsets = np.vstack([[[0.0, 0.0]], *[r * np.c_[np.cos(ring), np.sin(ring)] for r in np.arange(0.15, search + 0.01, 0.15)]])
    cross = reach * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    spots = centre + offsets[:, None] + cross[None]
    ground = dem.sample(spots[..., 0].ravel() + origin[0], origin[1] - spots[..., 1].ravel()).reshape(spots.shape[:2])
    steep = np.hypot(ground[:, 0] - ground[:, 1], ground[:, 2] - ground[:, 3]) / (2 * reach)
    steep[~np.isfinite(steep)] = np.inf
    free = np.ones(len(offsets), bool) if allowed is None else np.asarray(allowed((centre + offsets)[:, None] + cross[None])).all(1)
    good = np.flatnonzero((steep <= steepest) & free)
    if not len(good) and spare is not None:
        free = np.asarray(spare((centre + offsets)[:, None] + cross[None])).all(1)
        good = np.flatnonzero((steep <= steepest) & free)
    steep[~free] = np.inf
    pick = good[0] if len(good) else int(np.argmin(steep))
    return offsets[pick] if np.isfinite(steep[pick]) else offsets[0]


def perched(made, solids, slack=0.3, most=3.0):
    solid = [p for p, *_ in made.values() if len(p)]
    if not solid or solids is None:
        return made
    every = np.concatenate(solid)
    low = every[every[:, 1] <= every[:, 1].min() + 0.03]
    top = solids.top(low[:, 0], low[:, 2], under=low[:, 1] + slack)
    if not np.isfinite(top).any():
        return made
    drop = float(low[:, 1].min() - np.nanmax(top))
    if not 0.02 < abs(drop) < most:
        return made
    return {name: (np.asarray(p, float) - UP * drop, *rest) for name, (p, *rest) in made.items()}


def stepped(made, dem, origin=ORIGIN, bury=0.3):
    every = np.concatenate([p for p, *_ in made.values()])
    flat = every[:, [0, 2]] - every[:, [0, 2]].mean(0)
    axis = np.linalg.svd(flat, full_matrices=False)[2][0]
    middle, foot = every[:, [0, 2]].mean(0), float(every[:, 1].min()) + bury
    out = {name: (np.array(p, float), *rest) for name, (p, *rest) in made.items()}
    for sign in (-1, 1):
        leaf = {name: ((p[:, [0, 2]] - middle) @ axis) * sign > 0 for name, (p, *_) in out.items()}
        spots = np.concatenate([out[name][0][mask] for name, mask in leaf.items()])
        under = dem.sample(spots[:, 0] + origin[0], origin[1] - spots[:, 2])
        if not np.isfinite(under).any():
            continue
        lift = float(np.nanmax(under)) - foot
        for name, mask in leaf.items():
            p = out[name][0]
            p[mask, 1] += lift
            ends = mask & (p[:, 1] < foot + lift - bury + 0.01)
            if ends.any():
                ground = dem.sample(p[ends, 0] + origin[0], origin[1] - p[ends, 2])
                p[ends, 1] = np.where(np.isfinite(ground), np.minimum(p[ends, 1], ground - bury), p[ends, 1])
    return out


def hung(made, dem, origin=ORIGIN, clear=0.02):
    every = np.concatenate([p for p, *_ in made.values()])
    low = every[every[:, 1] <= every[:, 1].min() + 0.03]
    under = dem.sample(low[:, 0] + origin[0], origin[1] - low[:, 2])
    if not np.isfinite(under).any():
        return made
    lift = max(0.0, float(np.nanmax(under)) + clear - float(low[:, 1].min()))
    return {name: (np.asarray(p, float) + UP * lift, *rest) for name, (p, *rest) in made.items()}


def rested(made, dem, origin=ORIGIN, steepest=0.3, sink=0.012, search=0.0, allowed=None, spare=None, gentle=None):
    solid = [p for p, *_ in made.values() if len(p)]
    if not solid or dem is None:
        return made
    every = np.concatenate(solid)
    low = every[every[:, 1] <= every[:, 1].min() + 0.03]
    centre = np.array([low[:, 0].mean(), every[:, 1].min(), low[:, 2].mean()])
    reach = max(float(np.hypot(*(low[:, [0, 2]] - centre[[0, 2]]).T).max()), 0.08)
    if search:
        move = flattest(centre[[0, 2]], reach, dem, origin, search, gentle or steepest, allowed, spare)
        if move.any():
            shift = np.array([move[0], 0.0, move[1]])
            made = {name: (np.asarray(p, float) + shift, *rest) for name, (p, *rest) in made.items()}
            low, centre = low + shift, centre + shift
    ring = np.linspace(0, 2 * np.pi, 9)[:-1]
    spots = np.r_[[centre[[0, 2]]], centre[[0, 2]] + reach * np.c_[np.cos(ring), np.sin(ring)]]
    ground = dem.sample(spots[:, 0] + origin[0], origin[1] - spots[:, 1])
    if not np.isfinite(ground).all():
        return made
    fit = np.linalg.lstsq(np.c_[spots - spots[0], np.ones(len(spots))], ground, rcond=None)[0]
    slope = np.clip(fit[:2], -steepest, steepest)
    normal = np.array([-slope[0], 1.0, -slope[1]])
    normal /= np.linalg.norm(normal)
    axis = np.cross(UP, normal)
    size = np.linalg.norm(axis)
    turn = np.eye(3)
    if size > 1e-6:
        k = axis / size
        cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        turn = np.eye(3) + cross * size + cross @ cross * (1 - normal[1])
    plane = fit[2] + (low[:, [0, 2]] - centre[[0, 2]]) @ slope
    under = dem.sample(low[:, 0] + origin[0], origin[1] - low[:, 2])
    drop = max(float(np.nanmin(np.r_[under - plane, 0.0])), -0.06)
    foot = np.array([centre[0], fit[2] + drop - sink, centre[2]])
    out = {}
    for name, (p, uv, n, *rest) in made.items():
        out[name] = ((np.asarray(p, float) - centre) @ turn.T + foot, uv, np.asarray(n, float) @ turn.T, *rest)
    return out


def gap(made, dem, origin=ORIGIN):
    solid = [p for p, *_ in made.values() if len(p)]
    if not solid:
        return None, 0.0
    floor = min(p[:, 1].min() for p in solid) + 0.03
    low = np.concatenate([p[p[:, 1] <= floor] for p in solid])
    ground = dem.sample(low[:, 0] + origin[0], origin[1] - low[:, 2])
    return floor, float(np.nanmin(low[:, 1] - ground)) if np.isfinite(ground).any() else 0.0


def settled(made, dem, style="", origin=ORIGIN, sink=0.8, most=4.0):
    if style.startswith("drums"):
        return {name: rested({name: part}, dem, origin, steepest=0.45, search=0.9, gentle=0.2)[name] for name, part in made.items()}
    if style.startswith("greengate"):
        return stepped(made, dem, origin)
    if style.endswith("/none"):
        return hung(made, dem, origin)
    floor, space = gap(made, dem, origin)
    if floor is None or not 0.05 < space < most:
        return made
    out = {}
    for name, (p, *rest) in made.items():
        p = np.array(p, float)
        if style.startswith(LOOSE):
            p[:, 1] -= space
        else:
            p[p[:, 1] <= floor, 1] -= space + sink
        out[name] = (p, *rest)
    return out


def faced(made, solids, land, origin=ORIGIN, back=1.5, reach=4.0, proud=0.005, step=0.04):
    faces = [(p, n) for name, (p, _, n, *_) in made.items() if name.startswith("plate_") and len(p)]
    if not faces:
        return None
    points = np.concatenate([p for p, _ in faces])
    front = np.mean(np.concatenate([n for _, n in faces]), axis=0)
    front /= np.linalg.norm(front)
    look = front * [1.0, 0.0, 1.0]
    if not np.linalg.norm(look) > 0.2:
        return None
    look /= np.linalg.norm(look)
    right = np.cross(UP, front)
    right /= np.linalg.norm(right)
    rise = np.cross(front, right)
    centre = points.mean(axis=0)
    half = np.ptp((points - centre) @ rise) / 2
    x, y = (v.ravel() for v in np.meshgrid([-0.132, -0.047, 0.041, 0.127], [-0.9 * half, 0.07 * half, 0.9 * half]))
    start = centre + x[:, None] * right + y[:, None] * UP + look * back
    depth = np.full(len(start), np.nan)
    if solids is not None:
        depth = solids.reached(start, start - look * (back + reach)) * (back + reach) - back
    if land is not None and np.isfinite(depth).sum() < 8:
        away = np.arange(0.0, back + reach, step)
        line = start[:, None] - away[None, :, None] * look
        ground = land.sample(line[..., 0] + origin[0], origin[1] - line[..., 2])
        over = np.where(np.isfinite(ground), ground - line[..., 1], -np.inf)
        hit = over >= 0
        k = np.maximum(hit.argmax(1), 1)
        rows = np.arange(len(start))
        before, after = over[rows, k - 1], over[rows, k]
        part = np.where(np.isfinite(before), before / np.minimum(before - after, -1e-9), 1.0)
        depth = np.fmin(depth, np.where(hit.any(1) & ~hit[:, 0], away[k - 1] + part * step - back, np.nan))
    good = np.isfinite(depth)
    if good.sum() < 6:
        return None
    best, score = good, (0, 0.0)
    for trio in combinations(np.flatnonzero(good), 3):
        rows = np.c_[np.ones(3), x[list(trio)], y[list(trio)]]
        if abs(np.linalg.det(rows)) < 1e-6:
            continue
        guess = np.linalg.solve(rows, depth[list(trio)])
        near = good & (abs(depth - guess[0] - guess[1] * x - guess[2] * y) < 0.04)
        mark = (int(near.sum()), -float(depth[near].mean()))
        if mark > score:
            best, score = near, mark
    good = best if best.sum() >= 6 else good
    fit = np.linalg.lstsq(np.c_[np.ones(good.sum()), x[good], y[good]], depth[good], rcond=None)[0]
    turn, lean = np.clip(fit[1], -0.7, 0.7), np.clip(fit[2], -0.3, 1.2)
    flat = (depth - turn * x - lean * y)[good]
    across, along = right - look * turn, UP - look * lean
    normal = np.cross(across, along)
    normal /= np.linalg.norm(normal) * np.sign(normal @ look)
    across /= np.linalg.norm(across)
    along = np.cross(normal, across)
    deepest = min(float(((p - centre) @ front).min()) for p, *_ in made.values() if len(p))
    seat_at = centre - look * float(np.min(flat)) + normal * (proud - deepest)

    def placed(v, at):
        return at + np.outer(v @ right, across) + np.outer(v @ rise, along) + np.outer(v @ front, normal)
    return {name: (placed(np.asarray(p, float) - centre, seat_at), uv, placed(np.asarray(n, float), 0.0), *rest) for name, (p, uv, n, *rest) in made.items()}


def mounted(made, dem, origin=ORIGIN, reach=5.0, proud=0.03, step=0.05):
    faces = [(p, n) for name, (p, _, n, *_) in made.items() if name.startswith("plate_") and len(p)]
    if not faces:
        return made
    points = np.concatenate([p for p, _ in faces])
    back = -np.mean(np.concatenate([n for _, n in faces]), axis=0)
    back[1] = 0.0
    if not np.linalg.norm(back) > 0.2:
        return made
    back /= np.linalg.norm(back)
    centre = points.mean(axis=0)
    away = np.arange(0.0, reach, step)
    line = centre + away[:, None] * back
    ground = dem.sample(line[:, 0] + origin[0], origin[1] - line[:, 2])
    hit = np.flatnonzero(np.isfinite(ground) & (ground >= centre[1]))
    if len(hit):
        shift = back * (away[hit[0]] - proud)
        return {name: (np.array(p, float) + shift, *rest) for name, (p, *rest) in made.items()}
    return made
