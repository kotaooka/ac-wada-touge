import numpy as np

from .grid import ORIGIN
from .scenery import join, tube

UP = np.array([0.0, 1.0, 0.0])
LOOSE = ("drums", "spout", "plank", "lid")


def gap(made, dem, origin=ORIGIN):
    solid = [p for p, *_ in made.values() if len(p)]
    if not solid:
        return None, 0.0
    floor = min(p[:, 1].min() for p in solid) + 0.03
    low = np.concatenate([p[p[:, 1] <= floor] for p in solid])
    ground = dem.sample(low[:, 0] + origin[0], origin[1] - low[:, 2])
    return floor, float(np.nanmin(low[:, 1] - ground)) if np.isfinite(ground).any() else 0.0


def settled(made, dem, style="", origin=ORIGIN, sink=0.8, most=4.0):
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


def mounted(made, dem, origin=ORIGIN, reach=5.0, proud=0.14, step=0.05):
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
    low = points[:, 1].min()
    floor = dem.sample(np.array([centre[0] + origin[0]]), np.array([origin[1] - centre[2]]))[0]
    if not np.isfinite(floor) or low - floor < 0.05:
        return made
    foot = np.array([centre[0], floor - 0.4, centre[2]]) + back * 0.03
    stake = tube([foot, foot + UP * (low - floor + 0.5)], [0.019, 0.019], 8)
    out = dict(made)
    out["steel"] = join([made["steel"], stake]) if "steel" in made else stake
    return out
