import numpy as np

from .grid import ORIGIN
from .landmarks import box, stand
from .mesh import to_track
from .road import resample, smooth_line
from .roadside import RAIL_OUT, RAIL_TOP, WAVE, outward, sweep
from .scenery import join, tube
from .signs import UP, sheet
from .street import pipe

WEST = ((-59281.5, -37586.0), (-59278.6, -37587.6), (-59276.9, -37590.2), (-59276.5, -37594.0), (-59276.5, -37602.0))
EAST = ((-59265.5, -37588.4), (-59268.8, -37589.2), (-59270.6, -37591.2), (-59270.9, -37594.5), (-59270.9, -37602.5))
STAND = (-59274.0, -37593.2)
CHAIN = ((-59276.95, -37591.6), (-59270.2, -37591.9))
NOTICE = (-59278.9, -37590.6)
INFO = (-59276.9, -37603.2)
BARS = tuple((x, -37606.5) for x in (-59276.6, -59274.4, -59272.2, -59270.0))


def joined(road, points, s):
    edge, out, _ = outward(road, "right")
    k = int(np.argmin(abs(road.s - s)))
    line = edge + out * (RAIL_OUT + 0.08)
    way = line[k + 3] - line[k - 3] if road.s[k] < 2230 else line[k - 3] - line[k + 3]
    way = way / np.hypot(*way)
    return np.vstack([line[k] - way * 0.3, line[k] + way * 0.6, np.asarray(points, float)[1:]])


def ground(dem, spots, origin=ORIGIN):
    spots = np.atleast_2d(np.asarray(spots, float))
    return to_track(np.c_[spots, dem.sample(*spots.T)], origin)


def curved_rail(dem, points, middle=-59273.7, origin=ORIGIN):
    flat = smooth_line(resample(np.asarray(points, float), 0.5), 2)
    path = ground(dem, flat, origin)
    path[:, 1] = np.convolve(np.pad(path[:, 1], 4, mode="edge"), np.ones(9) / 9, mode="valid")
    way = np.gradient(path, axis=0) * [1, 0, 1]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    facing = np.cross(UP, way)
    if facing[-1, 0] * (middle - flat[-1, 0]) < 0:
        facing = -facing
    beam = sweep(path, facing, WAVE, 4.0)
    posts = [tube([path[k] - facing[k] * 0.07 - UP * 0.9, path[k] - facing[k] * 0.07 + UP * (RAIL_TOP + 0.02)], [0.057, 0.057], 8, (1.0, 1.0)) for k in range(2, len(path), 5)]
    return join([beam, *posts])


def frame_at(dem, spot, origin=ORIGIN):
    foot = ground(dem, spot, origin)[0]
    look = np.array([0.0, 0.0, -1.0])
    return foot, look, np.cross(UP, look)


def barricade(dem, spot, wide=1.9, origin=ORIGIN):
    foot, look, right = frame_at(dem, spot, origin)
    bars = []
    top = [foot + right * x * wide / 2 + UP * 1.0 for x in (-1, 1)]
    for x, t in zip((-1, 1), top):
        bars += [pipe(np.array([t, foot + right * x * wide / 2 * 1.04 + look * z - UP * 0.06]), 0.022) for z in (-0.28, 0.28)]
    bars.append(pipe(np.array(top), 0.022))
    bars += [pipe(np.array([foot + right * x * wide / 2 * 1.03 + look * z + UP * 0.2 for x in (-1, 1)]), 0.016) for z in (-0.25, 0.25)]
    cloth = [sheet(foot - right * 0.62 + d, foot + right * 0.62 + d, 0.56, 1.0, n) for d, n in ((look * 0.05, look), (look * 0.035, -look))]
    return {"orange": bars, "office": cloth}


def nango(road, dem, origin=ORIGIN):
    ends = sorted((joined(road, WEST, s) for s in (2220, 2237)), key=lambda p: np.hypot(*(p[1] - WEST[1])))
    west, east = np.vstack([ends[0][:2], WEST[1:]]), np.vstack([ends[1][:2], EAST[1:]])
    made = {"rail": [curved_rail(dem, west, origin=origin), curved_rail(dem, east, origin=origin)], **barricade(dem, STAND, origin=origin)}
    ends = ground(dem, CHAIN, origin)
    made["orange"] += [tube([p - UP * 0.4, p + UP * 0.95, p + UP * 0.98], [0.075, 0.075, 0.03], 12) for p in ends]
    f = np.linspace(0, 1, 15)[:, None]
    made["steel"] = [pipe(ends[0] * (1 - f) + ends[1] * f + UP * (0.72 - 0.9 * f * (1 - f)), 0.013)]
    foot, _, _ = frame_at(dem, NOTICE, origin)
    towards = stand(road, 2232, "right", 0.0, origin)[0]
    look = (towards - foot) * [1, 0, 1]
    look = look / np.linalg.norm(look)
    right = np.cross(UP, look)
    foot = np.array([foot[0], max(foot[1], towards[1] - 0.6), foot[2]])
    made["nango"] = [sheet(foot - right * 0.68 + look * 0.06, foot + right * 0.68 + look * 0.06, 1.15, 2.2, look)]
    made["steel"] += [box(foot + right * x - UP * 1.0, right, (0.12, 3.1, 0.08)) for x in (-0.42, 0.42)]
    made["steel"].append(box(foot + UP * 1.15 + look * 0.04, right, (1.36, 1.05, 0.03)))
    foot, look, right = frame_at(dem, INFO, origin)
    made["forestinfo"] = [sheet(foot - right * 0.3 + look * 0.03, foot + right * 0.3 + look * 0.03, 0.1, 1.5, look)]
    made["steel"].append(box(foot + UP * 0.1, right, (0.6, 1.4, 0.03)))
    yellow = []
    for spot in BARS:
        foot, _, right = frame_at(dem, spot, origin)
        a, b = foot - right * 0.75, foot + right * 0.75
        yellow.append(pipe(np.array([a - UP * 0.4, a + UP * 0.75, b + UP * 0.75, b - UP * 0.4]), 0.035))
        yellow.append(pipe(np.array([a + UP * 0.35, b + UP * 0.35]), 0.025))
    made["paint_yellow"] = yellow
    return {name: join(parts) for name, parts in made.items()}
