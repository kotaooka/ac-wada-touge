import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from . import hardware, sideroad, townwalls
from .landmarks import box, disc
from .mesh import dense_edge
from .scenery import join, tube
from .solids import beam
from .village import CORNER, UP, Ground, collect, stream

LANE = "3602"
LIME = "rail_lime"
RAIL_FROM, RAIL_TO, RAIL_OUT = 2.0, 40.0, 0.45
BEAMS = (0.33, -0.07)
POST_HIGH, BALL = 1.12, 0.062
WHITE_RAILS = ((124.6, 131.0), (132.0, 138.3))
BAYS = (0.5, 2.6, 5, 8.0, 5.0)
NOTICE = (0.3, 0.42, 0.3)
SIGN_30 = (6.0, 1.6)
MIRROR = (31.0, 0.6)
WALL = (1.0, 26.0, 0.7)
COLUMNS = 11
EVEN = 3.0
LINE_FROM = 3.0


def path(sides):
    row = next((r for r in sides if r["name"].startswith(LANE)), None)
    if row is None:
        return None
    line = dense_edge(sideroad.middle(row) - CORNER, 0.5)
    way = np.gradient(line, axis=0)
    way /= np.hypot(*way.T)[:, None]
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return {"line": line, "left": np.c_[-way[:, 1], way[:, 0]], "run": run, "half": row["width"] / 2}


def strip(ground, grid, lift, tile=2.0, level=None):
    grid = np.asarray(grid, float)
    p = ground.put(grid.reshape(-1, 2), lift)
    if level is not None:
        p[:, 1] = np.asarray(level, float).ravel() + lift
    i = np.arange(len(p)).reshape(grid.shape[:2])
    t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()]])
    if np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])[1] < 0:
        t = t[:, ::-1]
    return p, grid.reshape(-1, 2) / tile, np.tile(UP, (len(p), 1)), t


def across(lane, offsets):
    return lane["line"][:, None] + lane["left"][:, None] * np.asarray(offsets, float)[None, :, None]


def evened(heights, step):
    z = np.asarray(heights, float)
    even = gaussian_filter1d(z, EVEN / step, axis=0, mode="nearest")
    proud = maximum_filter1d(np.maximum(z - even, 0), 2 * round(EVEN / step) + 1, axis=0, mode="nearest")
    return even + gaussian_filter1d(proud, EVEN / step / 2, axis=0, mode="nearest")


def surface(ground, lane):
    offsets = np.linspace(-lane["half"] + 0.15, lane["half"] - 0.15, COLUMNS)
    grid = across(lane, offsets)
    raw = ground.put(grid.reshape(-1, 2))[:, 1].reshape(grid.shape[:2])
    step = lane["run"][-1] / (len(lane["run"]) - 1)
    return offsets, evened(raw, step)


def level_at(lane, top, offset):
    offsets, heights = top
    return np.array([np.interp(offset, offsets, row) for row in heights])


def paving(ground, lane, top=None):
    offsets, heights = top or surface(ground, lane)
    made = {"v_redpave": [strip(ground, across(lane, offsets), 0.03, level=heights)]}
    lines = []
    clear = lane["run"] >= LINE_FROM
    for e in (-1, 1):
        sides = [e * (lane["half"] - 0.3) - 0.075, e * (lane["half"] - 0.3) + 0.075]
        level = np.stack([level_at(lane, (offsets, heights), d) for d in sides], 1)
        lines.append(strip(ground, across(lane, sides)[clear], 0.045, 1.0, level=level[clear]))
    made["mark_line"] = lines
    return made


def flat(v):
    return np.stack([v[..., 0], np.zeros(v.shape[:-1]), -v[..., 1]], -1)


def post(foot, back):
    centre = foot - back * 0.1
    r = hardware.POST_RADIUS
    a = np.linspace(0.25, np.pi, 6)
    radius = np.r_[r, r, r * 0.55, BALL * np.sin(a)]
    reach = np.r_[-0.9, POST_HIGH, POST_HIGH + 0.02, POST_HIGH + 0.02 + BALL * (1 + np.cos(a[0])) - BALL * (1 + np.cos(a))]
    return hardware.lathe(centre, UP, radius, reach, 12)


def green_rail(ground, lane, top=None):
    keep = (lane["run"] >= RAIL_FROM) & (lane["run"] <= RAIL_TO)
    run, left = lane["run"][keep], lane["left"][keep]
    line = ground.put(lane["line"][keep] + left * (lane["half"] + RAIL_OUT))
    edge = level_at(lane, top or surface(ground, lane), lane["half"] - 0.15)[keep]
    line[:, 1] = np.polyval(np.polyfit(run - run[0], edge, 3), run - run[0])
    facing = -flat(left)
    made = {LIME: [], "paint_white": []}
    for lift in BEAMS:
        made[LIME] += hardware.rail(line + UP * lift, facing)["rail"]
    for k in np.arange(0, len(line), 4):
        made["paint_white"].append(post(line[k], facing[k]))
    return made


def straight(spots, level, toward):
    centre = spots.mean(0)
    way = np.linalg.svd(spots - centre)[2][0]
    t = (spots - centre) @ way
    if t[-1] < t[0]:
        way, t = -way, -t
    reach = np.linspace(t.min(), t.max(), max(int(np.ceil(np.ptp(t) / 0.5)), 2) + 1)
    out = np.array([-way[1], way[0]])
    out = out if out @ toward > 0 else -out
    return centre + way * reach[:, None], np.polyval(np.polyfit(t, level, 1), reach), way, out


def white_rails(ground):
    found = stream(ground.dem.raw)
    south = found["sides"][-1]
    spots = found["middle"] - found["across"] * (south["top"] + 0.65)[:, None]
    lengths = []
    for low, high in WHITE_RAILS:
        k = np.flatnonzero(found["lined"] & (spots[:, 0] >= low) & (spots[:, 0] <= high))
        if len(k) < 4:
            continue
        line, level, way, out = straight(spots[k], south["crest"][k] + 0.02, -found["across"][k].mean(0))
        foot = ground.put(line)
        foot[:, 1] = level
        lengths.append({"foot": foot, "line": line, "way": way, "out": out})
    return lengths


def notice(length):
    along, wide, high = NOTICE
    k = int(len(length["foot"]) * along)
    foot, facing = length["foot"][k], flat(length["out"])
    back = foot - facing * 0.22
    side = np.cross(UP, facing)
    return {"steel": [box(back + side * e * wide * 0.3 - UP * 0.4, side, (0.04, 1.3, 0.04)) for e in (-1, 1)], "paint_white": [box(back + facing * 0.03 + UP * 0.9, side, (wide, high, 0.012))]}


def bays(ground, lane, road):
    lengths = white_rails(ground)
    made = {"rail": [], "mark_line": []}
    for length in lengths:
        part = hardware.rail(length["foot"], np.tile(flat(length["out"]), (len(length["foot"]), 1)))
        made["rail"] += part["rail"] + part["rail_post"]
    if not lengths:
        return made
    for name, pieces in notice(lengths[0]).items():
        made[name] = pieces
    first, step, count, lean, long = BAYS
    start, way, out = lengths[0]["line"][0], lengths[0]["way"], lengths[0]["out"]
    a = np.radians(lean)
    aim = out * np.cos(a) + way * np.sin(a)
    side = np.array([-aim[1], aim[0]]) * 0.06
    edge = np.vstack([road.left[road.s > road.s[-1] - 40] - CORNER, lane["line"] + lane["left"] * lane["half"]])
    for n in range(count + 1):
        base = start + way * (first + step * n) + out * 0.5
        reach = np.arange(0.0, long + 0.01, 0.25)
        clear = np.array([np.hypot(*(edge - (base + aim * r)).T).min() for r in reach])
        reach = reach[: int(np.argmax(clear < 0.8))] if (clear < 0.8).any() else reach
        if len(reach) < 8:
            continue
        made["mark_line"].append(strip(ground, np.stack([base + aim * reach[:, None] - side, base + aim * reach[:, None] + side], 1), 0.06, 1.0))
    return made


def spot(ground, lane, at, out):
    k = int(np.searchsorted(lane["run"], at))
    place = lane["line"][k] + lane["left"][k] * (lane["half"] + out)
    foot = ground.put(place[None])[0]
    return k, foot, -flat(lane["left"][k])


def limit(ground, lane, top=None):
    k, foot, _ = spot(ground, lane, *SIGN_30)
    foot[1] = level_at(lane, top or surface(ground, lane), lane["half"] - 0.15)[k]
    back = lane["line"][max(k - 12, 0)] - lane["line"][k]
    way = flat(back / np.hypot(*back))
    made = {"steel": [tube([foot - UP * 1.5, foot + UP * 2.75], [0.035, 0.035], 10), disc(foot + UP * 2.4 + way * 0.05, -way, 0.3)]}
    made["round_30"] = [disc(foot + UP * 2.4 + way * 0.06, way, 0.3)]
    made["paint_white"] = [box(foot + UP * 1.88 + way * 0.05, np.cross(UP, way), (0.34, 0.14, 0.01))]
    return made


def mirror(ground, lane, top=None):
    k, foot, toward = spot(ground, lane, *MIRROR)
    foot[1] = level_at(lane, top or surface(ground, lane), lane["half"] - 0.15)[k]
    back = lane["line"][max(k - 30, 0)] - lane["line"][k]
    facing = toward + flat(back / np.hypot(*back)) * 0.8
    return {name: [part] for name, part in hardware.curve_mirror(foot, facing / np.linalg.norm(facing)).items()}


def garden_wall(ground, lane):
    start, end, gap = WALL
    keep = (lane["run"] >= start) & (lane["run"] <= end)
    line = lane["line"][keep] - lane["left"][keep] * (lane["half"] + gap)
    part, top = townwalls.retaining(ground, line, "v_wrubble", free=0.0, least=0.8, thick=0.5, batter=0.1, seed=6)
    return {**{k: [v] for k, v in part.items()}, "concrete": [beam(top["line"] - UP * 0.02, top["back"], 0.16, 0.95)]}


def gather(road, dem, origin, sides=()):
    lane = path(sides)
    if lane is None:
        return {}
    g = Ground(road, dem, origin)
    top = surface(g, lane)
    parts = {}
    for group in (paving(g, lane, top), green_rail(g, lane, top), bays(g, lane, road), limit(g, lane, top), mirror(g, lane, top), garden_wall(g, lane)):
        for name, pieces in group.items():
            for piece in pieces:
                collect(parts, name, piece)
    return {name: [join(pieces)] for name, pieces in parts.items() if pieces}
