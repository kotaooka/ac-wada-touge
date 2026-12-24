from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import hardware
from .grid import ORIGIN
from .landmarks import box, disc, quad, stand
from .mesh import dense_edge, to_track
from .roadside import outward
from .scenery import join, tube
from .summit import cover

GAP = 0.3
BATTER = 0.28
CAP = 0.5
TERRACE = 3.5
BANK = 0.8
STEEP = 1.5
STEP_FLAT = 0.6
BESIDE = 5.0
FILLED = 6.0
DEEPEST = 2.5
TILE = 3.0
POLE_HIGH = 8.0
WIRE_HEIGHTS = (7.7, 7.7, 6.6)
WIRE_REACH = (-0.6, 0.6, 0.0)
LONGEST_WIRE = 75.0
CAPPED = ("v_kenchi", "v_kenchi_moss")
PARAPET = 0.45
UP = hardware.UP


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


def pipe(path, radius, sides=6):
    path = np.asarray(path, float)
    way = np.gradient(path, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.cross(way, [0.0, 1.0, 0.0])
    side[np.linalg.norm(side, axis=1) < 1e-3] = [1.0, 0.0, 0.0]
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, way)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None]
    p = path[:, None] + n * radius
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    flat, normal = p.reshape(-1, 3), n.reshape(-1, 3)
    face = np.cross(flat[t[:, 1]] - flat[t[:, 0]], flat[t[:, 2]] - flat[t[:, 0]])
    turn = (face * normal[t].mean(1)).sum(1) < 0
    t[turn] = t[turn][:, ::-1]
    return flat, np.tile([0.5, 0.5], (len(flat), 1)), normal, t


def towards(part, way):
    p, uv, n, t = part
    if (n * way).sum(1).mean() < 0:
        return p, uv, -n, t[:, ::-1]
    return part


def crest(row, rows, s):
    s = np.asarray(s, float)
    tall, _, *more = numbers(row, 2.0, GAP)
    last = more[0] if more else tall
    runs = (more[1] if len(more) > 1 else 0.8, more[2] if len(more) > 2 else 0.8)
    h = tall + (last - tall) * np.clip((s - row["start"]) / max(row["end"] - row["start"], 1e-6), 0, 1)
    square = [not run or touching(rows, row, row[end]) for run, end in zip(runs, ("start", "end"))]
    near = np.minimum(np.inf if square[0] else (s - row["start"]) / runs[0], np.inf if square[1] else (row["end"] - s) / runs[1])
    return h * np.clip(near + 0.25, 0, 1)


def coping(path, top, back, facing, up, proud=0.03, thick=0.14):
    each = np.repeat(facing, 2, axis=0)
    lip = top + facing * proud
    return join([
        towards(strip(path, lip - up * thick, lip + up * proud), each),
        towards(strip(path, lip + up * proud, back + up * proud), up),
    ])


def shaped(road, side, start, end, height, gap=GAP, origin=ORIGIN, taper=(True, True), profile=None, turn=None):
    path, facing, s = line(road, side, start - 1.0, end + 1.0, gap, origin)
    at = np.unique(np.r_[start, s[(s > start + 0.05) & (s < end - 0.05)], np.arange(start, end, 0.5)[1:], end])
    if turn is not None:
        at = at[(at < end - 1.0) | (at == end)]
    path = np.stack([np.interp(at, s, path[:, j]) for j in range(3)], 1)
    facing = np.stack([np.interp(at, s, facing[:, j]) for j in range(3)], 1)
    facing /= np.linalg.norm(facing, axis=1, keepdims=True)
    if profile is None:
        near = np.minimum(np.where(taper[0], at - start, np.inf), np.where(taper[1], end - at, np.inf))
        h = height * np.clip(near / 0.8 + 0.25, 0, 1)[:, None]
    else:
        h = np.asarray(profile(at), float)[:, None]
    up = np.array([0.0, 1.0, 0.0])
    foot, top = -up * 0.5 + facing * min(0.5 * BATTER, gap - 0.03), up * h - facing * BATTER * h
    back = top - facing * CAP
    if turn is not None:
        way = path[-1] - path[-2]
        way /= np.linalg.norm(way)
        for part, more in ((foot, 0.0), (top, 0.0), (back, CAP * np.hypot(1.0, turn))):
            part[-1] += way * (turn * (part[-1] @ facing[-1]) - more)
    return path, facing, h, foot, top, back


def corner_section(road, row, rows=(), origin=ORIGIN):
    tall, gap = numbers(row, 2.0, GAP)[:2]
    path, _, _, foot, top, back = shaped(road, row["side"], row["start"], row["end"], tall, gap, origin, profile=lambda s: crest(row, rows, s), turn=turned(row))
    return path[-1] + foot[-1], path[-1] + top[-1], path[-1] + back[-1]


def turned(row):
    given = numbers(row)
    return given[5] if len(given) > 5 else None


def revetment(road, side, start, end, height, gap=GAP, origin=ORIGIN, taper=(True, True), profile=None, cap=None, turn=None):
    path, facing, h, foot, top, back = shaped(road, side, start, end, height, gap, origin, taper, profile, turn)
    up = np.array([0.0, 1.0, 0.0])
    each = np.repeat(facing, 2, axis=0)
    ends = []
    for k in (0, -1):
        corners = [path[k] + foot[k], path[k] + top[k], path[k] + back[k], path[k] + back[k] - up * (h[k, 0] + 0.5)]
        off = np.array(corners) - corners[0]
        ends.append(quad(corners, np.c_[-(off @ facing[k]), -off[:, 1]] / TILE, double=True))
    face = [towards(strip(path, foot, top), each), towards(strip(path + top, 0 * top, back - top), up), towards(strip(path, back, back - up * (h + 0.5)), -each)]
    return (join(face), join([coping(path, top, back, facing, up), *ends])) if cap else join([*face, *ends])


def touching(rows, row, at):
    for other in rows:
        if other is row or other["side"] != row["side"]:
            continue
        if not (other["kind"] == "wall" and other.get("size")) and other["kind"] != "stairs":
            continue
        if other["kind"] == "wall" and abs(numbers(other, 2.0, GAP)[1] - numbers(row, 2.0, GAP)[1]) >= 0.3:
            continue
        if other["start"] - 0.6 <= at <= other["end"] + 0.6:
            return True
    return False


def landing(rows, row):
    return any(other["kind"] == "stairs" and not other["style"].startswith("up/") and other["side"] == row["side"] and min(abs(head(other) - row["end"]), abs(head(other) - row["start"])) < 1.0 for other in rows)


def head(row):
    return row["end"] if numbers(row, 1.2, 1.3, 2.0, -1.0)[3] > 0 else row["start"]


def behind_walls(rows, row, clear=0.35):
    gap = numbers(row, 0.6)[0]
    for other in rows:
        if other["kind"] != "wall" or not other.get("size") or other["side"] != row["side"] or not other["start"] <= row["start"] <= other["end"]:
            continue
        face = numbers(other, 2.0, GAP)[1]
        back = face + BATTER * float(crest(other, rows, row["start"])) + CAP
        if face - 0.25 < gap < back + 0.15:
            return {**row, "size": f"{back + clear:.2f}"}
    return row


def stepped(rows, row, s, height):
    out = np.zeros(len(s), bool)
    for other in rows:
        if other is row or other["kind"] != "wall" or not other.get("size") or other["side"] != row["side"]:
            continue
        out |= (s >= other["start"]) & (s <= other["end"]) & (crest(other, rows, s) > height + 0.1)
    return out


def walled(rows, side, s):
    out = np.zeros(len(s), bool)
    for row in rows:
        if row["side"] == side and (row["kind"] == "stairs" or (row["kind"] == "wall" and row.get("size"))):
            out |= (s >= row["start"]) & (s <= row["end"])
    return out


def beside(rows, side, s, beyond, within=False):
    s, beyond = np.asarray(s, float), np.asarray(beyond, float)
    out = np.full(np.broadcast(s, beyond).shape, np.inf)
    for row in rows:
        if row["kind"] != "wall" or not row.get("size") or row["side"] != side:
            continue
        away = np.maximum(row["start"] - s, s - row["end"])
        away = np.maximum(away, 1e-6) if within else away
        height = crest(row, rows, np.clip(s, row["start"], row["end"]))
        gap = numbers(row, 2.0, GAP)[1]
        lean = np.maximum(BATTER * height, 0.05)
        shape = height * np.clip((beyond - gap) / lean, 0, 1) + np.maximum(beyond - gap - lean - CAP - STEP_FLAT, 0) * STEEP
        out = np.where((away > 0) & (away < BESIDE), np.minimum(out, shape + away * STEEP), out)
    return out


def filled(rows, row, s, beyond, high, top, band):
    out = np.full(len(s), -np.inf)
    behind = (beyond > band - 0.3) & (beyond < band + FILLED)
    for at in np.arange(row["start"], row["end"] + 0.5, 0.5):
        close = np.flatnonzero(behind & (abs(s - at) < 1.0))
        met = close[high[close] >= top[close] - 0.15]
        if not len(met):
            continue
        reach = beyond[met].min()
        ends = [abs(at - row[k]) for k in ("start", "end") if not touching(rows, row, row[k])]
        own = close[(abs(s[close] - at) <= 0.26) & (beyond[close] < reach)]
        if not len(own) or (top[own] - high[own]).max() > DEEPEST:
            continue
        out[own] = np.minimum(top[own] - 0.15, min(ends, default=np.inf) * 0.8)
    return out


def alongside(road, side, points, reach=15.0):
    edge, away, z = outward(road, side)
    level = gaussian_filter1d(z, 2, mode="nearest")
    d = cKDTree(road.centre).query(points[:, :2], distance_upper_bound=reach)[0]
    near = np.flatnonzero(np.isfinite(d))
    k = cKDTree(edge).query(points[near, :2])[1]
    beyond = ((points[near, :2] - edge[k]) * away[k]).sum(1)
    own = beyond > -0.5
    return near[own], road.s[k[own]], beyond[own], level[k[own]]


def carve(road, rows, points):
    out = np.array(points, float)
    given = [row for row in rows if row["kind"] == "wall" and row.get("size")]
    for side in ("left", "right"):
        spots, s, beyond, level = alongside(road, side, out)
        high = out[spots, 2] - level
        for row in given:
            if row["side"] != side:
                continue
            size = numbers(row)
            near = (s >= row["start"]) & (s <= row["end"])
            height = crest(row, rows, s) if len(size) > 2 else np.full(len(s), size[0])
            gap = numbers(row, 2.0, GAP)[1]
            band = gap + BATTER * height + CAP
            flat, slope = (TERRACE, BANK) if landing(rows, row) else (STEP_FLAT, STEEP)
            alone = ~stepped(rows, row, s, height)
            if not landing(rows, row):
                low = np.flatnonzero(near & alone & (beyond < band + FILLED + 1))
                high[low] = np.maximum(high[low], filled(rows, row, s[low], beyond[low], high[low], height[low], band[low]))
            cap = np.full(len(s), np.inf)
            cap = np.where(near & (beyond > 0.1) & (beyond < band), -0.03 - 0.27 * (beyond > gap), cap)
            cap = np.where(near & (beyond <= 0.1) & (high > 0.25), 0.0, cap)
            cap = np.where(near & alone & (beyond >= band), height + np.maximum(beyond - band - flat, 0) * slope - 0.05, cap)
            high = np.minimum(high, cap)
        clear = ~walled(rows, side, s) & ((beyond > 0.1) | (high > 0.25))
        high = np.where(clear, np.minimum(high, beside(rows, side, s, beyond) - 0.05), high)
        changed = high != out[spots, 2] - level
        out[spots[changed], 2] = (level + high)[changed]
    d, i = cKDTree(road.centre).query(out[:, :2])
    across = (road.left[i] - road.right[i]) / road.width[i][:, None]
    shift = ((out[:, :2] - road.centre[i]) * across).sum(1)
    beyond = abs(shift) - road.width[i] / 2
    for row in rows:
        if row["kind"] == "stairs":
            near, top = (rise_cut if row["style"].startswith("up/") else stair_cut)(road, row, road.s[i], beyond, shift > 0)
            near &= d < 15
            out[near, 2] = np.minimum(out[near, 2], top[near])
    return out


def wall_fronts(road, rows, flat=1.5):
    walls = [row for row in rows if row["kind"] == "wall" and row.get("size")]
    tree = cKDTree(road.centre)

    def keep(spots):
        spots = np.asarray(spots, float)
        d, i = tree.query(spots)
        across = (road.left[i] - road.right[i]) / road.width[i][:, None]
        shift = ((spots - road.centre[i]) * across).sum(1)
        beyond = abs(shift) - road.width[i] / 2
        out = np.zeros(len(spots), bool)
        for row in walls:
            given = numbers(row)
            height = crest(row, rows, road.s[i]) if len(given) > 2 else np.full(len(spots), given[0])
            gap = given[1] if len(given) > 2 else GAP
            near = (d < 15) & (road.s[i] >= row["start"]) & (road.s[i] <= row["end"]) & ((shift > 0) == (row["side"] == "left"))
            out |= near & (beyond > 0.1) & (beyond < gap + BATTER * height + CAP + flat)
        return out

    return keep


def flight(road, row):
    wide, gap, high, entry, first, face = numbers(row, 1.2, 1.3, 2.0, -1.0, 0.0, GAP)[:6]
    level = road.heights.mean(1)
    mouth = row["start"] if entry > 0 else row["end"]
    foot = mouth + entry
    low = float(np.interp(foot, road.s, level))
    top = float(np.interp(head(row), road.s, level)) + high
    return {"wide": wide, "gap": gap, "face": face, "mouth": mouth, "foot": foot, "head": head(row), "low": low, "top": top, "first": float(np.interp(mouth, road.s, level)) + (first or high)}


def climb(f, s):
    return f["low"] + (f["top"] - f["low"]) * np.clip((np.asarray(s, float) - f["foot"]) / (f["head"] - f["foot"]), 0, 1)


def crown(f, s):
    return np.interp(s, sorted((f["mouth"], f["head"])), (f["first"], f["top"]) if f["mouth"] < f["head"] else (f["top"], f["first"]))


def stair_cut(road, row, s, beyond, left):
    f = flight(road, row)
    deep = f["gap"] + f["wide"]
    before, after = (1.2, 0.1) if f["mouth"] < f["head"] else (0.1, 1.2)
    near = (s >= row["start"] - before) & (s <= row["end"] + after) & (left == (row["side"] == "left")) & (beyond > 0.1) & (beyond < deep + 1.5)
    rise = climb(f, s) - 0.3
    within = (s >= row["start"]) & (s <= row["end"])
    level = np.minimum(np.interp(s, road.s, road.heights.mean(1)) - 0.03, rise)
    behind = np.where(within, deep + 0.35, f["face"] + BATTER * (f["first"] - f["low"]) + CAP - 0.1)
    return near, np.where(beyond < np.where(within, deep - 0.3, behind), level, np.where(beyond < behind, rise, crown(f, s) - 0.05))


def rise_cut(road, row, s, beyond, left):
    high, run, gap = numbers(row, 1.4, 2.0, GAP)[:3]
    near = (s >= row["start"] - 0.6) & (s <= row["end"] + 0.6) & (left == (row["side"] == "left")) & (beyond > 0.1) & (beyond < gap + run + 0.6)
    return near, np.interp(s, road.s, road.heights.mean(1)) + high * np.clip((beyond - gap) / run, 0, 1) - 0.35


def rise(road, row, origin=ORIGIN):
    high, run, gap = numbers(row, 1.4, 2.0, GAP)[:3]
    _, tread, cheek = (row["style"].split("/") + ["concrete", "concrete"])[:3]
    path, facing, s = line(road, row["side"], row["start"] - 2.0, row["end"] + 2.0, 0.0, origin)
    ends = [np.array([np.interp(at, s, path[:, j]) for j in range(3)]) for at in (row["start"], row["end"])]
    way = (ends[1] - ends[0]) * [1, 0, 1]
    wide = float(np.linalg.norm(way))
    way /= wide
    out = np.cross(way, UP)
    out = -out if out @ facing[len(facing) // 2] > 0 else out
    base = min(ends[0][1], ends[1][1])
    middle = (ends[0] + ends[1]) / 2 * [1, 0, 1]
    count = max(round(high / 0.19), 1)
    step, depth = high / count, run / count
    blocks = [box(middle + UP * (base - 0.5) + out * (gap + (k + 0.5) * depth), way, (wide, step * (k + 1) + 0.5, depth + 0.02)) for k in range(count)]
    blocks.append(box(middle + UP * (base - 0.5) + out * (gap / 2 + 0.04), way, (wide, 0.49, gap + 0.06)))
    blocks.append(box(middle + UP * (base + high - 0.5) + out * (gap + run + 0.6), way, (wide, 0.5, 1.2)))
    sides = []
    for end in ends:
        low, top = end[1] - 0.5, end[1] + high
        reach = [(gap - 0.14, low), (gap + BATTER * high, top), (gap + run + 1.2, top), (gap + run + 1.2, low)]
        corners = [np.array([end[0], 0.0, end[2]]) + out * d + UP * y for d, y in reach]
        sides.append(quad(corners, [(d / TILE, -y / TILE) for d, y in reach]))
    made = {cheek: join(sides)}
    made[tread] = join([made[tread], *blocks]) if tread in made else join(blocks)
    return made


def stairs(road, row, origin=ORIGIN):
    if row["style"].startswith("up/"):
        return rise(road, row, origin)
    f = flight(road, row)
    looks = row["style"].split("/")
    style, back, edging = looks[0], looks[1] if len(looks) > 1 else "blocks", looks[2] if len(looks) > 2 else "concrete"
    wide, gap, face, low, top = f["wide"], f["gap"], f["face"], f["low"], f["top"]
    path, facing, s = line(road, row["side"], row["start"] - 2.0, row["end"] + 2.0, 0.0, origin)

    def spot(at, out, high=None):
        p = np.array([np.interp(at, s, path[:, j]) for j in range(3)])
        look = np.array([np.interp(at, s, facing[:, j]) for j in range(3)])
        look /= np.linalg.norm(look)
        p = p - look * out
        return (p if high is None else np.array([p[0], high, p[2]])), look, np.cross(look, UP)

    count = max(round((top - low) / 0.19), 1)
    tread = (f["head"] - f["foot"]) / count
    steps = []
    for k in range(count):
        p, _, way = spot(f["foot"] + (k + 0.5) * tread, gap + wide / 2, low - 0.5)
        steps.append(box(p, way, (abs(tread) + 0.02, (top - low) * (k + 1) / count + 0.5, wide)))
    p, _, way = spot((f["mouth"] + f["foot"]) / 2, (gap + wide) / 2 + 0.05, low - 0.5)
    steps.append(box(p, way, (abs(f["foot"] - f["mouth"]) + 0.04, 0.52, gap + wide - 0.1)))

    stations = np.unique(np.r_[np.arange(row["start"], row["end"], 0.25), row["end"]])
    rim = np.array([spot(at, gap + wide, low - 0.5)[0] for at in stations])
    look = np.array([spot(at, 0.0)[1] for at in stations])
    lift = UP * (crown(f, stations) - low + 0.5)[:, None]
    wall = [towards(strip(rim, np.zeros(3), lift), np.repeat(look, 2, axis=0)), towards(strip(rim, lift, lift - look * 0.4), UP), towards(strip(rim - look * 0.4, np.zeros(3), lift), -np.repeat(look, 2, axis=0))]
    a = spot(f["mouth"], gap + wide + 0.02, low - 0.5)[0]
    tall = f["first"] - low + 0.5
    lean = BATTER * (tall - 0.5)
    b = spot(f["mouth"], face - min(0.5 * BATTER, face - 0.03), low - 0.5)[0]
    brink = spot(f["mouth"], face + lean, low - 0.5 + tall)[0]
    span = float(np.linalg.norm(a - b))
    inward = (spot(f["foot"], 0.0)[0] - spot(f["mouth"], 0.0)[0]) * [1, 0, 1]
    end = quad([b, brink, a + UP * tall, a], ((0, 0), ((span - float(np.linalg.norm(a + UP * tall - brink))) / TILE, -tall / TILE), (span / TILE, -tall / TILE), (span / TILE, 0)))
    wall.append((end[0] + inward / np.linalg.norm(inward) * 0.02, *end[1:]))

    along = np.unique(np.r_[np.arange(*sorted((f["foot"], f["head"])), 0.25), f["foot"], f["head"]])
    ridge = np.minimum(climb(f, along) + PARAPET, top)
    ground = np.array([spot(at, face)[0] for at in along])
    look = np.array([spot(at, 0.0)[1] for at in along])
    tall = (ridge - ground[:, 1])[:, None]
    foot = look * min(0.5 * BATTER, face - 0.03) - UP * 0.5
    brow = UP * tall - look * BATTER * tall
    inner = np.array([spot(at, gap, h)[0] for at, h in zip(along, ridge)]) - ground
    each = np.repeat(look, 2, axis=0)
    wing = [towards(strip(ground, foot, brow), each)]
    cope = [towards(strip(ground, brow, inner), UP), towards(strip(ground, inner, inner - UP * (tall + 0.5)), -each)]
    k = int(np.argmin(abs(along - f["foot"])))
    corners = [ground[k] + foot[k], ground[k] + brow[k], ground[k] + inner[k], ground[k] + inner[k] - UP * (tall[k, 0] + 0.5)]
    cope.append(quad(corners, double=True))
    made = {}
    for name, parts in ((back, wall + wing), (edging, cope), (style, steps)):
        made.setdefault(name, []).extend(parts)
    return {name: join(parts) for name, parts in made.items()}


def reach(row, s):
    deep, *turns = numbers(row, 3.0)
    if turns:
        return np.interp(s, turns[::2], turns[1::2])
    return deep * np.clip(np.minimum(s - row["start"], row["end"] - s) / 3.0 + 0.15, 0, 1)


def pulloffs(road, rows):
    out = []
    for row in rows:
        if row["kind"] != "pulloff":
            continue
        edge, n, _ = outward(road, row["side"])
        k = np.flatnonzero((road.s >= row["start"]) & (road.s <= row["end"]))
        far = edge[k] + n[k] * reach(row, road.s[k])[:, None]
        out.append({"name": "pulloff", "polygon": np.vstack([edge[k] - n[k] * 0.05, far[::-1]]), "z": None, "look": row["style"] or "dirt"})
    return out


def level_off(road, rows, points, soft=1.5, fall=0.03):
    out = np.array(points, float)
    d, i = cKDTree(road.centre).query(out[:, :2])
    across = (road.left[i] - road.right[i]) / road.width[i][:, None]
    shift = ((out[:, :2] - road.centre[i]) * across).sum(1)
    beyond = abs(shift) - road.width[i] / 2
    for row in rows:
        if row["kind"] not in ("pulloff", "bench"):
            continue
        left = row["side"] == "left"
        deep, blend = reach(row, road.s[i]), 0.5 if len(numbers(row, 3.0)) > 1 else soft
        beside = (d < 20) & (road.s[i] >= row["start"]) & (road.s[i] <= row["end"]) & ((shift > 0) == left)
        close = np.flatnonzero(beside & (beyond > -3.0) & (beyond < deep + blend))
        past, brink = beyond.copy(), road.heights[i, -1 if left else 0]
        if len(close):
            edge, away, z = outward(road, row["side"])
            line = dense_edge(np.c_[edge, z, away], 0.1)
            gap, j = cKDTree(line[:, :2]).query(out[close, :2])
            brink[close] = line[j, 2]
            off = (beyond[close] <= 0) & (((out[close, :2] - line[j, :2]) * line[j, 3:]).sum(1) > 0.02)
            past[close[off]] = gap[off]
        near = beside & (past > 0) & (past < deep + blend)
        level = brink - 0.02 - fall * past
        share = np.clip((deep + blend - past) / blend, 0, 1)
        out[near, 2] = (level * share + out[:, 2] * (1 - share))[near]
    return out


def footing(feet, base, dem, origin=ORIGIN, sink=0.8):
    if dem is None:
        return feet + UP * base, np.full(len(feet), 0.3 if base else 1.0)
    land = dem.sample(feet[:, 0] + origin[0], origin[1] - feet[:, 2])
    land = np.where(np.isfinite(land), land, feet[:, 1])
    stand = feet[:, 1] + base if base else land
    lowest = np.minimum(stand, land) if not base else np.minimum.reduce([stand, land, feet[:, 1] - 0.35])
    return np.c_[feet[:, 0], stand, feet[:, 2]], stand - lowest + sink


def fence(road, side, start, end, high=1.2, base=0.0, gap=GAP, origin=ORIGIN, dem=None):
    path, _, _ = line(road, side, start, end, gap, origin)
    feet, bury = footing(hardware.spread(path, 2.0), base, dem, origin)
    bars = [hardware.round_post(foot, high, bury=deep) for foot, deep in zip(feet, bury)]
    mesh = []
    for a, b in pairwise(feet):
        mesh.append(hardware.panel(a, b, 0.05, high - 0.03))
        bars += [hardware.rod(a + UP * h, b + UP * h, 0.017, 8) for h in (0.05, high - 0.03)]
    return {"chain": join(mesh), "steel": join(bars)}


def picket(road, side, start, end, high=1.6, base=0.0, gap=GAP, origin=ORIGIN):
    path, _, _ = line(road, side, start, end, gap, origin)
    feet = hardware.spread(path, 0.14) + UP * base
    posts = hardware.spread(path, 2.4) + UP * base
    bars = [hardware.rod(foot + UP * 0.08, foot + UP * (high - 0.04), 0.011, 4) for foot in feet]
    bars += [hardware.rod(a + UP * h, b + UP * h, 0.022, 6) for a, b in pairwise(posts) for h in (0.1, high * 0.55, high - 0.06)]
    bars += [box(foot, posts[-1] - posts[0], (0.07, high, 0.07)) for foot in posts]
    beam = [slab(a, b, 0.3, 0.22) for a, b in pairwise(posts)]
    return {"v_tin_dark": join(bars), "concrete": join(beam)}


def slab(a, b, high, deep):
    along = b - a
    flat = np.array([along[0], 0.0, along[2]])
    side = np.cross(UP, flat / np.linalg.norm(flat)) * deep / 2
    corners = [a - side, b - side, b + side, a + side]
    low, top = [c - UP * high for c in corners], [c + UP * 0.02 for c in corners]
    faces = [quad([low[i], low[(i + 1) % 4], top[(i + 1) % 4], top[i]], double=True) for i in range(4)]
    return join([*faces, quad(top, double=True)])


def bridge_rail(road, side, start, end, colour, high=1.0, origin=ORIGIN):
    path, _, s = line(road, side, start, end, 0.2, origin)
    up = np.array([0.0, 1.0, 0.0])
    parts = [pipe(path + up * high * k, r, 8) for k, r in ((1.0, 0.06), (0.66, 0.035), (0.34, 0.035))]
    for d in np.linspace(s[0], s[-1], max(int((s[-1] - s[0]) / 2.0) + 1, 2)):
        foot = np.array([np.interp(d, s, path[:, j]) for j in range(3)])
        parts.append(tube([foot - up * 0.3, foot + up * high], [0.055, 0.055], 8))
    return {f"paint_{colour}": join(parts)}


def lamp(base, reach):
    up, reach = np.array([0.0, 1.0, 0.0]), reach / np.linalg.norm(reach)
    side, a = np.cross(up, reach), np.linspace(0, 2 * np.pi, 13)
    rows = []
    for t, wide, high in ((0.0, 0.035, 0.035), (0.12, 0.07, 0.06), (0.3, 0.12, 0.075), (0.52, 0.13, 0.07), (0.66, 0.08, 0.045), (0.72, 0.01, 0.01)):
        rows.append(base + reach * t + np.cos(a)[:, None] * side * wide + np.sin(a)[:, None] * up * high)
    p = np.array(rows)
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    if (n[2] * (p[2] - p[2].mean(0))).sum() < 0:
        n = -n
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]])
    q, n = p.reshape(-1, 3), n.reshape(-1, 3)
    if (np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]) * n[t[:, 0]]).sum() < 0:
        t = t[:, ::-1]
    return q, np.full((len(q), 2), 0.5), n, t


def lens(base, reach, count=16):
    up, reach = np.array([0.0, 1.0, 0.0]), reach / np.linalg.norm(reach)
    side, a = np.cross(up, reach), np.linspace(0, 2 * np.pi, count, endpoint=False)
    middle = base + reach * 0.41 - up * 0.098
    rim = middle + np.cos(a)[:, None] * reach * 0.2 + np.sin(a)[:, None] * side * 0.105 + up * 0.02
    p = np.vstack([middle, rim])
    k = np.arange(count)
    t = np.c_[np.zeros(count, int), 1 + k, 1 + (k + 1) % count]
    if np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])[1] > 0:
        t = t[:, ::-1]
    return p, np.full((len(p), 2), 0.5), np.tile(-up, (len(p), 1)), t


def pole(road, s, side, style="concrete", gap=0.6, origin=ORIGIN):
    foot, facing, _ = stand(road, s, side, gap, origin)
    up = np.array([0.0, 1.0, 0.0])
    kind = "cedar_bark" if "wood" in style else "concrete"
    made = {kind: tube([foot - up, foot + up * POLE_HIGH], [0.16, 0.1], 12, (1.0, 3.0))}
    steel = [box(foot + up * 7.6, facing, (1.5, 0.08, 0.08)), box(foot + up * 6.55, facing, (0.3, 0.06, 0.06))]
    if "lamp" in style:
        arm = [foot + up * 4.6, foot + up * 5.0 + facing * 0.25, foot + up * 5.2 + facing * 0.8]
        steel.append(pipe(arm, 0.03))
        steel += [tube([foot + up * h, foot + up * (h + 0.05)], [0.15, 0.15], 12) for h in (4.45, 4.7)]
        made["paint_white"] = lamp(arm[-1], facing + up * 0.12)
        made["lamp_glow"] = lens(arm[-1], facing + up * 0.12)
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
            parts.append(pipe(p * (1 - t) + q * t - up * sag * 4 * t * (1 - t), 0.012, 4))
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
    if picture.startswith("diamond"):
        middle = sum(corners) / 4
        half = wide / np.sqrt(2)
        corners = [middle - up * half, middle + right * half, middle + up * half, middle - right * half]
    front = quad(corners, double=False)
    if front[2][0] @ look < 0:
        front = quad([corners[k] for k in (1, 0, 3, 2)], double=False)
    back = quad([c - look * 0.02 for c in (front[0][1], front[0][0], front[0][3], front[0][2])], double=False)
    if picture.startswith("round"):
        middle = sum(corners) / 4
        front, back = disc(middle, look, wide / 2), disc(middle - look * 0.02, -look, wide / 2)
    legs = [0.0] if wide < 0.7 else [-wide * 0.38, wide * 0.38]
    posts = [tube([foot + right * x - up * 0.5, foot + right * x + up * (low + high)], [0.03, 0.03], 8) for x in legs]
    braces = [box(foot + right * x - look * 0.035 + up * (low + high * y), right, (wide * (0.62 if picture.startswith(("diamond", "round")) else 0.94), 0.035, 0.03)) for x in (0.0,) for y in (0.22, 0.74)]
    return {picture: front, "steel": join([*posts, *braces]), "signback": back}


def house(road, s, side, gap, wide, deep, high, colour="woodwall", roof="roofing", origin=ORIGIN, pad=None, flat=False):
    foot, facing, _ = stand(road, s, side, gap + deep / 2, origin)
    along = np.cross([0.0, 1.0, 0.0], facing)
    up = np.array([0.0, 1.0, 0.0])
    skirt = 4.0
    if pad is not None:
        foot[1], high, skirt = pad["z"], pad["eave"] - pad["z"], pad["z"] - pad["base"]
    body = box(foot, along, (wide, high, deep))
    under = box(foot - up * skirt, along, (wide + 0.06, skirt + 0.03, deep + 0.06))
    ridge = foot + up * (high + deep * 0.22)
    slopes, ends = [], []
    if flat:
        lid = box(foot + up * high, along, (wide + 0.3, 0.16, deep + 0.3))
        p, _, n, t = body
        across = np.where(abs(n @ along)[:, None] > 0.5, (p - foot) @ facing[:, None] + deep / 2, (p - foot) @ along[:, None] + wide / 2)
        return {colour: (p, np.c_[across / 3.6, -(p[:, 1] - foot[1]) / 2.7], n, t), roof: lid, "v_bunder": under}
    for sign in (1, -1):
        eave = foot + facing * sign * (deep / 2 + 0.5) + up * (high - 0.1)
        c = [eave - along * (wide / 2 + 0.4), eave + along * (wide / 2 + 0.4), ridge + along * (wide / 2 + 0.4), ridge - along * (wide / 2 + 0.4)]
        slopes.append(quad(c, uv=np.array([(0, 1), (wide / 2, 1), (wide / 2, 0), (0, 0)]) / 1.5))
        tip = foot + along * sign * wide / 2
        c = [tip - facing * deep / 2 + up * high, tip + facing * deep / 2 + up * high, tip + up * (high + deep * 0.22), tip + up * (high + deep * 0.22)]
        ends.append(gable(c[0], c[1], c[2]))
    p, _, n, t = body
    across = np.where(abs(n @ along)[:, None] > 0.5, (p - foot) @ facing[:, None] + deep / 2, (p - foot) @ along[:, None] + wide / 2)
    uv = np.c_[across / 3.6, -(p[:, 1] - foot[1]) / 2.7]
    return {colour: join([(p, uv, n, t), *ends]), roof: join(slopes), "v_bunder": under}


def gable(a, b, c):
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    p, uv = np.array([a, b, c]), np.array([[0.0, 0.0], [1.0, 0.0], [0.5, -0.4]])
    return join([(p, uv, np.tile(n, (3, 1)), np.array([[0, 1, 2]])), (p, uv, np.tile(-n, (3, 1)), np.array([[0, 2, 1]]))])


def in_house(road, rows, spots, margin=1.2):
    out = np.zeros(len(spots), bool)
    _, j = cKDTree(road.centre).query(spots)
    for row in rows:
        if row["kind"] == "clearing":
            edge, n, _ = outward(road, row["side"])
            away = ((np.asarray(spots) - edge[j]) * n[j]).sum(1)
            out |= (road.s[j] >= row["start"]) & (road.s[j] <= row["end"]) & (away > 0) & (away < numbers(row, 20.0)[0])
        if row["kind"] != "house":
            continue
        gap, wide, deep = numbers(row, 1.5, 8.0, 5.0)[:3]
        i = int(np.argmin(abs(road.s - row["start"])))
        edge, n, _ = outward(road, row["side"])
        d = np.asarray(spots) - (edge[i] + n[i] * (gap + deep / 2))
        out |= (abs(d @ n[i]) < deep / 2 + margin) & (abs(d @ [-n[i, 1], n[i, 0]]) < wide / 2 + margin)
    return out


def braces(feet, high):
    out = []
    for foot, towards in ((feet[0], feet[1]), (feet[-1], feet[-2])):
        way = hardware.unit(towards - foot)
        top, toe = foot + UP * high * 0.7 + way * 0.07, foot + way * (0.07 + high * 0.55) - UP * 0.15
        out.append(hardware.rod(top, toe, 0.03, 8, ground=foot[1]))
    return out


def rockfall(road, side, start, end, high=4.0, base=0.0, gap=GAP, net=True, origin=ORIGIN, dem=None):
    path, facing, _ = line(road, side, start, end, gap, origin)
    feet, bury = footing(hardware.spread(path - facing * 0.09, 3.0), base, dem, origin)
    looks = facing[np.linspace(0, len(facing) - 1, len(feet)).round().astype(int)]
    steel = [hardware.h_post(foot, look, high, bury=deep) for foot, look, deep in zip(feet, looks, bury)]
    wire = feet - looks * (hardware.H_SIZE / 2 + hardware.ROPE)
    heights = np.arange(0.3, high + 0.01, 0.3)
    mesh = []
    for a, b, look in zip(wire, wire[1:], looks):
        way = hardware.unit(b - a)
        behind = np.cross(way, UP) * np.sign(-(np.cross(way, UP) @ look))
        steel += [hardware.rod(a + UP * h, b + UP * h, hardware.ROPE, 5) for h in heights]
        bar = (a + b) / 2 + UP * (heights[0] + heights[-1]) / 2 - behind * (hardware.ROPE + 0.003)
        steel.append(hardware.block(bar, (way, UP, behind), (0.045, heights[-1] - heights[0] + 0.1, 0.006), (0.4, 0.3)))
        if net:
            mesh.append(hardware.panel(a, b, 0.0, high, behind * (hardware.ROPE + 0.004)))
    return {**({"chain": join(mesh)} if net else {}), "steel_old": join(steel + braces(feet, high))}


def shoulder(road, side, start, end, wide=0.7, deep=0.8, origin=ORIGIN):
    path, facing, _ = line(road, side, start, end, 0.0, origin)
    up = np.array([0.0, 1.0, 0.0])
    near, far = -facing * 0.02 + up * 0.015, up * 0.03 - facing * wide
    return {"concrete": join([
        towards(strip(path, near, far), up),
        towards(strip(path, near - up * 0.3, near), np.repeat(facing, 2, axis=0)),
        towards(strip(path, far, far - up * deep), -np.repeat(facing, 2, axis=0)),
    ])}


def wall_face(rows, s, side, high):
    walls = [row for row in rows if row["kind"] == "wall" and row.get("size")]
    for row in sorted(walls, key=lambda row: numbers(row, 2.0, GAP)[1]):
        if row["side"] != side or not row["start"] <= s <= row["end"]:
            continue
        gap = numbers(row, 2.0, GAP)[1]
        tall = float(crest(row, rows, s))
        high = min(high, max(tall - 0.45, 0.4))
        inward = min(0.5 * BATTER, gap - 0.03)
        slope = (inward + BATTER * tall) / (tall + 0.5)
        return gap - inward + slope * (high + 0.5) - 0.03, high, float(np.degrees(np.arctan(slope)))
    return None


def wall_parts(road, row, rows=()):
    if not row.get("size"):
        return {}
    tall, gap = numbers(row, 2.0, GAP)[:2]
    capped = row["style"] in CAPPED
    made = revetment(road, row["side"], row["start"], row["end"], tall, gap, profile=lambda s: crest(row, rows, s), cap=capped, turn=turned(row))
    return {row["style"]: made[0], "concrete": made[1]} if capped else {row["style"]: made}


def fence_parts(road, row, dem=None):
    if row["style"] in ("rockfall", "wires"):
        return rockfall(road, row["side"], row["start"], row["end"], *numbers(row, 4.0, 0.0, GAP)[:3], net=row["style"] == "rockfall", dem=dem)
    if row["style"] == "picket":
        return picket(road, row["side"], row["start"], row["end"], *numbers(row, 1.6, 0.0, GAP))
    return fence(road, row["side"], row["start"], row["end"], *numbers(row, 1.2, 0.0, GAP), dem=dem)


def board_parts(road, row):
    picture, _, face = row["style"].partition("/")
    return board(road, row["start"], row["side"], picture, *numbers(row, 0.45, 1.5, 0.5, 0.6), face or "up")


def house_parts(road, row, pad=None):
    colour, roof, shape = (row["style"].split("/") + ["", ""])[:3]
    return house(road, row["start"], row["side"], *numbers(row, 1.5, 8.0, 5.0, 3.0), colour or "woodwall", roof or "roofing", pad=pad, flat=shape == "flat")


PARTS = {
    "wall": wall_parts,
    "fence": fence_parts,
    "shoulder": lambda road, r: shoulder(road, r["side"], r["start"], r["end"], *numbers(r, 0.7, 0.8)),
    "railing": lambda road, r: bridge_rail(road, r["side"], r["start"], r["end"], r["style"], *numbers(r, 1.0)),
    "pole": lambda road, r: pole(road, r["start"], r["side"], r["style"], *numbers(r, 0.6)),
    "manhole": lambda road, r: manhole(road, r["start"], *numbers(r, 0.0)),
    "drum": lambda road, r: drum(road, r["start"], r["side"], *numbers(r, 0.5)),
    "board": board_parts,
    "house": house_parts,
    "stairs": stairs,
}
