import numpy as np
from PIL import Image
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    median_filter,
    sobel,
    uniform_filter1d,
)
from scipy.spatial import cKDTree

from .grid import ORIGIN
from .mesh import dense_edge, inside_road, to_track
from .roadside import kept, left_open, outward, seen_rails, spans, valley_side
from .scenery import join
from .street import STEEP, beside, pipe, reach
from .walls import SIZE, blotch, greyed, load, mossed, net, ramp

STEP = 0.15
REACH = np.arange(0.3, 10.01, STEP)
SHELF = 0.3
SETBACK = 0.08
TILE = 3.0
LIFT = 0.1
LOW = 0.25
ABRUPT = 0.8
UP = np.array([0.0, 1.0, 0.0])
BACK = 0.35
BEHIND = 0.3
BEYOND = 0.3
EVEN = 4.0
SHORTEST = 10
CLEAR = 10
VERGE = 1.1
RAIL_ROOM = 0.9
COPING = (0.4, 0.1, 0.13)
LEAN = (0.18, 0.5)
STUB = 0.3
HOLLOW = 0.35
TOE_BACK = 0.12
END = 0.1
CUT = 3.0
BLEND = 3.0
BEHIND_JOIN = 0.25
TRUNK_ROOM = 0.6
RISER = 3.0
BANKED = 8.0
BURIED = 0.6
FADE = 2.5
RETURN = 3.0
SUNK = 0.35
ASIDE = 1.2
SKINS = {
    "net": {"foot": 0.0, "rough": 0.13, "look": "rockface", "least": 1.0},
    "footed": {"foot": 0.7, "rough": 0.13, "look": "rockface"},
    "frame": {"foot": 0.7, "rough": 0.11, "look": "rockface", "beams": True},
    "lowframe": {"foot": 0.0, "rough": 0.11, "look": "rockface", "beams": True, "grid": (1.5, 0.75, 0.24, 0.15, 1.75)},
    "lattice": {"foot": 0.0, "rough": 0.0, "look": "footwall", "straight": True, "beams": True, "grid": (2.4, 1.9, 0.36, 0.22)},
    "mosswall": {"foot": 0.0, "rough": 0.0, "look": "footwall", "straight": True},
    "mortar": {"foot": 0.0, "rough": 0.07, "look": "shotcrete"},
    "concrete": {"foot": 0.0, "rough": 0.0, "look": "concrete", "straight": True, "cap": True},
    "blocks": {"foot": 0.0, "rough": 0.0, "look": "blocks", "straight": True, "cap": True},
    "mossblocks": {"foot": 0.0, "rough": 0.0, "look": "blocks", "straight": True},
    "masonry": {"foot": 0.0, "rough": 0.03, "look": "masonry", "straight": True},
}


CAP = {"lattice": 3.4, "masonry": 1.5, "blocks": 2.4, "concrete": 2.2, "mosswall": 2.6}


def asked(rows, row, along):
    out = np.full(len(along), np.nan)
    limits = [other for other in rows if other["kind"] == "height" and other["side"] == row["side"]]
    for other, beyond in [(o, 0.0) for o in limits] + [(o, 0.6) for o in limits]:
        given = [float(x) for x in other["size"].split(";")]
        inside = np.isnan(out) & (along >= other["start"] - beyond) & (along <= other["end"] + beyond)
        out[inside] = np.interp(along[inside], [other["start"], other["end"]], [given[0], given[-1]])
    return out


def footed(rows, row, along, first):
    out = np.array(first, float)
    for other in rows:
        if other["kind"] == "toe" and other["side"] == row["side"]:
            near, far = (float(x) for x in other["size"].split(";"))
            inside = (along >= other["start"]) & (along <= other["end"])
            gap = np.interp(along[inside], [other["start"], other["end"]], [near, far])
            out[inside] = (gap - REACH[0] + 0.25) / STEP
    return out


def past(line, away, spots):
    ends = dense_edge(np.c_[line, away], 0.05)
    _, i = cKDTree(ends[:, :2]).query(spots)
    return ((spots - ends[i, :2]) * ends[i, 2:]).sum(1) > 0


def reaching(rise, first, last, high):
    over = np.maximum.accumulate(rise, axis=1) >= high[:, None]
    met = over.any(axis=1)
    limit = gaussian_filter1d(np.where(met, over.argmax(axis=1), last).astype(float), 2.0, mode="nearest")
    return np.where(np.isfinite(high), np.maximum(limit, first + 1), last), met


def spread(rise, style):
    first, last, there = extent(rise, LOW)
    most = CAP.get(style)
    if most is None:
        return first, last, there
    rows = np.arange(len(rise))
    base = rise[rows, np.clip(first.astype(int), 0, rise.shape[1] - 1)]
    over = np.maximum.accumulate(rise, axis=1) - base[:, None] > most
    limit = np.where(over.any(axis=1), over.argmax(axis=1), rise.shape[1] - 1)
    limit = gaussian_filter1d(limit.astype(float), 2.0, mode="nearest")
    return first, np.maximum(np.minimum(last, limit), first + 1), there


def plain(style):
    return style.removesuffix("+net")


def netted(style):
    return style == "net" or style.endswith("+net")


def skinned(rows):
    return [r for r in rows if r["kind"] == "wall" and not r.get("size") and plain(r["style"]) in SKINS]


def toe(first):
    return np.maximum(REACH[0] + STEP * first - 0.25, SHELF + 0.02)


def profile(rise, first, last, straight, foot, top=None, lean=None):
    q = np.linspace(first, last, 48)
    t, h = REACH[0] + STEP * q, np.interp(q, np.arange(len(rise)), rise)
    if straight:
        t0, high = toe(first), h[-1] if top is None else top
        return np.linspace(t0, max(t[-1], t0 + 0.15) if lean is None else t0 + lean * (high + 0.3), 48), np.linspace(-0.3, high, 48)
    h = np.maximum(np.maximum.accumulate(h), foot)
    h[0] = max(foot, min(h[0], LOW)) if foot else h[0]
    if not foot:
        h = np.minimum(h, LOW + RISER * (t - t[0]))
    return t, h


def cover(road, dem, row, rows=()):
    kind = SKINS[plain(row["style"])]
    before = [o["end"] for o in skinned(rows) if o is not row and o["side"] == row["side"] and abs(o["end"] - row["start"]) < 1.5]
    start = min(row["start"], float(road.s[max(np.searchsorted(road.s, max(before), "right") - 1, 0)])) if before else row["start"]
    edge, away, level, rise, room = sections(road, dem, row["side"], start, row["end"], rows)
    if len(edge) < 4:
        return None
    first, last, there = spread(rise, row["style"])
    along = road.s[(road.s >= start) & (road.s <= row["end"])]
    high = asked(rows, row, along)
    last, met = reaching(rise, first, last, high)
    met = met & (last <= room - CLEAR)
    last = np.minimum(last, room - CLEAR)
    straight = bool(kind.get("straight"))
    there = there * ((last > first + 2) | (straight & met & (rise[:, 0] >= ABRUPT)))
    least = kind.get("least", kind["foot"] + STUB if kind["foot"] else 0)
    if least:
        there = there * (np.array([np.interp(b, np.arange(rise.shape[1]), r) for b, r in zip(last, rise)]) > least)
    top = np.array([np.interp(b, np.arange(rise.shape[1]), r) for b, r in zip(last, rise)])
    top = np.where(met, high, top)
    if straight:
        first, last, top = (gaussian_filter1d(v, EVEN, mode="nearest") for v in (first, last, top))
    else:
        last = gaussian_filter1d(last, EVEN, mode="nearest")
    if straight:
        first = footed(rows, row, along, first)
    last = np.maximum(last, first + 1)
    lean = gaussian_filter1d(np.clip((REACH[0] + STEP * last - toe(first)) / (np.maximum(top, 0.3) + 0.3), *LEAN), 3 * EVEN, mode="nearest") if straight else np.zeros(len(last))
    top, there, least, bank = tapered(rows, row, along, top, there)
    count = np.arange(len(there))
    on = there > 0.5 * np.clip(np.minimum(count, count[::-1]) / 3.0 + 0.2, 0, 1)
    runs = [(a, b) for a, b in np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])).reshape(-1, 2) if b - a >= min(SHORTEST, len(on))]
    return {"edge": edge, "away": away, "level": level, "rise": rise, "first": first, "last": last, "top": top, "lean": lean, "runs": runs, "count": len(on), "along": along, "least": least, "bank": bank}


def tapered(rows, row, along, top, there):
    least, bank = np.full(len(top), 0.3), np.zeros(len(top))
    for other in rows:
        if other["kind"] != "taper" or other["side"] != row["side"] or other["end"] <= along[0] or other["start"] >= along[-1]:
            continue
        zero, full = (other["end"], other["start"]) if other["style"] == "down" else (other["start"], other["end"])
        inside = (along >= other["start"]) & (along <= other["end"])
        share = np.clip((along - zero) / (full - zero), 0, 1)
        top = np.where(inside, np.minimum(top, share * np.interp(full, along, top)), top)
        least = np.where(inside, 0.02, least)
        there = np.where(inside, 1.0, there)
        bank = np.where(inside, float(other.get("size") or 0), bank)
    return top, there, least, bank


def meets(road, dem, row, rows, near, far):
    for other in skinned(rows):
        if other is row or other["side"] != row["side"] or abs(other[far] - row[near]) >= 1.5:
            continue
        found = cover(road, dem, other, rows)
        if found and any((a == 0) if far == "start" else (b == found["count"]) for a, b in found["runs"]):
            return True
    return False


def neighbour(road, dem, row, rows, near, far):
    for other in skinned(rows):
        if other is row or other["side"] != row["side"] or abs(other[far] - row[near]) >= 1.5 or not SKINS[plain(other["style"])].get("straight"):
            continue
        parts = layout(road, dem, other, rows)
        if parts:
            part, i = (parts[-1], -1) if far == "end" else (parts[0], 0)
            return part["t"][i], part["h"][i]
    return None


def flush(row, rows, near, far):
    return any(other is not row and other["side"] == row["side"] and abs(other[far] - row[near]) < 1.5 and SKINS[plain(other["style"])].get("straight") for other in skinned(rows))


def drawn_back(t, h, beside, from_start):
    count = np.arange(len(t)) if from_start else np.arange(len(t))[::-1]
    share = np.clip(1 - count * 0.5 / BLEND, 0, 1)
    share = share * share * (3 - 2 * share)
    shift = np.maximum(np.interp(h, beside[1], beside[0]) + BEHIND_JOIN * np.clip(h / 0.8, 0, 1) - t, 0)
    return t + shift * share[:, None]


def burial(count, joined):
    away = np.full(count, FADE)
    for met, line in ((joined[0], np.arange(count)), (joined[1], np.arange(count)[::-1])):
        if not met:
            away = np.minimum(away, line * 0.5)
    share = np.clip(1 - away / min(FADE, max(count * 0.125, 0.5)), 0, 1)
    return BURIED * share * share * (3 - 2 * share), away


def covered(road, dem, rows):
    return [part for row in skinned(rows) for part in layout(road, dem, row, rows)]


def uprooted(parts, spots):
    out = np.array(spots, float)
    for part in parts:
        edge, away, way = part["edge"], part["away"], part["way"]
        _, i = cKDTree(edge + away * (part["t"][:, -1:] / 2)).query(out)
        off = out - edge[i]
        across, along = (off * away[i]).sum(1), abs((off * way[i]).sum(1))
        crest = part["t"][i, -1]
        on = (along < 0.6) & (across > part["front"][i] - 0.3) & (across < crest + TRUNK_ROOM)
        out[on] += away[i[on]] * (crest[on] + TRUNK_ROOM + 0.1 - across[on])[:, None]
    return out


def footing(rise, first):
    front = np.maximum(REACH[0] + STEP * first - 0.24, SHELF - 0.04)
    at = np.round((front - REACH[0]) / STEP).astype(int)
    span = np.clip(at[:, None] + np.arange(-1, 4)[None], 0, rise.shape[1] - 1)
    return np.nan_to_num(np.take_along_axis(rise, span, 1)).min(1)


def grounded(rise, first, a, b):
    ground = footing(rise[a:b], first[a:b])
    solid = np.flatnonzero(ground > -HOLLOW)
    if len(solid) and solid[-1] - solid[0] >= SHORTEST:
        return a + int(solid[0]), a + int(solid[-1]) + 1
    return a, b


def layout(road, dem, row, rows=()):
    kind = SKINS[plain(row["style"])]
    found = cover(road, dem, row, rows)
    if not found:
        return []
    edge, away, level, rise, first, last, top, lean = (found[n] for n in ("edge", "away", "level", "rise", "first", "last", "top", "lean"))
    straight = bool(kind.get("straight"))
    out = []
    for a, b in found["runs"]:
        whole = (a == 0, b == found["count"])
        if kind["foot"] or kind.get("least"):
            a, b = grounded(rise, first, a, b)
            whole = (whole[0] and a == 0, whole[1] and b == found["count"])
        joined = tuple(bool(at) and meets(road, dem, row, rows, near, far) for at, near, far in ((whole[0], "start", "end"), (whole[1], "end", "start")))
        hidden = tuple(met and (not straight or flush(row, rows, near, far)) for met, near, far in ((joined[0], "start", "end"), (joined[1], "end", "start")))
        lines = [profile(rise[i], first[i], last[i], straight, kind["foot"], max(top[i], found["least"][i]), lean[i] if straight else None) for i in range(a, b)]
        t, h = np.array([x[0] for x in lines]), np.array([x[1] for x in lines])
        toes = t[:, 0].copy()
        if not straight:
            h = np.minimum(h, np.maximum(beside(rows, row["side"], found["along"][a:b, None], t, within=True), kind["foot"]))
        for at, near, far in ((joined[0], "start", "end"), (joined[1], "end", "start")):
            adjoining = neighbour(road, dem, row, rows, near, far) if at and not straight else None
            if adjoining:
                t = drawn_back(t, h, adjoining, near == "start")
        bare = not straight and not kind["foot"] and not kind.get("beams")
        buried, away_from_end = burial(len(t), joined) if bare else (np.zeros(len(t)), None)
        if bare:
            low = away_from_end[:, None] * 1.6 + np.maximum(t - t[:, :1], 0) * 0.7 - LOW
            h = np.where(away_from_end[:, None] < FADE, np.minimum(h, low), h)
        t, h = t + buried[:, None], h - buried[:, None] * 0.5
        front = np.maximum(REACH[0] + STEP * first[a:b] - 0.24, SHELF - 0.04) if kind["foot"] or kind.get("least") else toes
        front = front + t[:, 0] - toes
        way = np.c_[-away[a:b, 1], away[a:b, 0]]
        way *= np.where((way * np.gradient(edge[a:b], axis=0)).sum(1) < 0, -1.0, 1.0)[:, None]
        out.append({"edge": edge[a:b], "away": away[a:b], "way": way, "level": level[a:b], "rise": rise[a:b], "first": first[a:b], "t": t, "h": h, "front": front, "joined": joined, "hidden": hidden, "bank": found["bank"][a:b], "bare": bare, "buried": buried})
    return out


def shelf(road, rows, dem):
    out = []
    for row in skinned(rows):
        edge, away, z = outward(road, row["side"])
        k = (road.s >= row["start"]) & (road.s <= row["end"])
        if k.sum() < 4:
            continue
        level = gaussian_filter1d(z, 2, mode="nearest")[k]
        out.append(dense_edge(np.c_[edge[k] + away[k] * SHELF, level]))
        for part in layout(road, dem, row, rows):
            edge, away, level, t, front = (part[n] for n in ("edge", "away", "level", "t", "front"))
            before = front - 0.05
            rising = returning(part)
            for x, cap in ((before, LOW), (front + BEHIND, -0.1)):
                natural = np.array([np.interp(v, REACH, r) for v, r in zip(x, part["rise"])])
                held = np.clip(natural, min(cap, 0), cap)
                out.append(dense_edge(np.c_[edge + away * x[:, None], level + held + rising * np.maximum(natural - held, 0)]))
            crest = edge + away * (t[:, -1] + BEHIND)[:, None]
            out.append(dense_edge(np.c_[crest, np.maximum(np.nan_to_num(dem.sample(*crest.T), nan=-1e9), level + part["h"][:, -1] - 0.1)]))
            for i, sign in ((0, -1.0), (-1, 1.0)):
                if part["joined"][i]:
                    continue
                reach = np.arange(front[i] + 0.2, t[i, -1] + 0.2, 0.4)
                for shift in (0.0, BEYOND):
                    line = edge[i] + part["way"][i] * sign * shift + away[i] * reach[:, None]
                    out.append(np.c_[line, dem.sample(*line.T)][np.isfinite(dem.sample(*line.T))])
    for row in rows:
        if row["kind"] != "wall" or not row.get("size"):
            continue
        front = toe_gap(row)
        edge, away, z = outward(road, row["side"])
        k = (road.s >= row["start"]) & (road.s <= row["end"])
        if front > 0.1 and k.sum() > 1:
            out.append(dense_edge(np.c_[edge[k] + away[k] * front, z[k] - 0.02]))
    return [line for line in out if len(line)]


def sections(road, dem, side, start, end, rows=()):
    edge, away, z = outward(road, side)
    k = np.flatnonzero((road.s >= start) & (road.s <= end))
    spots = edge[k][:, None] + away[k][:, None] * REACH[None, :, None]
    level = gaussian_filter1d(z, 2, mode="nearest")[k]
    rise = dem.sample(spots[..., 0], spots[..., 1]) - level[:, None]
    shut = np.maximum.accumulate(inside_road(road, spots.reshape(-1, 2)).reshape(rise.shape), axis=1)
    for column in range(1, rise.shape[1]):
        bad = ~np.isfinite(rise[:, column]) | shut[:, column]
        rise[bad, column] = rise[bad, column - 1]
    rise = np.nan_to_num(rise)
    for row in rows:
        if row["kind"] in ("pulloff", "bench") and row["side"] == side:
            deep = reach(row, road.s[k]) * ((road.s[k] >= row["start"]) & (road.s[k] <= row["end"]))
            cut = np.maximum(REACH[None] - deep[:, None], 0) * CUT
            rise = np.where(deep[:, None] > 0, np.minimum(rise, cut), rise)
    rise = gaussian_filter(rise, (2.0, 0.8), mode="nearest")
    return edge[k], away[k], level, rise, np.where(shut.any(axis=1), shut.argmax(axis=1), shut.shape[1] + CLEAR)


def extent(rise, low):
    grade = uniform_filter1d(np.gradient(rise, STEP, axis=1), 6, axis=1, mode="nearest")
    count = rise.shape[1]
    first, last, there = np.zeros(len(rise)), np.zeros(len(rise)), np.zeros(len(rise))
    for i, row in enumerate(rise):
        hit = np.flatnonzero(row[:22] >= low)
        if not len(hit):
            continue
        for a in hit:
            stop = np.flatnonzero((grade[i, a:] < 0.6) | (row[a:] > 8.0))
            b = a + (stop[0] if len(stop) else count - 1 - a)
            if row[b] - row[a] > 0.3:
                first[i], last[i], there[i] = 0 if row[0] >= ABRUPT else a, b, 1.0
                break
    if there.any():
        fill = np.flatnonzero(there > 0)
        first, last = (np.interp(np.arange(len(rise)), fill, v[fill]) for v in (first, last))
    size = min(9, len(rise) // 2 * 2 + 1)
    first, last = (gaussian_filter1d(median_filter(v, size, mode="nearest"), 2.0, mode="nearest") for v in (first, last))
    there = np.clip(gaussian_filter1d(there, 1.5, mode="nearest") * 1.6 - 0.3, 0, 1)
    fade = np.clip(np.minimum(np.arange(len(rise)), np.arange(len(rise))[::-1]) / 3.0 + 0.2, 0, 1)
    return first, np.maximum(last, first + 1), there * fade


def lower(points, part, free=None):
    edge, away, way, level, t, h, front = (part[n] for n in ("edge", "away", "way", "level", "t", "h", "front"))
    count = len(edge)
    reach = np.arange(0.1, t[:, -1].max() + BANKED, STEP)
    spots = (edge[:, None] + away[:, None] * reach[None, :, None]).reshape(-1, 2)
    low, high = spots.min(0) - 1, spots.max(0) + 1
    near = np.flatnonzero((points[:, 0] > low[0]) & (points[:, 0] < high[0]) & (points[:, 1] > low[1]) & (points[:, 1] < high[1]))
    if not len(near):
        return
    d, j = cKDTree(spots).query(points[near, :2], distance_upper_bound=0.9)
    near, j = near[np.isfinite(d)], j[np.isfinite(d)] // len(reach)
    best = np.full(len(near), np.inf)
    behind = past(edge + away * front[:, None], away, points[near, :2])
    first, last = (-0.75 if part["joined"][0] else END), (0.75 if part["joined"][1] else -END)
    rising = returning(part)
    for step in (-1, 0, 1):
        c = np.clip(j + step, 0, count - 1)
        off = points[near, :2] - edge[c]
        across, along = (off * away[c]).sum(1), (off * way[c]).sum(1)
        beside_it = (True if free is None else free[near]) & (abs(along) < 0.75) & ((c > 0) | (along > first)) & ((c < count - 1) | (along < last))
        ok = beside_it & behind & (across > front[c] + 0.2) & (across < t[c, -1] + 0.2)
        f = np.clip((across - BACK - t[c, 0]) / (t[c, -1] - t[c, 0]), 0, 1) * (t.shape[1] - 1)
        a = np.minimum(f.astype(int), t.shape[1] - 2)
        height = h[c, a] * (1 - (f - a)) + h[c, a + 1] * (f - a)
        cap = np.where(ok, level[c] + np.maximum(height - BACK, -0.4), np.inf)
        if part["bare"]:
            before = beside_it & (across > 0.05) & (across <= front[c] + 0.2)
            cap = np.where(before, np.minimum(cap, level[c] + LOW - 0.15), cap)
        above = across - t[c, -1] - 0.2
        bank = beside_it & (above >= 0) & (above < BANKED)
        cap = np.where(bank, np.minimum(cap, level[c] + h[c, -1] + above * np.where(part["bank"][c] > 0, part["bank"][c], STEEP)), cap)
        best = np.minimum(best, cap + rising[c] * np.maximum(points[near, 2] - cap, 0))
    points[near, 2] = np.minimum(points[near, 2], best)
    trimmed(points, part, free)


def returning(part):
    count = len(part["edge"])
    out = np.zeros(count)
    if part["bare"]:
        for met, line in ((part["joined"][0], np.arange(count)), (part["joined"][1], np.arange(count)[::-1])):
            if not met:
                share = np.clip(1 - (line - 1) * 0.5 / min(RETURN, max(count * 0.125, 0.5)), 0, 1)
                out = np.maximum(out, share * share * (3 - 2 * share))
    return out


def trimmed(points, part, free=None):
    if part["bare"]:
        return
    for i, sign in ((0, -1.0), (-1, 1.0)):
        if part["joined"][i] or part["bank"][i] > 0:
            continue
        off = points[:, :2] - part["edge"][i]
        out, across = (off * part["way"][i]).sum(1) * sign, (off * part["away"][i]).sum(1)
        t, h = part["t"][i], part["h"][i]
        near = (out > -END) & (out < h[-1] / ASIDE + 0.5) & (across > SHELF) & (across < t[-1] + BANKED)
        near &= True if free is None else free
        face = np.maximum(np.interp(across[near], t, h), 0.0) + np.maximum(across[near] - t[-1], 0) * STEEP
        points[near, 2] = np.minimum(points[near, 2], part["level"][i] + face + 0.02 + ASIDE * np.maximum(out[near], 0))


def banked_up(points, part):
    if not part["bare"] or not any(part["joined"]):
        return
    edge, away, way, level, front, h = (part[n] for n in ("edge", "away", "way", "level", "front", "h"))
    spots = edge + away * (front / 2)[:, None]
    gap, i = cKDTree(spots).query(points[:, :2], distance_upper_bound=1.2)
    near = np.flatnonzero(np.isfinite(gap))
    c = i[near]
    off = points[near, :2] - edge[c]
    across, along = (off * away[c]).sum(1), (off * way[c]).sum(1)
    last = len(edge) - 1
    inside = ((c > 0) | (along > -0.4)) & ((c < last) | (along < 0.4))
    share = np.where((c == 0) | (c == last), 0.6, 1.0)
    inside &= (part["joined"][0] & (c * 0.5 <= BLEND)) | (part["joined"][1] & ((last - c) * 0.5 <= BLEND))
    ok = inside & (part["buried"][c] < 0.2) & (front[c] > SHELF + SETBACK) & (across > SHELF + 0.02) & (across < front[c] + BEHIND + 0.05)
    k, c = near[ok], c[ok]
    height = share[ok] * np.maximum(h[c, 0] + 0.08, 0) * np.clip((across[ok] - SHELF) / (front[c] - SHELF - 0.05), 0, 1.3)
    points[k, 2] = np.maximum(points[k, 2], level[c] + height)


def sink(road, dem, rows, points, depth=0.7):
    out = np.array(points, float)
    count = np.arange(len(road.s))
    lines = [dense_edge(np.c_[edge, z, count], 0.1) for edge, z in ((road.left, road.heights[:, -1]), (road.right, road.heights[:, 0]))]
    both = np.concatenate(lines)
    gap, i = cKDTree(both[:, :2]).query(out[:, :2], distance_upper_bound=3.0)
    close = gap < VERGE
    left = i < len(lines[0])
    i = np.where(np.isfinite(gap), i, 0)
    brink = both[i, 2]
    along = road.s[both[i, 3].round().astype(int)]
    raising = []
    for row in skinned(rows):
        own = (left == (row["side"] == "left")) & (along > row["start"] - 2) & (along < row["end"] + 2)
        for part in layout(road, dem, row, rows):
            lower(out, part, ~close | own)
            raising.append(part)
    for part in raising:
        banked_up(out, part)
    for side, flag in seen_rails(road.s, valley_side(road, dem), rows).items():
        level = brink - 0.03 + np.maximum(gap - RAIL_ROOM, 0) * 3.0
        for start, end in spans(road.s, flag, open_at=left_open(road.s, side, rows), keep=kept(road.s, side, rows)):
            beside = np.isfinite(gap) & (left == (side == "left")) & (along > start - 0.5) & (along < end + 0.5)
            out[beside, 2] = np.minimum(out[beside, 2], level[beside])
    for row in rows:
        if row["kind"] == "wall" and row.get("size"):
            before = np.isfinite(gap) & (left == (row["side"] == "left")) & (along > row["start"] - 0.3) & (along < row["end"] + 0.3) & (gap < toe_gap(row) + 0.01)
            out[before, 2] = np.maximum(out[before, 2], brink[before] - 0.02)
    return out


def toe_gap(row):
    given = [float(x) for x in row["size"].split(";") if x]
    return (given[1] if len(given) > 1 else 0.3) - 0.17


def grid_mesh(points, uv, facing):
    rows, columns = points.shape[:2]
    normal = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    if (normal * facing).sum(-1).mean() < 0:
        normal = -normal
    i = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    p, n = points.reshape(-1, 3), normal.reshape(-1, 3)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    if (face * n[t].mean(1)).sum() < 0:
        t = t[:, ::-1]
    return p, uv.reshape(-1, 2), n, t


def run(path):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def ribbon(path, normal, wide, proud, sink=0.1, closed=False):
    way = np.gradient(path, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    side = np.cross(way, normal)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    u = run(path) / TILE
    foot = wide / 2 + 0.07
    lines = [path - side * foot - normal * sink, path - side * wide / 2 + normal * proud, path + side * wide / 2 + normal * proud, path + side * foot - normal * sink]
    v = np.cumsum([0, proud + sink, wide, proud + sink]) / TILE
    out = []
    for k, towards in ((0, -side), (1, normal), (2, side)):
        p = np.stack([lines[k], lines[k + 1]], 1)
        uv = np.stack([np.c_[u, np.full(len(u), v[k])], np.c_[u, np.full(len(u), v[k + 1])]], 1)
        points, uv, n, t = grid_mesh(p, uv, towards[:, None])
        n = n + 1.1 * np.repeat(normal, 2, axis=0)
        out.append((points, uv, n / np.linalg.norm(n, axis=1, keepdims=True), t))
    if closed:
        p = np.stack([lines[0], lines[3]], 1)
        uv = np.stack([np.c_[u, np.full(len(u), v[0])], np.c_[u, np.full(len(u), v[1])]], 1)
        out.append(grid_mesh(p, uv, -normal[:, None]))
        for i, j in ((0, 1), (-1, -2)):
            way = path[i] - path[j]
            ring = np.array([lines[k][i] for k in (0, 1, 3, 2)])
            marks = np.array([[[u[i], v[0]], [u[i], v[1]]], [[u[i] + (wide + 0.14) / TILE, v[0]], [u[i] + wide / TILE, v[1]]]])
            out.append(grid_mesh(ring.reshape(2, 2, 3), marks, (way / max(np.linalg.norm(way), 1e-9))[None, None]))
    return join(out)


def surface(part, origin, rows):
    count = len(part["edge"])
    points = np.zeros((count, rows, 3))
    length = np.zeros(count)
    for i in range(count):
        t, h = part["t"][i], part["h"][i]
        arc = np.r_[0, np.cumsum(np.hypot(np.diff(t), np.diff(h)))]
        length[i] = arc[-1]
        at = np.linspace(0, arc[-1], rows)
        t, h = np.interp(at, arc, t), np.interp(at, arc, h)
        points[i] = to_track(np.c_[part["edge"][i] + part["away"][i] * t[:, None], part["level"][i] + h], origin)
    return points, length


def tucked(points, uv, inward, joined=(False, False), shut=False, drop=0.6, reach=BEYOND):
    ends, marks = [], []
    for i, j, met, sign in ((0, 1, joined[0], -1.0), (-1, -2, joined[1], 1.0)):
        beyond = (points[i] - points[j]).mean(0) * [1, 0, 1]
        beyond /= max(np.linalg.norm(beyond), 1e-9)
        if shut and not met:
            ends.append(points[i] + inward[i] * 0.05 - UP * 0.02)
            marks.append(uv[i] + [sign * 0.05 / TILE, 0])
        else:
            deep = 0.6 if met else drop
            ends.append(points[i] + beyond * (0.0 if met else reach) + inward[i] * 0.8 - UP * deep)
            marks.append(uv[i] + [sign * (BEYOND if met else float(np.sqrt(reach**2 + 0.64 + deep**2))) / TILE, 0])
    return np.concatenate([ends[0][None], points, ends[1][None]]), np.concatenate([marks[0][None], uv, marks[1][None]])


def cheek(column, inward, floor, facing):
    low = column.copy()
    low[:, 1] = np.minimum(floor, column[:, 1] - 0.01)
    points = np.concatenate([column, low])
    uv = np.c_[(points - column[0]) @ inward, -points[:, 1]] / TILE
    n, r = len(column), np.arange(len(column) - 1)
    t = np.concatenate([np.c_[r, r + 1, n + r + 1], np.c_[r, n + r + 1, n + r]])
    return points, uv, np.tile(facing / max(np.linalg.norm(facing), 1e-9), (len(points), 1)), np.concatenate([t, t[:, ::-1]])


def cheeks(grid, inward, floor, joined):
    out = []
    for i, j, met in ((0, 1, joined[0]), (-1, -2, joined[1])):
        if not met:
            out.append(cheek(grid[i], inward[i], floor[i], (grid[i] - grid[j]).mean(0) * [1, 0, 1]))
    return out


def shell(skin, uv, inward, skirt, joined, shut=True, behind=0.0, drop=0.6, reach=BEYOND):
    top = skin[:, -1] + inward * 0.45 - UP * 0.35
    rows, marks = [skin, top[:, None]], [uv, uv[:, -1:] - [0, 0.5 / TILE]]
    if skirt:
        drop = 0.25 if behind else 0.6
        rows.insert(0, (skin[:, 0] + inward * behind - UP * drop)[:, None])
        marks.insert(0, uv[:, :1] + [0, drop / TILE])
    return tucked(np.concatenate(rows, 1), np.concatenate(marks, 1), inward, joined, shut, drop, reach)


def wall(road, dem, row, origin=ORIGIN, seed=0, tuck=True, rows=()):
    made = {}
    for number, part in enumerate(layout(road, dem, row, rows)):
        for name, mesh in piece(part, row, origin, seed + 37 * number, tuck).items():
            made.setdefault(name, []).append(mesh)
    return {k: join(v) for k, v in made.items()}


def bed(part, base=-0.3):
    return np.minimum(base, footing(part["rise"], part["first"]) - 0.3)


def piece(part, row, origin, seed, tuck=True):
    kind = SKINS[plain(row["style"])]
    edge, away, level = part["edge"], part["away"], part["level"]
    there = np.ones(len(edge))
    out3 = np.c_[away[:, 0], np.zeros(len(away)), -away[:, 1]]
    spacing = 0.3 if kind["rough"] else 0.8
    tallest = float((np.hypot(np.diff(part["t"], axis=1), np.diff(part["h"], axis=1)).sum(1)).max())
    rows = int(np.clip(np.ceil(tallest / spacing), 3, 40))
    points, length = surface(part, origin, rows)
    flat = grid_mesh(points, np.zeros((*points.shape[:2], 2)), -out3[:, None])
    normal = flat[2].reshape(points.shape)
    base = points + normal * LIFT
    along = run(base[:, rows // 2])
    arc = length[:, None] * np.linspace(0, 1, rows)[None]
    rng = np.random.default_rng(seed)
    bumps = sum(gaussian_filter(rng.standard_normal(points.shape[:2]), s, mode="nearest") * w for s, w in ((5, 6.0), (2, 2.0), (0.8, 0.8)))
    bumps = np.clip(bumps / max(bumps.std(), 1e-6) * 0.5, -1, 1)
    hold = np.clip(np.minimum(np.arange(rows), np.arange(rows)[::-1]) / 2.0, 0, 1)[None]
    skin = base + normal * (kind["rough"] * bumps * hold - SUNK * returning(part)[:, None])[..., None]
    uv = np.stack(np.broadcast_arrays(along[:, None] / TILE, -arc / TILE), -1)
    low = bed(part) if kind["foot"] else np.full(len(level), -0.3)
    floor = level + np.minimum(-1.0, low - 0.5)
    square = bool(kind.get("straight"))
    reach = 0.0 if kind["foot"] else BEYOND
    cover, marks = shell(skin, uv, out3, True, part["hidden"], square, TOE_BACK if kind["foot"] else 0.0, 0.9 + kind["foot"], reach)
    ends = cheeks(cover[1:-1] if square else cover, out3, floor, part["hidden"])
    made = {kind["look"]: [grid_mesh(cover, marks, -np.r_[out3[:1], out3, out3[-1:]][:, None]), *ends] if tuck else [grid_mesh(skin, uv, -out3[:, None])]}
    if kind["foot"]:
        made["footwall"] = [foot(edge, away, level, part["first"], there, kind["foot"], along, origin, part["hidden"], floor, low)]
    if kind.get("beams"):
        grid = kind.get("grid", ())
        made["beam"] = beams(skin, normal, length, along, *grid)
        made["unseen"] = [shield(skin, normal, arc, *grid[3:])]
    if kind.get("cap"):
        made["beam"] = [ribbon(base[:, -1] + out3 * COPING[2], UP * np.ones((len(base), 3)), COPING[0], COPING[1], 0.16, closed=True)]
    if netted(row["style"]):
        made.update(netting(skin, normal, along, arc, there, out3, part["hidden"], shut=square, drop=0.9 + kind["foot"], reach=reach))
    return {k: join(v) for k, v in made.items()}


def netting(skin, normal, along, arc, there, inward, joined=(False, False), proud=0.07, every=3.0, shut=True, drop=0.6, reach=BEYOND):
    veil = skin + normal * proud
    uv = np.stack(np.broadcast_arrays(along[:, None], -arc), -1)
    ropes = []
    marks = np.arange(every / 2, along[-1], every)
    for at in marks:
        i = int(np.argmin(abs(along - at)))
        if there[i] > 0.5:
            ropes.append(pipe(veil[i] + normal[i] * 0.015, 0.007, 5))
    low = min(1, veil.shape[1] - 1)
    keep = there > 0.5
    if keep.sum() > 1:
        ropes.append(pipe(veil[keep, low] + normal[keep, low] * 0.02, 0.009, 5))
    made = {"chain": [grid_mesh(*tucked(veil, uv, inward, joined, shut, drop, reach), np.r_[normal[:1], normal, normal[-1:]])]}
    if ropes:
        made["wire"] = ropes
    return made


def foot(edge, away, level, first, there, high, along, origin, joined=(False, False), floor=None, low=-0.3):
    back = REACH[0] + STEP * first
    front = np.maximum(back - 0.24, SHELF - 0.04)
    tall = high * np.clip(there * 3, 0, 1)
    shape = ((front, low + 0 * tall), (front + 0.02, tall - 0.03), (front + 0.05, tall), (np.maximum(back + 0.16, front + 0.12), tall + 0.05))
    lines = [to_track(np.c_[edge + away * t[:, None], level + h], origin) for t, h in shape]
    out3 = np.c_[away[:, 0], np.zeros(len(away)), -away[:, 1]]
    v = np.array([-0.95, -0.2, -0.16, 0.0]) + 1.0
    parts = []
    for k, towards in ((0, -out3), (1, UP - out3), (2, UP * np.ones_like(out3))):
        p = np.stack([lines[k], lines[k + 1]], 1)
        uv = np.stack([np.c_[along / TILE, np.full(len(along), 1 - v[k])], np.c_[along / TILE, np.full(len(along), 1 - v[k + 1])]], 1)
        parts.append(grid_mesh(*tucked(p, uv, out3, joined, floor is not None), np.r_[towards[:1], towards, towards[-1:]][:, None]))
    if floor is not None:
        parts += cheeks(np.stack(lines, 1), out3, floor, joined)
    return join(parts)


def beams(base, normal, length, along, across=2.0, rise=1.5, wide=0.36, proud=0.2, tall=None):
    count, rows = base.shape[:2]
    parts = []
    levels = [*np.arange(0.3, length.max() - 0.4, rise), None] if tall is None else np.arange(0.2, min(tall + 0.01, length.max()), rise)
    for level in levels:
        at = np.full(count, rows - 1.0) if level is None else np.clip(level / np.maximum(length, 1e-6), 0, 1) * (rows - 1)
        low = np.clip(np.floor(at).astype(int), 0, rows - 2)
        f = (at - low)[:, None]
        k = np.arange(count)
        path = base[k, low] * (1 - f) + base[k, low + 1] * f
        facing = normal[k, low] * (1 - f) + normal[k, low + 1] * f
        facing /= np.linalg.norm(facing, axis=1, keepdims=True)
        parts.append(ribbon(path, facing, wide, proud, closed=True))
    for at in np.arange(across / 2, along[-1], across):
        i = int(np.argmin(abs(along - at)))
        if length[i] > 0.8:
            at = np.arange(rows) if tall is None else np.linspace(0, min(tall / length[i], 1) * (rows - 1), rows)
            path, facing = (np.stack([np.interp(at, np.arange(rows), v[i, :, j]) for j in range(3)], 1) for v in (base, normal))
            parts.append(ribbon(path, facing, wide, proud, closed=True))
    return parts


def shield(skin, normal, arc, proud=0.2, tall=None):
    front = skin + normal * proud
    if tall is not None:
        k = int(np.clip((arc <= tall + 0.25).sum(1).max(), 2, front.shape[1]))
        skin, normal, front = skin[:, :k], normal[:, :k], front[:, :k]
    front, rear = np.concatenate([front, skin[:, -1:]], 1), np.concatenate([skin, skin[:, -1:]], 1)
    front = np.concatenate([rear[:1], front, rear[-1:]])
    facing = np.concatenate([normal, normal[:, -1:]], 1)
    p, uv, n, t = grid_mesh(front, np.zeros((*front.shape[:2], 2)), facing[np.r_[0, np.arange(len(facing)), -1]])
    way = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    back = (way * n[t].mean(1) * [1, 0, 1]).sum(1) < 0
    return p, uv, n, np.where(back[:, None], t[:, ::-1], t)


def gather(road, dem, rows, origin=ORIGIN):
    groups = {}
    for number, row in enumerate(skinned(rows)):
        for name, part in wall(road, dem, row, origin, 700 + number, rows=rows).items():
            groups.setdefault(name, []).append(part)
    return groups


def bump(picture, strength=2.0, soft=0.8):
    h = gaussian_filter(np.asarray(picture, float).mean(-1) / 255, soft, mode="wrap")
    n = np.stack([-sobel(h, 1, mode="wrap") * strength, -sobel(h, 0, mode="wrap") * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(np.clip(n * 127.5 + 127.5, 0, 255).astype(np.uint8))


def gravel(folder):
    stones = load(folder / "gravel_floor_02" / "Diffuse.jpg")
    litter = load(folder / "forest_leaves_04" / "Diffuse.jpg")
    base = stones / stones.mean() * 92 * np.array([1.03, 1.0, 0.94]) * (1 + 0.1 * blotch(71, 60) + 0.05 * blotch(72, 12))[..., None]
    damp = 0.3 * ramp(blotch(73, 45), 0.2, 1.6)
    base = base * (1 - damp) + base * 0.62 * damp
    leaves = 0.55 * ramp(blotch(74, 25) + 0.5 * blotch(75, 4), 1.0, 1.9)
    return Image.fromarray(np.clip(base * (1 - leaves) + litter * 0.75 * leaves, 0, 255).astype(np.uint8))


def cobbles(count=9, seed=40):
    rng = np.random.default_rng(seed)
    cells = (np.stack(np.meshgrid(np.arange(count), np.arange(count), indexing="ij"), -1).reshape(-1, 2) + 0.5 + rng.uniform(-0.32, 0.32, (count * count, 2))) / count
    tone, warm = rng.uniform(0.7, 1.15, len(cells)), rng.uniform(-1, 1, len(cells))
    around = np.concatenate([cells + (i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    v, u = np.mgrid[:SIZE, :SIZE] / SIZE
    wobble = 0.006 * np.stack([blotch(seed + 1, 30), blotch(seed + 2, 30)], -1)
    d, i = cKDTree(around).query(np.stack([u, v], -1) + wobble, k=2)
    edge = (d[..., 1] - d[..., 0]) * count
    which = i[..., 0] % len(cells)
    dome = np.clip(edge / 0.5, 0, 1) ** 0.45
    joint = np.clip(edge / 0.09, 0, 1)
    grain = 1 + 0.06 * blotch(seed + 3, 1.2) + 0.05 * blotch(seed + 4, 4)
    stone = np.array([92, 92, 88]) + warm[which][..., None] * np.array([9, 5, -1])
    face = stone * (tone[which] * grain * (0.55 + 0.45 * dome))[..., None] * (0.3 + 0.7 * joint)[..., None]
    moss = 0.9 * ramp(blotch(seed + 5, (16, 30)) * 0.6 + blotch(seed + 6, 3) * 0.5 + 1.3 * (1 - joint) + 1.2 * (0.9 - tone[which]) + 0.4 * np.cos(v * 2 * np.pi), 0.6, 1.7)
    face = face * (1 - moss) + np.array([50, 72, 32]) * (0.75 + 0.25 * blotch(seed + 7, 1.5))[..., None] * moss
    relief = np.clip(255 * (0.15 + 0.75 * dome * joint + 0.08 * moss[..., 0]), 0, 255)[..., None] * np.ones(3)
    return relief, Image.fromarray(np.clip(face, 0, 255).astype(np.uint8))


def kenchi(stone, count=7, seed=60):
    v, u = np.mgrid[:SIZE, :SIZE] / SIZE
    a, b = (u + v) * count, (u - v) * count
    fa, fb = a % 1, b % 1
    edge = np.minimum(np.minimum(fa, 1 - fa), np.minimum(fb, 1 - fb))
    rng = np.random.default_rng(seed)
    table = rng.random((2 * count, 2 * count))
    each = table[np.floor(a).astype(int) % (2 * count), np.floor(b).astype(int) % (2 * count)]
    joint = np.clip(edge / 0.07, 0, 1)
    pillow = np.clip(edge / 0.3, 0, 1) ** 0.6
    rough = blotch(seed + 1, 2) * 0.5 + blotch(seed + 2, 0.8) * 0.3
    high = joint * (0.55 + 0.3 * pillow + 0.12 * each) + 0.08 * rough * joint
    face = stone * (0.72 + 0.3 * each + 0.1 * pillow)[..., None] * (0.45 + 0.55 * joint)[..., None]
    pale = 0.35 * ramp(blotch(seed + 3, 5) + 0.6 * blotch(seed + 4, 1.5), 1.1, 2.0)
    face = face * (1 - pale) + np.array([150, 152, 146]) * pale
    moss = 0.9 * ramp(blotch(seed + 5, (20, 40)) * 0.7 + blotch(seed + 6, 4) * 0.5 + 1.1 * (1 - joint) + 0.9 * (0.5 - each) + 0.5 * np.cos(v * 2 * np.pi), 0.5, 1.6)
    green = np.array([54, 78, 34]) * (0.75 + 0.25 * blotch(seed + 7, 1.5))[..., None]
    face = face * (1 - moss) + green * moss
    relief = np.clip(255 * (high + 0.1 * moss[..., 0]), 0, 255)[..., None] * np.ones(3)
    return relief, Image.fromarray(np.clip(face, 0, 255).astype(np.uint8))


def wired(base, lines, colour=(62, 62, 56), cover=0.6):
    mask = np.clip(lines / (np.array([118, 112, 98]) * 0.75), 0, 1).mean(-1, keepdims=True)
    return base * (1 - 0.3 * np.roll(mask, (3, 2), (0, 1))) * (1 - cover * mask) + np.array(colour) * cover * mask


def pictures(folder, made):
    rock = load(folder / "lichen_rock" / "Diffuse.jpg")
    concrete = load(folder / "concrete_wall_006" / "Diffuse.jpg")
    litter = load(folder / "forest_leaves_04" / "Diffuse.jpg")
    dark = mossed(greyed(rock, 54, 0.4) * np.array([0.94, 1.0, 0.88]) + litter * 0.08, 91, 0.35)
    face = wired(dark * np.array([0.96, 1.0, 1.1]), net(np.zeros((SIZE, SIZE, 3)), SIZE // 48))
    down = np.linspace(0, 1, SIZE)[:, None]
    wall = greyed(concrete, 78) * (1 + 0.07 * blotch(93, (8, 40)) + 0.05 * blotch(92, 3))[..., None]
    soot = 0.45 * ramp(blotch(89, (30, 60)) + 0.4 * blotch(90, 4), 0.2, 1.8)
    wall = wall * (1 - soot) + np.array([52, 54, 48]) * soot
    pale = (0.55 * ramp(blotch(94, (40, 25)) + 0.5 * blotch(95, 3) - 1.5 * np.abs(down - 0.55), 0.9, 1.6))
    wall = wall * (1 - pale) + np.array([128, 130, 122]) * pale
    green = (0.85 * ramp(blotch(96, (12, 50)) * 0.6 + blotch(88, 3) * 0.3 + 5.0 * np.abs(down - 0.45) ** 1.5, 1.0, 1.9))
    wall = wall * (1 - green) + np.array([58, 70, 40]) * (0.8 + 0.2 * blotch(87, 2))[..., None] * green
    spray = greyed(concrete, 66) * (1 + 0.08 * blotch(98, 6) + 0.06 * blotch(99, 1.5))[..., None] * np.array([0.98, 1.0, 0.94])
    runs = 0.6 * ramp(blotch(97, (90, 9)) + 0.5 * blotch(86, 20), 0.1, 1.7)
    spray = spray * (1 - runs) + np.array([40, 42, 36]) * runs
    tint = 0.65 * ramp(blotch(100, 12) + 0.4 * blotch(101, 3), 0.4, 1.7)
    spray = spray * (1 - tint) + np.array([56, 70, 40]) * (0.8 + 0.2 * blotch(85, 2))[..., None] * tint
    pale = 0.3 * ramp(blotch(102, 5) + 0.5 * blotch(103, 1.5), 1.1, 2.0)
    spray = spray * (1 - pale) + np.array([112, 112, 104]) * pale
    lumps = np.clip(127 + 50 * blotch(98, 6) + 25 * blotch(99, 1.5), 0, 255)[..., None] * np.ones(3)
    out = {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in (("rockface", face), ("footwall", wall), ("shotcrete", spray))}
    out["rockface_nm"] = Image.open(folder / "lichen_rock" / "nor_dx.jpg").convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
    out["footwall_nm"] = bump(out["footwall"], 0.4, 1.5)
    out["shotcrete_nm"] = bump(lumps, 0.35, 3.0)
    bar = greyed(concrete, 62) * (1 + 0.08 * blotch(81, 5) + 0.05 * blotch(80, 1.5))[..., None]
    lichen = 0.55 * ramp(blotch(82, 7) + 0.4 * blotch(83, 2), 0.4, 1.7)
    out["beam"] = Image.fromarray(np.clip(bar * (1 - lichen) + np.array([58, 68, 42]) * lichen, 0, 255).astype(np.uint8))
    soil = greyed(litter, 78, 0.6) * (1 + 0.08 * blotch(79, 9))[..., None] * np.array([1.05, 0.98, 0.86])
    out["trailsoil"] = Image.fromarray(np.clip(soil, 0, 255).astype(np.uint8))
    relief, out["blocks"] = kenchi(greyed(rock, 60, 0.3))
    out["blocks_nm"] = bump(relief, 1.6, 0.9)
    relief, out["masonry"] = cobbles()
    out["masonry_nm"] = bump(relief, 1.6, 0.9)
    return out


BUMPY = ("rockface", "footwall", "shotcrete", "blocks", "masonry")
