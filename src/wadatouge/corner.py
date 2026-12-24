import numpy as np

from . import hardware, village
from .landmarks import box, quad
from .mesh import inside_road
from .scenery import join, tube
from .seat import rested as laid
from .street import pipe
from .village import UNSEEN, UP, Ground, building, collect, draped, flat, look, wall

BRIDGE = (((61.6, 59.65), (67.6, 56.95)), ((60.4, 55.45), (66.4, 52.85)))
HEDGE_WALL = (((88.2, 48.9), (90.6, 49.7), (93.2, 51.1)), 1.1), (((93.2, 51.1), (96.2, 52.9), (98.6, 54.4)), 1.7)
BROWN_WALL = ((79.0, 45.6), (80.8, 45.75), (84.3, 47.25), (87.9, 48.75))
LANE_ENDS = (("3528", (45.5, 2.6), 41.3, 18.0), ("3486", (23.5, 22.5), 105.0, 12.0))
ROAD_END = (3598.5, 130.0)
TERRACE = {"a": (102.1, 56.6), "b": (106.1, 59.2)}
APRON_RAIL = ((34.2, 63.95), (37.1, 65.3))
APRON_CAN = (33.7, 63.85)


def facing(foot, degrees):
    way = look(degrees)
    return foot, way, np.cross(UP, way)


def card(foot, way, right, name, wide, high, low, back="steel", thick=0.02):
    a, b = foot - right * wide / 2 + way * 0.02, foot + right * wide / 2 + way * 0.02
    c = [a + UP * low, b + UP * low, b + UP * (low + high), a + UP * (low + high)]
    front = quad(c, double=False)
    if front[2][0] @ way < 0:
        front = quad([c[k] for k in (1, 0, 3, 2)], double=False)
    return {name: front, back: box(foot + UP * low, right, (wide, high, thick))}


def stood(ground, x, y, degrees, name, wide, high, low, back, post):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    legs = [box(foot + right * e * wide * 0.36 - way * 0.04 - UP * 0.4, right, (0.06, low + high + 0.3, 0.06)) for e in (-1, 1)]
    return merged(card(foot, way, right, name, wide, high, low, back), {post: join(legs)})


def polygon(points, way, name):
    p = np.asarray(points, float)
    low, high = p.min(0), p.max(0)
    along = np.cross(UP, way)
    u = (p - p.mean(0)) @ along
    uv = np.c_[(u - u.min()) / np.ptp(u), (high[1] - p[:, 1]) / (high[1] - low[1])]
    k = np.arange(1, len(p) - 1)
    t = np.c_[np.zeros(len(k), int), k, k + 1]
    if np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]]) @ way < 0:
        t = t[:, ::-1]
    return {name: (p, uv, np.tile(way, (len(p), 1)), t), "steel": (p - way * 0.012, uv, np.tile(-way, (len(p), 1)), t[:, ::-1])}


def merged(*parts):
    made = {}
    for part in parts:
        for name, piece in part.items():
            collect(made, name, piece)
    return {name: join(pieces) for name, pieces in made.items()}


def street_sign(ground, x, y, degrees):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    points = [foot + way * 0.07 + right * u * 0.72 + UP * (2.42 + v * 0.22) for u, v in ((-1, 0), (-0.82, -1), (0.82, -1), (1, 0), (0.82, 1), (-0.82, 1))]
    return merged(polygon(points, way, "v_street"), {"steel": tube([foot - UP * 0.4, foot + UP * 2.66], [0.045, 0.045], 12)})


def ahead_sign(ground, x, y, degrees):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    return merged(card(foot + way * 0.05, way, right, "v_ahead", 0.56, 0.84, 1.85), {"paint_white": tube([foot - UP * 0.4, foot + UP * 2.75], [0.035, 0.035], 10)})


def yield_sign(ground, x, y, degrees):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    points = [foot + way * 0.06 + right * u * 0.4 + UP * v for u, v in ((0, 1.75), (1, 2.44), (-1, 2.44))]
    return merged(polygon(points, way, "v_yield"), {"paint_white": tube([foot - UP * 0.4, foot + UP * 2.4], [0.035, 0.035], 10)})


def speed_sign(ground, x, y, degrees):
    from .landmarks import disc
    foot, way, _ = facing(ground.put([(x, y)])[0], degrees)
    made = {"steel": [tube([foot - UP * 0.4, foot + UP * 2.95], [0.035, 0.035], 10)]}
    for name, high, radius in (("round_end", 2.72, 0.2), ("round_30", 2.22, 0.3)):
        made[name] = [disc(foot + UP * high + way * 0.06, way, radius)]
        made["steel"].append(disc(foot + UP * high + way * 0.05, -way, radius))
    return {k: join(v) for k, v in made.items()}


STRIP = [(0.5 - 0.0716, 1), (0.5 + 0.0716, 1), (0.5 + 0.0716, 0.5), (0.5 - 0.0716, 0.5)]


def waypost(ground, x, y, degrees):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    made = {"v_newwood": [box(foot - UP * 0.3, right, (0.15, 2.0, 0.15))], "v_way": [], "v_eaves": []}
    for face, along, high, part in ((way, -right, 1.2, (0.0, 0.25)), (right, -way, 1.5, (0.25, 0.5))):
        centre = foot + along * 0.37
        c = [centre + along * x * 0.3 + face * 0.1 + UP * (high + y) for x, y in ((1, 0), (-1, 0), (-1, 0.22), (1, 0.22))]
        uv = [(0, part[1]), (1, part[1]), (1, part[0]), (0, part[0])]
        front = quad(c, uv=uv, double=False)
        if front[2][0] @ face < 0:
            front = quad([c[k] for k in (1, 0, 3, 2)], uv=uv, double=False)
        made["v_way"].append(front)
        made["v_eaves"].append(box(centre + face * 0.075 + UP * high, along, (0.6, 0.22, 0.03)))
    low = [foot + way * 0.08 + right * x * 0.045 + UP * y for x, y in ((-1, 0.3), (1, 0.3), (1, 0.85), (-1, 0.85))]
    front = quad(low, uv=STRIP, double=False)
    if front[2][0] @ way < 0:
        front = quad([low[k] for k in (1, 0, 3, 2)], uv=STRIP, double=False)
    made["v_way"].append(front)
    return {k: join(v) for k, v in made.items()}


def banner(ground, x, y, degrees, name, wide=0.5, high=1.7, low=0.55):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    edge = foot - right * (wide / 2 + 0.03)
    swing = [0.0, 0.05, 0.02, 0.07, 0.04]
    rows = np.linspace(low, low + high, 5)
    made = {name: [], "paint_green": [tube([edge, edge + UP * (low + high + 0.12)], [0.014, 0.012], 8)], "paint_white": [pipe(np.array([edge + UP * (low + high + 0.04), edge + right * (wide + 0.1) + UP * (low + high + 0.04)]), 0.009, 5)],
            "v_base": [tube([edge, edge + UP * 0.07, edge + UP * 0.1], [0.2, 0.19, 0.06], 14)]}
    for k in range(4):
        c = [foot + right * e * wide / 2 + way * (swing[k + j] * (0.4 if e < 0 else 1)) + UP * rows[k + j] for e, j in ((-1, 0), (1, 0), (1, 1), (-1, 1))]
        v = [1 - (rows[k + j] - low) / high for j in (0, 0, 1, 1)]
        front = quad(c, uv=np.c_[[0, 1, 1, 0], v], double=False)
        if front[2][0] @ way < 0:
            front = quad([c[q] for q in (1, 0, 3, 2)], uv=np.c_[[0, 1, 1, 0], v], double=False)
        made[name].append(front)
        p, uv, n, t = front
        made[name].append((p - way * 0.004, uv, -n, t[:, ::-1]))
    return {k: join(v) for k, v in made.items()}


def postbox(ground, x, y, degrees):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    shape = ((-0.06, 0.27), (0.08, 0.27), (0.09, 0.235), (0.14, 0.235), (0.16, 0.2), (0.86, 0.2), (0.87, 0.215), (0.9, 0.215), (0.91, 0.2), (1.22, 0.2), (1.23, 0.25), (1.3, 0.25), (1.32, 0.235), (1.36, 0.2), (1.4, 0.1), (1.415, 0.02))
    red = [tube([foot + UP * h for h, _ in shape], [r for _, r in shape], 24)]
    red += [box(foot + way * 0.2 + UP * 0.45, right, (0.2, 0.27, 0.12)), box(foot + way * 0.2 + UP * 0.72, right, (0.23, 0.02, 0.15))]
    red += [box(foot + way * 0.2 + UP * 0.98, right, (0.19, 0.16, 0.08)), box(foot + way * 0.23 + UP * 1.14, right, (0.23, 0.03, 0.16))]
    return {"v_red": join(red), "wire": box(foot + way * 0.243 + UP * 1.075, right, (0.14, 0.03, 0.01)), "paint_white": join([box(foot + way * 0.243 + UP * 1.01, right, (0.1, 0.045, 0.008)), box(foot + way * 0.19 + UP * 0.8, right, (0.11, 0.06, 0.03))]),
            "v_base": tube([foot - UP * 0.08, foot + UP * 0.06, foot + UP * 0.06], [0.36, 0.36, 0.01], 18)}


def notice(ground, x, y, degrees, wide=1.3):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    made = {"v_ply": box(foot + UP * 0.85 + way * 0.03, right, (wide, 1.0, 0.03)), "v_oldwood_up": join([box(foot + right * e * (wide / 2 + 0.04) - UP * 0.3, right, (0.09, 2.35, 0.09)) for e in (-1, 1)])}
    ridge = foot + UP * 2.22
    slopes = []
    for e in (1, -1):
        eave = foot + way * e * 0.42 + UP * 1.98
        slopes.append(quad([eave - right * (wide / 2 + 0.2), eave + right * (wide / 2 + 0.2), ridge + right * (wide / 2 + 0.2), ridge - right * (wide / 2 + 0.2)], uv=[(0, 0.4), (1, 0.4), (1, 0), (0, 0)]))
    return {**made, "v_kawara_brown": join(slopes)}


def seat(ground, x, y, degrees, wide, plank, back, frame="steel"):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    made = merged({plank: join([box(foot + way * k + UP * 0.42, right, (wide, 0.03, 0.1)) for k in (-0.13, 0.0, 0.13)])}, card(foot - way * 0.21, way, right, back, wide, 0.24, 0.62, plank))
    legs = []
    for k in (-0.42, 0.0, 0.42):
        p = foot + right * wide * k
        legs += [pipe(np.array([p + way * 0.2, p + way * 0.15 + UP * 0.42, p - way * 0.17 + UP * 0.42, p - way * 0.25 + UP * 0.86]), 0.014, 6), pipe(np.array([p - way * 0.16 + UP * 0.42, p - way * 0.27]), 0.014, 6)]
    return merged(made, {frame: join(legs)})


def long_table(ground, x, y, degrees, long=3.5, wide=0.78, name="v_oldwood"):
    foot, _, right = facing(ground.put([(x, y)])[0], degrees)
    way = np.cross(right, UP)
    parts = [box(foot + UP * 0.72, right, (long, 0.05, wide))]
    parts += [box(foot + way * e * (wide / 2 - 0.03) + UP * 0.6, right, (long - 0.06, 0.12, 0.04)) for e in (-1, 1)]
    parts += [box(foot + right * long * a + way * e * (wide / 2 - 0.08), right, (0.09, 0.72, 0.09)) for a in (-0.45, 0.03, 0.45) for e in (-1, 1)]
    parts += [box(foot + right * long * a + UP * 0.14, way, (wide - 0.1, 0.09, 0.05)) for a in (-0.45, 0.45)]
    parts.append(box(foot + UP * 0.16, right, (long * 0.9, 0.08, 0.06)))
    return {name: join(parts)}


def parapet(ground, a, b, high=0.95):
    p = ground.put(draped([a, b], 1.0))
    way = (p[-1] - p[0]) * [1, 0, 1]
    long = np.linalg.norm(way)
    way /= long
    level = np.linspace(p[0, 1], p[-1, 1], 41)
    spots = np.linspace(p[0] * [1, 0, 1], p[-1] * [1, 0, 1], 41) + UP * level[:, None]
    bars = [box(q + UP * 0.2, way, (0.035, high - 0.3, 0.05)) for q in spots[1:-1] if True]
    middle = (spots[0] + spots[-1]) / 2
    rise = spots[-1, 1] - spots[0, 1]
    rails = []
    for low, size in ((0.12, (0.1, 0.12)), (high - 0.12, (0.12, 0.18))):
        for k in range(8):
            q, r = spots[k * 5], spots[(k + 1) * 5]
            rails.append(box((q + r) / 2 + UP * low, r - q, (np.linalg.norm(r - q) + 0.01, *size)))
    posts = [box(spots[k] - UP * 0.4, way, (0.2, high + 0.4, 0.16)) for k in (0, 14, 26, 40)]
    kerb = [box((spots[k * 5] + spots[(k + 1) * 5]) / 2 - UP * 0.25, way, (long / 8 + 0.01, 0.34, 0.4)) for k in range(8)]
    assert abs(rise) < 3 and np.isfinite(middle).all()
    return {"v_bridge": join([*bars, *rails, *posts]), "v_base": join(kerb)}


def built_plate(ground, a, b):
    p = ground.put([a, b])
    out = (p[1] - p[0]) * [1, 0, 1]
    out /= np.linalg.norm(out)
    return card(p[1] + out * 0.105, out, np.cross(UP, out), "v_built", 0.1, 0.62, 0.2, "v_bridge", 0.005)


def roofed_fence(ground, points, base=0.8, high=0.95):
    made = [wall(ground, "v_stone", points, base, 0.42), wall(ground, "v_base", points, base + 0.14, 0.2)]
    p = ground.put(draped(points, 0.95))
    way = np.gradient(p, axis=0) * [1, 0, 1]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    brown, roof = [], []
    for k in range(len(p) - 1):
        a, b = p[k] + UP * (base + 0.1), p[k + 1] + UP * (base + 0.1)
        mid, long = (a + b) / 2, np.linalg.norm(b - a)
        brown.append(box(mid, way[k], (long, high * 0.82, 0.03)))
        brown.append(box(a, way[k], (0.08, high + 0.06, 0.09)))
        brown += [box(mid + UP * h, way[k], (long, 0.05, 0.06)) for h in (0.02, high * 0.8)]
        side = np.cross(way[k], UP)
        for e in (1, -1):
            c = [a + side * e * 0.28 + UP * high, b + side * e * 0.28 + UP * high, b + UP * (high + 0.13), a + UP * (high + 0.13)]
            roof.append(quad(c, uv=[(0, 0.2), (0.5, 0.2), (0.5, 0), (0, 0)]))
    return merged(*made, {"v_redwood": join(brown), "v_tin_dark": join(roof)})


def shop_front(ground):
    along = look(24.6)
    chest = ground.put([(82.7, 53.2)])[0]
    stump = ground.put([(81.5, 52.75)])[0]
    made = {"v_oldwood": [box(chest, along, (1.75, 0.62, 0.6)), tube([stump, stump + UP * 0.48, stump + UP * 0.481], [0.3, 0.29, 0.01], 16)]}
    return {k: join(v) for k, v in made.items()}


def shelter_inside(ground):
    a, b = np.array(TERRACE["b"]), np.array(TERRACE["a"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    middle = (a + b) / 2
    turn = np.degrees(np.arctan2(*way[::-1]))
    inside = np.degrees(np.arctan2(*back[::-1]))
    table, red, green = middle + back * 2.5, middle + back * 1.7 - way * 1.15, middle + back * 2.2 + way * 1.2
    made = [long_table(ground, *table, turn, 3.7, 0.8, "v_plyold"), seat(ground, *red, turn, 1.5, "v_red", "v_bench_red", "v_red"), seat(ground, *green, turn + 180, 1.7, "v_plyold", "paint_green")]
    from .village import HOUSES
    braces, deep = [], HOUSES["shelter"]["deep"] - 0.3
    a, b = np.array(HOUSES["shelter"]["a"]), np.array(HOUSES["shelter"]["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    foot, way3, right = facing(ground.put([b + back * 0.3 - way * 0.2])[0], inside + 180)
    made.append(card(foot + way3 * 0.1, way3, right, "v_phone", 0.32, 1.3, 0.55))
    for p, q in (((b + back * 0.4 - way * 0.2), (b + back * 1.7 - way * 0.2)), ((b + back * (deep - 0.1) - way * 0.2), (b + back * (deep - 1.4) - way * 0.2)), ((a + back * deep + way * 0.3), (a + back * deep + way * 1.8))):
        f, g = ground.put([p, q])
        braces.append(pipe(np.array([f + UP * 0.3, g + UP * 2.4]), 0.05, 4))
    made.append({"v_newwood": join(braces)})
    return merged(*made)


def shed_front(ground):
    from .village import HOUSES
    shape = HOUSES["tin shed"]
    a, b = np.array(shape["a"]), np.array(shape["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    foot = ground.put([a + way * 0.2 + back * shape["deep"] / 2])[0]
    out, across = -flat(way), flat(back)
    post = ground.put([a - way * 0.3 + back * 0.2])[0]
    tyre = ground.put([a + way * 0.7 - back * 0.27])[0]
    ring = np.linspace(-np.pi / 8, 2 * np.pi + np.pi / 8, 19)
    hoop = np.array([tyre + UP * 0.085 + np.array([np.cos(t), 0, np.sin(t)]) * 0.19 for t in ring])
    made = {"v_shutter_black": box(foot + UP * 2.35 + out * 0.2, across, (3.1, 0.42, 0.3)), "paint_yellow": tube([post - UP * 0.2, post + UP * 1.15], [0.05, 0.05], 12), **rested(ground, {"wire": pipe(hoop, 0.085, 8)}, search=0.0)}
    ends = np.array(APRON_RAIL)
    line = ground.put(np.linspace(ends[0], ends[1], 9))
    line[:, 1] = line[:, 1].max()
    inward = np.array([ends[1, 1] - ends[0, 1], ends[0, 0] - ends[1, 0]])
    side = hardware.rail(line, np.tile(flat(inward / np.hypot(*inward)), (len(line), 1)))
    made["rail"] = join(side["rail"] + side["rail_post"])
    can = ground.put([APRON_CAN])[0]
    top = can + UP * 0.78 + flat(way) * 0.1
    made["paint_green"] = tube([can - UP * 0.1, top], [0.085, 0.085], 14)
    made["paint_white"] = tube([top, top + UP * 0.05, top + UP * 0.07], [0.09, 0.09, 0.01], 14)
    return made


def port_boxes(ground):
    from .village import HOUSES
    shape = HOUSES["ports"]
    a, b = np.array(shape["a"]), np.array(shape["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    foot = ground.put([(a + b) / 2 - back * 0.4])[0]
    base = foot + flat(back) * (shape["deep"] / 2 + 0.4) - flat(way) * (np.hypot(*(b - a)) / 2 - 0.35)
    side = foot + flat(back) * (shape["deep"] - 0.35 + 0.4) - flat(way) * (np.hypot(*(b - a)) / 2 - 0.35 - 0.6)
    log = ground.put([a + back * (shape["deep"] + 0.1) + way * 0.6])[0]
    return {"v_cream": join([box(base + UP * 2.22 - flat(way) * 0.18, flat(back), (6.0, 0.38, 0.36)), box(side + UP * 2.2 + flat(back) * 0.17, flat(way), (1.15, 0.36, 0.34))]),
            "v_oldwood": pipe(np.array([log + UP * 0.1 - flat(way) * 0.6, log + UP * 0.1 + flat(way) * 0.7]), 0.1, 8)}


def extinguisher(ground):
    from .village import HOUSES
    shape = HOUSES["inn low"]
    a, b = np.array(shape["a"]), np.array(shape["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    spot = a + way * 0.6 + back * 0.3
    foot = ground.put([spot])[0]
    front = -flat(back)
    return card(foot + front * 0.13, front, np.cross(UP, front), "v_extinguisher", 0.26, 0.9, 0.35, "v_redbox", 0.22)


def cone(ground, x, y, high=0.7):
    foot = ground.put([(x, y)])[0]
    steps = [0.0, 0.3, 0.42, 0.56, 0.68, 1.0]
    made = {"cone_red": [box(foot, [1, 0, 0], (0.38, 0.035, 0.38))], "paint_white": []}
    for k in range(5):
        f, g = steps[k], steps[k + 1]
        made["paint_white" if k in (1, 3) else "cone_red"].append(tube([foot + UP * (0.03 + high * f), foot + UP * (0.03 + high * g)], [0.135 - 0.11 * f, 0.135 - 0.11 * g], 12))
    return rested(ground, {k: join(v) for k, v in made.items()})


def rested(ground, made, search=0.6):
    land, road = getattr(ground, "dem", None), getattr(ground, "road", None)

    def off_road(spots):
        flat = np.asarray(spots, float).reshape(-1, 2)
        return ~inside_road(road, np.c_[flat[:, 0] + ground.origin[0], ground.origin[1] - flat[:, 1]]).reshape(np.shape(spots)[:-1])

    def verge(spots):
        flat = np.asarray(spots, float)
        ring = 0.3 * np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)]
        return off_road(flat[..., None, :] + ring).any(-1)

    return made if land is None else laid(made, land, ground.origin, search=search, allowed=None if road is None else off_road, spare=None if road is None else verge, gentle=0.15)


def stamp_table(ground):
    from .village import HOUSES
    shape = HOUSES["corner"]
    a, b = np.array(shape["a"]), np.array(shape["b"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    foot = ground.put([b + way * 0.1 + back * 2.55])[0]
    along, out = flat(back), flat(way)
    made = {"v_red": [box(foot + UP * 0.68, along, (1.35, 0.05, 0.42))], "v_ply": [box(foot + along * 0.3 + UP * 0.73, along, (0.42, 0.26, 0.3)), box(foot + UP * 0.5, along, (1.33, 0.18, 0.38))]}
    made["v_stamp"] = [card(foot + out * 0.215 + along * x, out, np.cross(UP, out), "v_stamp", 0.42, 0.5, 0.2)["v_stamp"] for x in (-0.3, 0.3)]
    made["v_ply"] += [box(foot + along * x + out * y - UP * 0.05, along, (0.05, 0.56, 0.05)) for x in (-0.6, 0.6) for y in (-0.16, 0.16)]
    return {k: join(v) for k, v in made.items()}


def lane_end(ground, spot, turn, wide):
    x, y = spot
    way = look(turn)
    across = np.cross(UP, way)
    flat_across = np.array([across[0], -across[2]])
    made = [stood(ground, *(np.array([x, y]) + flat_across * e), turn, "sign_closed_small", 0.45, 1.8, 0.25, "steel", "steel") for e in (-0.85, 0.85)]
    foot = ground.put([(x, y)])[0] - way * 0.7
    made.append({UNSEEN: box(foot - UP * 0.5, across, (wide, 3.0, 0.3))})
    return merged(*made)


def road_end(ground, road):
    s, wide = ROAD_END
    k = int(np.argmin(abs(road.s - s)))
    foot, left, right = ground.put(np.array([road.centre[k], road.left[k], road.right[k]]) - village.CORNER)
    across = left - right
    return {UNSEEN: box(foot - UP * 30.0, across * [1, 0, 1], (wide, 45.0, 0.3))}


STREET_SIGN = (70.75, 49.35, 55.0)


def gather(road, dem, origin):
    g = Ground(road, dem, origin)
    made = []
    made += [street_sign(g, *STREET_SIGN), ahead_sign(g, 71.75, 48.5, -5.0), waypost(g, 72.3, 48.6, STREET_SIGN[2] - 90.0), yield_sign(g, 72.45, 47.83, -110.0)]
    made += [banner(g, 70.5, 50.0, 20.0, "v_flag"), banner(g, 88.15, 49.45, 125.0, "v_nobori", 0.45, 1.9)]
    made += [postbox(g, 68.35, 44.85, -41.0), notice(g, 69.95, 46.35, -41.0), seat(g, 89.75, 49.95, 115.0, 1.9, "v_oldwood", "v_oldwood", "v_red")]
    made += [stood(g, 63.55, 37.3, 35.0, "v_parking", 1.55, 0.8, 0.35, "v_oldwood", "v_oldwood"), stood(g, 63.3, 37.0, 35.0, "v_fishfarm", 0.95, 0.72, 1.45, "steel", "steel")]
    made += [speed_sign(g, 127.55, 76.7, 38.0), shop_front(g), shelter_inside(g), *[lane_end(g, *row[1:]) for row in LANE_ENDS], shed_front(g), port_boxes(g), extinguisher(g), stamp_table(g), cone(g, 104.3, 76.0), cone(g, 75.3, 43.9), cone(g, 72.0, 41.3), cone(g, 68.9, 38.8)]
    if road is not None:
        made.append(road_end(g, road))
    parts = {}
    for group in made:
        for name, part in group.items():
            collect(parts, name, part)
    return parts


__all__ = ["building", "card", "cone", "gather", "merged"]
