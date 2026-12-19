import numpy as np

from .landmarks import box, quad
from .scenery import join, tube
from .street import pipe
from .village import UP, Ground, building, collect, draped, flat, look, wall

BRIDGE = (((61.6, 59.65), (67.6, 56.95)), ((60.4, 55.45), (66.4, 52.85)))
HEDGE_WALL = (((88.2, 48.9), (90.6, 49.7), (93.2, 51.1)), 1.1), (((93.2, 51.1), (96.2, 52.9), (98.6, 54.4)), 1.7)
BROWN_WALL = ((79.0, 45.6), (80.8, 45.75), (84.3, 47.25), (87.9, 48.75))
TERRACE = {"a": (102.1, 56.6), "b": (106.1, 59.2)}
STOP_TEXT = ((71.1, 45.1), (0.65, 0.76), 1.35, 4.0)
STOP_LINE = ((72.3, 48.5), (74.6, 46.5), 0.3)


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


def waypost(ground, x, y, degrees):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    made = {"v_newwood": [box(foot - UP * 0.3, right, (0.15, 2.0, 0.15))], "v_way": [], "v_eaves": [], "v_paper": []}
    for sign, high, part in ((-1, 1.2, (0.0, 0.25)), (1, 1.5, (0.25, 0.5))):
        centre = foot + right * sign * 0.37
        c = [centre + right * x * 0.3 + way * 0.04 + UP * (high + y) for x, y in ((-1, 0), (1, 0), (1, 0.22), (-1, 0.22))]
        uv = [(0, part[1]), (1, part[1]), (1, part[0]), (0, part[0])]
        front = quad(c, uv=uv, double=False)
        if front[2][0] @ way < 0:
            front = quad([c[k] for k in (1, 0, 3, 2)], uv=uv, double=False)
        made["v_way"].append(front)
        made["v_eaves"].append(box(centre + UP * high, right, (0.6, 0.22, 0.03)))
    low = [foot + way * 0.08 + right * x * 0.045 + UP * y for x, y in ((-1, 0.3), (1, 0.3), (1, 0.85), (-1, 0.85))]
    front = quad(low, uv=[(0, 1), (1, 1), (1, 0.5), (0, 0.5)], double=False)
    if front[2][0] @ way < 0:
        front = quad([low[k] for k in (1, 0, 3, 2)], uv=[(0, 1), (1, 1), (1, 0.5), (0, 0.5)], double=False)
    made["v_way"].append(front)
    made.pop("v_paper")
    return {k: join(v) for k, v in made.items()}


def banner(ground, x, y, degrees, name, wide=0.5, high=1.7, low=0.55):
    foot, way, right = facing(ground.put([(x, y)])[0], degrees)
    edge = foot - right * (wide / 2 + 0.03)
    swing = [0.0, 0.05, 0.02, 0.07, 0.04]
    rows = np.linspace(low, low + high, 5)
    made = {name: [], "paint_green": [tube([edge, edge + UP * (low + high + 0.12)], [0.014, 0.012], 8)], "paint_white": [pipe(np.array([edge + UP * (low + high + 0.04), edge + right * (wide + 0.1) + UP * (low + high + 0.04)]), 0.009, 5)],
            "v_base": [tube([foot - right * 0.2, foot - right * 0.2 + UP * 0.07, foot - right * 0.2 + UP * 0.1], [0.2, 0.19, 0.06], 14)]}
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
    shape = ((-0.2, 0.27), (0.08, 0.27), (0.09, 0.235), (0.14, 0.235), (0.16, 0.2), (0.86, 0.2), (0.87, 0.215), (0.9, 0.215), (0.91, 0.2), (1.22, 0.2), (1.23, 0.25), (1.3, 0.25), (1.32, 0.235), (1.36, 0.2), (1.4, 0.1), (1.415, 0.02))
    red = [tube([foot + UP * h for h, _ in shape], [r for _, r in shape], 24)]
    red += [box(foot + way * 0.2 + UP * 0.45, right, (0.2, 0.27, 0.12)), box(foot + way * 0.2 + UP * 0.72, right, (0.23, 0.02, 0.15))]
    red += [box(foot + way * 0.2 + UP * 0.98, right, (0.19, 0.16, 0.08)), box(foot + way * 0.23 + UP * 1.14, right, (0.23, 0.03, 0.16))]
    return {"v_red": join(red), "wire": box(foot + way * 0.243 + UP * 1.075, right, (0.14, 0.03, 0.01)), "paint_white": join([box(foot + way * 0.243 + UP * 1.01, right, (0.1, 0.045, 0.008)), box(foot + way * 0.19 + UP * 0.8, right, (0.11, 0.06, 0.03))]),
            "v_base": tube([foot - UP * 0.2, foot + UP * 0.06], [0.36, 0.36], 18)}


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


def long_table(ground, x, y, degrees, long=3.5, wide=0.78):
    foot, _, right = facing(ground.put([(x, y)])[0], degrees)
    way = np.cross(right, UP)
    parts = [box(foot + UP * 0.72, right, (long, 0.05, wide))]
    parts += [box(foot + way * e * (wide / 2 - 0.03) + UP * 0.6, right, (long - 0.06, 0.12, 0.04)) for e in (-1, 1)]
    parts += [box(foot + right * long * a + way * e * (wide / 2 - 0.08), right, (0.09, 0.72, 0.09)) for a in (-0.45, 0.03, 0.45) for e in (-1, 1)]
    parts += [box(foot + right * long * a + UP * 0.14, way, (wide - 0.1, 0.09, 0.05)) for a in (-0.45, 0.45)]
    parts.append(box(foot + UP * 0.16, right, (long * 0.9, 0.08, 0.06)))
    return {"v_oldwood": join(parts)}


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


def paint(ground, at, way, wide, long, rows=10, cols=4):
    way = np.asarray(way) / np.hypot(*way)
    side = np.array([way[1], -way[0]])
    t, u = np.linspace(0, 1, rows), np.linspace(-0.5, 0.5, cols)
    grid = np.asarray(at) + (t[:, None, None] - 0.5) * long * way + u[None, :, None] * wide * side
    p = ground.put(grid, 0.05)
    made = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            c = [p[i, j], p[i, j + 1], p[i + 1, j + 1], p[i + 1, j]]
            uv = [((j + a) / (cols - 1), 1 - (i + b) / (rows - 1)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            if np.cross(c[1] - c[0], c[2] - c[0])[1] < 0:
                c, uv = c[::-1], uv[::-1]
            made.append(quad(c, uv=uv, double=False))
    return {"v_tomare": join(made)}


def stop_line(ground, a, b, wide):
    q = np.linspace(a, b, 8)
    way = (q[-1] - q[0]) / np.hypot(*(q[-1] - q[0]))
    side = np.array([-way[1], way[0]]) * wide / 2
    l, r = ground.put(q + side, 0.05), ground.put(q - side, 0.05)
    made = []
    for k in range(7):
        c = [l[k], l[k + 1], r[k + 1], r[k]]
        if np.cross(c[1] - c[0], c[2] - c[0])[1] < 0:
            c = c[::-1]
        made.append(quad(c, uv=[(p[0] / 2, p[2] / 2) for p in c], double=False))
    return {"v_line": join(made)}


def shop_front(ground):
    along = look(24.6)
    out = look(-65.4)
    chest = ground.put([(82.7, 53.2)])[0]
    stump = ground.put([(81.5, 52.75)])[0]
    made = {"v_oldwood": [box(chest, along, (1.75, 0.62, 0.6)), tube([stump, stump + UP * 0.48, stump + UP * 0.481], [0.3, 0.29, 0.01], 16)], "paint_white": [], "v_hole": []}
    for x, y in ((83.92, 53.75), (84.42, 53.98)):
        foot = ground.put([(x, y)])[0]
        made["paint_white"] += [tube([foot, foot + UP * 0.7], [0.21, 0.25], 4), tube([foot + UP * 0.7, foot + UP * 0.92, foot + UP * 0.96], [0.27, 0.2, 0.06], 4)]
        made["v_hole"] += [box(foot + out * 0.2 + along * e * 0.09 + UP * 0.76, along, (0.12, 0.12, 0.03)) for e in (-1, 1)]
    return {k: join(v) for k, v in made.items()}


def shelter_inside(ground):
    a, b = np.array(TERRACE["b"]), np.array(TERRACE["a"])
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]])
    middle = (a + b) / 2
    turn = np.degrees(np.arctan2(*way[::-1]))
    inside = np.degrees(np.arctan2(*back[::-1]))
    table, red, green = middle + back * 2.5, middle + back * 1.7 - way * 1.15, middle + back * 2.2 + way * 1.2
    made = [long_table(ground, *table, turn), seat(ground, *red, turn, 1.5, "v_red", "v_bench_red", "v_red"), seat(ground, *green, turn + 180, 1.7, "v_plyold", "paint_green")]
    post = b + back * 0.3 - way * 0.2
    foot, way3, right = facing(ground.put([post])[0], inside + 180)
    made.append(card(foot + way3 * 0.09, way3, right, "v_phone", 0.32, 1.3, 0.55))
    braces = []
    for p, q in (((b + back * 0.3 - way * 0.2), (b + back * 1.7 - way * 0.2)), ((b + back * 4.5 - way * 0.2), (b + back * 3.1 - way * 0.2)), ((a + back * 4.5 + way * 1.6), (a + back * 4.5 + way * 3.2))):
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
    tyre = ground.put([a + way * 0.5 - back * 0.08])[0]
    ring = np.linspace(0, 2 * np.pi, 17)
    hoop = np.array([tyre + UP * 0.11 + np.array([np.cos(t), 0, np.sin(t)]) * 0.25 for t in ring])
    return {"v_shutter_black": box(foot + UP * 2.35 + out * 0.2, across, (3.1, 0.42, 0.3)), "paint_yellow": tube([post - UP * 0.2, post + UP * 1.15], [0.05, 0.05], 12), "wire": pipe(hoop, 0.1, 8)}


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
    spot = a + way * 0.12 + back * 0.3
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
    return {k: join(v) for k, v in made.items()}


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
    return {k: join(v) for k, v in made.items()}


def gather(road, dem, origin):
    g = Ground(road, dem, origin)
    made = [parapet(g, *pair) for pair in BRIDGE]
    made.append(built_plate(g, *BRIDGE[1]))
    made += [wall(g, "v_stone", points, high, 0.5) for points, high in HEDGE_WALL]
    made.append(roofed_fence(g, BROWN_WALL))
    made += [paint(g, *STOP_TEXT), stop_line(g, *STOP_LINE)]
    made += [street_sign(g, 70.75, 49.35, 5.0), ahead_sign(g, 71.75, 48.5, -5.0), waypost(g, 71.3, 48.95, 0.0), yield_sign(g, 72.15, 48.1, -110.0)]
    made += [banner(g, 70.5, 50.0, 20.0, "v_flag"), banner(g, 88.15, 49.45, 125.0, "v_nobori", 0.45, 1.9)]
    made += [postbox(g, 68.35, 44.85, -41.0), notice(g, 69.95, 46.35, -41.0), seat(g, 89.75, 49.95, 115.0, 1.9, "v_oldwood", "v_oldwood", "v_red")]
    made += [card(*facing(g.put([(63.55, 37.3)])[0], 35.0), "v_parking", 1.55, 0.8, 0.35, "v_oldwood"), card(*facing(g.put([(63.3, 37.0)])[0], 35.0), "v_fishfarm", 0.95, 0.72, 1.45)]
    made += [speed_sign(g, 137.0, 84.3, 135.0), shop_front(g), shelter_inside(g), shed_front(g), port_boxes(g), extinguisher(g), stamp_table(g), cone(g, 104.3, 76.0)]
    parts = {}
    for group in made:
        for name, part in group.items():
            collect(parts, name, part)
    return parts


__all__ = ["building", "card", "cone", "gather", "merged"]
