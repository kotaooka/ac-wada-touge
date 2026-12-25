import numpy as np

from .hardware import lathe
from .landmarks import box, quad
from .mesh import to_track
from .scenery import join
from .street import pipe
from .summit import stone
from .village import UP, collect

SPAN = (3288.0, 3300.5)
SIDE = "right"
PADS = ((3288.0, 3291.0, 0.2, 1.9), (3291.0, 3294.0, 0.2, 2.2), (3294.0, 3297.0, 0.2, 2.6), (3297.0, 3300.4, 0.2, 2.7))
FRONT = 0.2
RIDGE = 0.75
TILE = 2.0
LEAN_END, GABLE = 6.6, (6.5, 12.2)
LOG = "v_oldwood_up"
OPEN = (0.0, 8.2)
BOARDED = (8.7, 12.1)
BACK = 2.65
GRAVEL_LIFT = 0.02


def rod(a, b, radius, sides=8):
    long = np.linalg.norm(b - a)
    p, uv, n, t = lathe(a, b - a, [0.0, radius, radius * 0.93, 0.0], [0.0, 0.0, long, long], sides, u=(0.0, 0.3), v=[0.0, 0.03, long, long + 0.03])
    return p, uv * [1.0, 1 / TILE], n, t


class Frame:
    def __init__(self, road, origin, span=SPAN, side=SIDE):
        edge, z = (road.right, road.heights[:, 0]) if side == "right" else (road.left, road.heights[:, -1])

        def at(s):
            return np.array([*(np.interp(s, road.s, edge[:, k]) for k in (0, 1)), np.interp(s, road.s, z)])

        a, b = at(span[0]), at(span[1])
        middle = np.array([np.interp(np.mean(span), road.s, road.centre[:, k]) for k in (0, 1)])
        self.long = float(np.hypot(*(b - a)[:2]))
        way = (b - a)[:2] / self.long
        back = np.array([-way[1], way[0]])
        back = -back if (middle - a[:2]) @ back > 0 else back
        self.start = to_track(a[None], origin)[0]
        self.along = to_track(np.r_[a[:2] + way, a[2]][None], origin)[0] - self.start
        self.back = to_track(np.r_[a[:2] + back, a[2]][None], origin)[0] - self.start
        self.fall = (b[2] - a[2]) / self.long
        rim = np.array([at(s) for s in np.linspace(span[0] - 2, span[1] + 2, 34)])[:, :2] - a[:2]
        self.rim = rim @ way, rim @ back

    def __call__(self, x, y, h):
        return self.start + self.along * x + self.back * (y + np.interp(x, *self.rim)) + UP * (h + self.fall * x)


def lean_roof(x, y):
    return 1.98 + 0.03 * x - 0.17 * y


def gable_roof(x, y):
    top = np.interp(x, GABLE, (2.2, 2.34))
    return top - (0.17 * (RIDGE - y) if y < RIDGE else 0.18 * (y - RIDGE))


def sheet(at, corners, sideways=False, shift=0.0):
    c = np.array([at(*k) for k in corners])
    wide, high = c[1] - c[0], c[3] - c[0]
    along = wide / np.linalg.norm(wide)
    down = -(high - along * (high @ along))
    down /= np.linalg.norm(down)
    uv = np.c_[(c - c[0]) @ along + shift, (c - c[0]) @ down] / TILE
    return quad(c, uv=uv[:, ::-1] if sideways else uv)


def boards(at, start, end, low, top, seed, wide=0.17, face="front", gap=0.012, ragged=0.03):
    rng = np.random.default_rng(seed)
    length = end - start
    count = max(round(length / wide), 1)
    made = []
    for k in range(count):
        u0, u1 = start + length * k / count + gap / 2, start + length * (k + 1) / count - gap / 2
        out, foot = rng.uniform(-0.012, 0.012), low + rng.uniform(-ragged, ragged)
        corners = ((u0, foot), (u1, foot), (u1, top(u1)), (u0, top(u0)))
        made.append(sheet(at, [(u, face[1] + out, h) if face[0] == "along" else (face[1] + out, u, h) for u, h in corners], shift=rng.uniform(0, 2)))
    return made


def tins(at, start, end, y, low, high, seed, wide=0.75, sideways=False):
    rng = np.random.default_rng(seed)
    count = max(round((end - start) / wide), 1)
    made = []
    for k in range(count):
        a, b = start + (end - start) * k / count, start + (end - start) * (k + 1) / count + 0.04
        out, lift, tip = y + 0.012 * (k % 2), rng.uniform(-0.03, 0.03), rng.uniform(-0.02, 0.02)
        made.append(sheet(at, [(a, out, low + lift), (b, out, low + lift + tip), (b, out, high(b) + tip if callable(high) else high + lift + tip), (a, out, high(a) if callable(high) else high + lift)], sideways, rng.uniform(0, 2)))
    return made


def roofing(at, start, end, front, back, roof, seed, wide=0.72):
    rng = np.random.default_rng(seed)
    count = round((end - start) / wide)
    made = []
    for k in range(count):
        a, b = start + (end - start) * k / count, start + (end - start) * (k + 1) / count + 0.05
        lift, slide = 0.012 * (k % 2), rng.uniform(-0.05, 0.05)
        y0, y1 = front(a) + slide, back(a) + slide
        for sink in (0.0, 0.012):
            made.append(sheet(at, [(a, y0, roof(a, y0) + lift - sink), (b, y0, roof(b, y0) + lift - sink), (b, y1, roof(b, y1) + lift - sink), (a, y1, roof(a, y1) + lift - sink)], shift=rng.uniform(0, 2)))
    return made


def open_shed(at):
    made, roofs = {}, {}
    add = lambda name, *pieces: [collect(made, name, piece) for piece in pieces]
    lift = lambda name, *pieces: [collect(roofs, name, piece) for piece in pieces]
    front, back = (lambda x: np.interp(x, (0.0, 3.0, 6.6), (-0.42, -0.72, -0.85))), (lambda x: np.interp(x, (0.0, 3.5), (1.5, 2.2)))
    under = lambda x, y: (lean_roof(x, y) if x < LEAN_END else gable_roof(x, y)) - 0.04
    lift("v_tin_brown", *roofing(at, -0.15, LEAN_END, front, back, lean_roof, 11))
    lift("v_oldwood", sheet(at, [(-0.12, front(0) + 0.05, under(0, front(0)) - 0.13), (3.0, front(3) + 0.05, under(3, front(3)) - 0.13), (3.0, front(3) + 0.05, under(3, front(3))), (-0.12, front(0) + 0.05, under(0, front(0)))], True))
    lift("v_oldwood", sheet(at, [(3.0, front(3) + 0.05, under(3, front(3)) - 0.13), (6.5, front(6.5) + 0.05, under(6.5, front(6.5)) - 0.13), (6.5, front(6.5) + 0.05, under(6.5, front(6.5))), (3.0, front(3) + 0.05, under(3, front(3)))], True))
    for x in np.arange(0.1, LEAN_END, 0.75):
        lift(LOG, rod(at(x, front(x) - 0.08, under(x, front(x)) - 0.05), at(x, back(x) - 0.05, under(x, back(x)) - 0.05), 0.042, 7))
    beam = [at(x, FRONT, under(x, FRONT) - 0.18) for x in (-0.25, LEAN_END)]
    add(LOG, rod(*beam, 0.085, 9), rod(at(LEAN_END - 0.4, FRONT, under(6.6, FRONT) - 0.2), at(OPEN[1] + 0.25, FRONT, under(8.2, FRONT) - 0.12), 0.085, 9))
    add(LOG, rod(at(-0.2, 1.3, under(0, 1.3) - 0.14), at(OPEN[1], back(4) - 0.08, under(4, 2.1) - 0.1), 0.06, 7))
    for x, size in ((0.08, 0.06), (0.42, 0.045), (0.72, 0.06), (2.75, 0.07), (5.2, 0.065), (5.5, 0.055), (8.1, 0.075)):
        add(LOG, rod(at(x, FRONT, -0.35), at(x, FRONT, under(x, FRONT) - 0.12), size, 9))
    add("v_oldwood_up", box(at(OPEN[1] + 0.02, FRONT + 0.16, -0.3), at.along, (0.12, under(8.2, FRONT) + 0.24, 0.12)))
    rear = lambda x: float(back(x)) - 0.12
    add("v_tin_moss", *[piece for a, b in ((0.0, 1.2), (1.2, 2.4), (2.4, 3.8)) for piece in tins(at, a, b, rear((a + b) / 2), -0.5, lambda x: under(x, rear(x)) - 0.02, int(a * 10) + 3)])
    add("v_shutter", sheet(at, [(3.8, rear(4) - 0.02, 0.05), (5.05, rear(4) - 0.02, 0.05), (5.05, rear(4) - 0.02, 1.62), (3.8, rear(4) - 0.02, 1.62)]))
    add("v_tin_moss", sheet(at, [(3.8, rear(4), -0.5), (5.05, rear(4), -0.5), (5.05, rear(4), 0.1), (3.8, rear(4), 0.1)]))
    for n, (a, b, high) in enumerate(((5.1, 5.85, 1.7), (5.98, 6.7, 1.62), (6.78, 7.4, 1.72), (7.55, 8.2, 1.55))):
        add("v_tin_grey" if n % 2 else "v_tin_moss", sheet(at, [(a, rear(6), -0.5), (b, rear(6), -0.5), (b + 0.03, rear(6), high - 0.03), (a, rear(6), high)]))
    add("v_oldwood_up", sheet(at, [(6.2, 1.25, 0.1), (7.0, 1.4, 0.1), (7.1, 1.95, 1.5), (6.3, 1.9, 1.52)]))
    for h in (0.5, 1.25):
        add(LOG, rod(at(0.0, rear(4) - 0.08, h), at(3.8, rear(4) - 0.08, h), 0.03, 6), rod(at(5.05, rear(6) - 0.06, h), at(OPEN[1], rear(6) - 0.06, h), 0.03, 6))
    side = lambda y: under(0, y) - 0.02
    add("v_tin_grey", sheet(at, [(0, 0.24, -0.4), (0, 0.95, -0.4), (0, 0.95, side(0.95)), (0, 0.24, side(0.24))]))
    add("v_tin_blue", sheet(at, [(-0.015, 0.9, 0.1), (-0.015, 1.42, 0.1), (-0.015, 1.42, side(1.42)), (-0.015, 0.9, side(0.9))]))
    add("v_tin_grey", sheet(at, [(0, 0.9, -0.4), (0, 1.42, -0.4), (0, 1.42, 0.2), (0, 0.9, 0.2)]))
    for h in (0.55, 1.3):
        add(LOG, rod(at(-0.04, 0.1, h), at(-0.04, 1.45, h + 0.02), 0.028, 6))
    for a, b in ((0.0, 2.75), (2.75, 5.35), (5.35, 8.2)):
        add("v_oldwood", sheet(at, [(a, FRONT + 0.05, 0.1), (b, FRONT + 0.05, 0.1), (b, 2.1 if b > 3 else 1.6, 0.1), (a, 2.1 if a > 3 else 1.4, 0.1)], True))
        add("v_oldwood", sheet(at, [(a, FRONT + 0.05, -0.4), (b, FRONT + 0.05, -0.4), (b, FRONT + 0.05, 0.1), (a, FRONT + 0.05, 0.1)], True))
    add("v_plyold", sheet(at, [(0.78, FRONT + 0.02, 0.55), (2.7, FRONT + 0.02, 0.57), (2.7, FRONT + 0.02, 1.2), (0.78, FRONT + 0.02, 1.18)]))
    add("v_tin_blue", sheet(at, [(0.9, 0.06, 0.0), (2.35, 0.05, -0.02), (2.45, FRONT - 0.02, 0.82), (1.0, FRONT - 0.02, 0.88)], True))
    for h, size in ((0.85, 0.04), (0.32, 0.035)):
        add("tea_plank", box(at(3.98, FRONT, h - size), at(5.2, FRONT, h) - at(2.75, FRONT, h), (2.5, size * 2, 0.045)))
    for x, high in ((3.1, 0.98), (3.55, 0.92), (4.0, 1.0), (4.45, 0.93), (4.9, 0.97)):
        add("tea_plank", box(at(x, FRONT - 0.045, 0.02), at.along, (0.075, high, 0.03), tilt=0.0))
    add("v_tin_grey", *tins(at, 2.8, 5.15, FRONT + 0.05, -0.05, 0.3, 21, 1.2, True))
    add("v_tin_grey", *tins(at, 5.55, 8.05, FRONT + 0.02, 0.0, 0.74, 22, 1.25, True))
    add(LOG, rod(at(5.5, FRONT, 0.76), at(8.1, FRONT, 0.78), 0.032, 7))
    for a, b, h in ((0.72, 2.75, 1.42), (2.75, 5.2, 1.3), (5.5, 8.1, 1.25)):
        u = np.linspace(0, 1, 9)
        add("wire", pipe(np.array([at(a + (b - a) * k, FRONT - 0.02, h - 0.5 * k * (1 - k)) for k in u]), 0.009, 5))
    for k, (x, y, h) in enumerate(((3.0, 1.5, 0.2), (3.0, 1.68, 0.2), (3.0, 1.59, 0.35), (3.0, 1.85, 0.2), (3.0, 1.77, 0.35), (3.02, 1.68, 0.5))):
        add(LOG, rod(at(x + 0.05 * (k % 3), y - 0.25, h), at(x + 0.72, y - 0.22, h), 0.075, 8))
    add("v_oldwood", box(at(0.6, 1.0, 0.1), at.along, (0.8, 0.42, 0.45)), box(at(1.5, 1.05, 0.1), at.along, (0.6, 0.62, 0.5)))
    add("v_plyold", box(at(1.45, 1.05, 0.72), at.along, (0.42, 0.28, 0.32)), box(at(7.5, 1.3, 0.1), at.along, (0.55, 0.5, 0.45)))
    return made, roofs


def gravel(at, x0, x1, y0, y1, ground=None, step=0.12):
    u, v = (np.linspace(a, b, max(int(np.ceil((b - a) / step)), 1) + 1) for a, b in ((x0, x1), (y0, y1)))
    x, y = (g.ravel() for g in np.meshgrid(u, v, indexing="ij"))
    p = np.array([at(a, b, 0.03) for a, b in zip(x, y)])
    if ground is not None:
        p[:, 1] = ground.dem.sample(p[:, 0] + ground.origin[0], ground.origin[1] - p[:, 2]) + GRAVEL_LIFT
    k = np.arange(len(p)).reshape(len(u), len(v))
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    t = np.concatenate([np.c_[a, c, b], np.c_[a, d, c]])
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    if face[:, 1].sum() < 0:
        t, face = t[:, ::-1], -face
    n = np.zeros_like(p)
    for i in range(3):
        np.add.at(n, t[:, i], face)
    return p, np.c_[x, y] / TILE, n / np.linalg.norm(n, axis=1, keepdims=True), t


def boarded_shed(at, ground=None):
    made, roofs = {}, {}
    add = lambda name, *pieces: [collect(made, name, piece) for piece in pieces]
    lift = lambda name, *pieces: [collect(roofs, name, piece) for piece in pieces]
    a, b = BOARDED
    bay = 10.9
    under = lambda x, y: gable_roof(x, y) - 0.04
    lift("v_tin_brown", *roofing(at, *GABLE, lambda x: -1.18, lambda x: RIDGE, gable_roof, 31), *roofing(at, *GABLE, lambda x: RIDGE, lambda x: 3.05, gable_roof, 32))
    ridge = [at(x, RIDGE, gable_roof(x, RIDGE) + 0.02) for x in (GABLE[0], GABLE[1] + 0.05)]
    add("v_tin_dark", rod(*ridge, 0.045, 7))
    for y in (FRONT, RIDGE, BACK):
        x0 = 8.35 if y == FRONT else 6.5
        add(LOG, rod(at(x0, y, under(x0, y) - 0.08), at(GABLE[1] + 0.2, y, under(GABLE[1], y) - 0.08), 0.075, 8))
    for x in np.arange(6.65, GABLE[1], 0.78):
        for y0, y1 in ((-1.22, RIDGE), (RIDGE, 3.0)):
            lift(LOG, rod(at(x, y0, under(x, y0) - 0.035), at(x, y1, under(x, y1) - 0.035), 0.036, 6))
    lift("v_oldwood", sheet(at, [(GABLE[0], -1.14, under(6.5, -1.14) - 0.12), (GABLE[1], -1.14, under(12.2, -1.14) - 0.12), (GABLE[1], -1.14, under(12.2, -1.14)), (GABLE[0], -1.14, under(6.5, -1.14))], True))
    for x in (a, 9.55, 10.2, bay, b):
        add(LOG, rod(at(x, FRONT, -0.35), at(x, FRONT, under(x, FRONT) - 0.08), 0.062, 9))
    head = lambda y, x=a: lambda u: under(u, y) - 0.02
    window = (9.65, 10.1, 1.15, 1.5)
    front = FRONT + 0.05
    add("v_oldwood_up", *boards(at, a, window[0], -0.12, head(front), 41, face=("along", front)), *boards(at, window[1], bay, -0.12, head(front), 42, face=("along", front)))
    add("v_oldwood_up", *boards(at, window[0], window[1], -0.12, lambda u: window[2], 43, face=("along", front), ragged=0.01), *boards(at, window[0], window[1], window[3], head(front), 44, face=("along", front), ragged=0.0))
    add("v_glass_wood", sheet(at, [(window[0], front + 0.03, window[2]), (window[1], front + 0.03, window[2]), (window[1], front + 0.03, window[3]), (window[0], front + 0.03, window[3])]))
    for h in window[2:]:
        add("v_eaves", box(at(np.mean(window[:2]), front - 0.02, h - 0.02), at.along, (0.55, 0.04, 0.05)))
    for h in (0.45, 1.55):
        add("v_oldwood", box(at((a + bay) / 2, front - 0.03, h), at(bay, front, h) - at(a, front, h), (bay - a, 0.07, 0.03)))
    add("v_oldwood_up", *boards(at, front, BACK, -0.3, lambda u: under(a, u) - 0.02, 45, face=("across", a)))
    add("v_oldwood_up", *boards(at, front, BACK, -0.3, lambda u: under(bay, u) - 0.02, 46, face=("across", bay)))
    door = (1.75, 2.42)
    add("v_oldwood_up", *boards(at, front, door[0], -0.3, lambda u: under(b, u) - 0.02, 47, face=("across", b)), *boards(at, door[1], BACK, -0.3, lambda u: under(b, u) - 0.02, 48, face=("across", b)))
    add("v_oldwood_up", *boards(at, *door, 1.72, lambda u: under(b, u) - 0.02, 49, face=("across", b), ragged=0.0), *boards(at, *door, -0.3, lambda u: 0.72, 50, face=("across", b + 0.02), ragged=0.0))
    add("v_orangecloth", sheet(at, [(b - 0.05, door[0], 0.7), (b - 0.05, door[1], 0.7), (b - 0.05, door[1], 1.72), (b - 0.05, door[0], 1.72)]))
    across = at.back
    for y in np.linspace(*door, 5):
        add("v_eaves", box(at(b + 0.03, y, 0.7), at.along, (0.03, 1.04, 0.03)))
    for h in (0.7, 1.05, 1.38, 1.7):
        add("v_eaves", box(at(b + 0.035, np.mean(door), h), across, (door[1] - door[0], 0.035, 0.03)))
    add("v_oldwood_up", *boards(at, a, b, -0.6, lambda u: under(u, BACK) - 0.02, 51, face=("along", BACK)))
    inner = 1.55
    rng = np.random.default_rng(52)
    for h in np.arange(0.0, 1.95, 0.19):
        out = inner + rng.uniform(-0.01, 0.01)
        add("v_oldwood", sheet(at, [(bay, out, h), (b, out, h), (b, out, min(h + 0.18, under(b, inner) - 0.02)), (bay, out, min(h + 0.18, under(bay, inner) - 0.02))], True, rng.uniform(0, 2)))
    add(LOG, rod(at(bay + 0.05, inner - 0.06, 0.05), at(b - 0.08, inner - 0.06, 1.85), 0.035, 7))
    add("v_gravel", gravel(at, bay, b, 0.05, inner, ground))
    add("v_tin_grey", sheet(at, [(OPEN[1] + 0.06, 0.55, -0.4), (a - 0.02, 0.5, -0.4), (a - 0.02, 0.5, 1.75), (OPEN[1] + 0.06, 0.55, 1.7)]))
    add("v_blackboard", box(at(8.47, 0.35, -0.3), at.along, (0.1, 2.15, 0.1)))
    return made, roofs


def clutter(at):
    made = {}
    rng = np.random.default_rng(61)
    for x in (0.25, 0.6, 2.6, 3.0, 5.3, 5.75, 6.4, 7.9, 8.5, 8.9, 9.4, 10.1, 10.75, 12.15):
        size = rng.uniform((0.2, 0.13, 0.13), (0.36, 0.22, 0.18))
        collect(made, "v_stone", stone(at(x, 0.24, size[1] * 0.3), size, int(rng.integers(1e6)), 0.75, 0.12, rng.uniform(0, 3)))
    collect(made, LOG, rod(at(6.0, 0.13, 0.06), at(7.75, 0.14, 0.06), 0.06, 8))
    collect(made, LOG, rod(at(3.2, 0.12, 0.05), at(4.7, 0.11, 0.05), 0.05, 8))
    collect(made, "v_whitewall", stone(at(5.0, 0.2, 0.13), (0.42, 0.28, 0.2), 7, 0.7, 0.08, 0.3))
    return made


def merged(groups):
    made = {}
    for part in groups:
        for name, pieces in part.items():
            made.setdefault(name, []).extend(pieces)
    return {name: join(pieces) for name, pieces in made.items()}


def gather(road, origin, ground=None):
    at = Frame(road, origin)
    return merged([open_shed(at)[0], boarded_shed(at, ground)[0], clutter(at)])


def eaves(road, origin):
    at = Frame(road, origin)
    return merged([open_shed(at)[1], boarded_shed(at)[1]])
