import numpy as np
from PIL import Image, ImageDraw

from . import seat
from .grid import ORIGIN
from .landmarks import box, quad, stand
from .lettering import fitted, load, weathered
from .mesh import dense_edge, to_track
from .roadside import guardrail
from .scenery import broadleaf, bush, join, put, tube
from .signs import SPOTS as SIGNS
from .signs import facing_way, pipe_fence, tagged_wall
from .street import TILE, board, fence, pipe, strip, towards
from .summit import road_height

UP = np.array([0.0, 1.0, 0.0])


def frame(road, s, side, gap, origin):
    foot, facing, _ = stand(road, s, side, gap, origin)
    return foot, facing, np.cross(UP, facing)


def sheet(centre, right, wide, high, look):
    a, b = centre - right * wide / 2, centre + right * wide / 2
    front = quad([a - UP * high / 2, b - UP * high / 2, b + UP * high / 2, a + UP * high / 2], double=False)
    if front[2][0] @ look < 0:
        front = quad([b - UP * high / 2, a - UP * high / 2, a + UP * high / 2, b + UP * high / 2], double=False)
    return front


def short_rail(road, side, start, end, kerb=0.0, origin=ORIGIN):
    rows = [{"kind": "kerb", "side": side, "start": start - 1.0, "end": end + 1.0}] if kerb else ()
    return {"rail": join(list(guardrail(road, None, side, start, end, origin, spacing=2.0, rows=rows).values()))}


def paved_height(road, s, flat, reach=10.0):
    k = np.flatnonzero(abs(road.s - s) < reach)
    f = np.linspace(0, 1, road.heights.shape[1])
    p = np.concatenate([road.position(f)[k], road.heights[k][..., None]], -1)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = [x.ravel() for x in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1])]
    t = np.concatenate([np.c_[q[0], q[2], q[1]], np.c_[q[0], q[3], q[2]]])
    a, b, c = (p.reshape(-1, 3)[t[:, n]] for n in range(3))
    v0, v1 = (b - a)[:, :2], (c - a)[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    good = abs(den) > 1e-12
    out, brink = np.zeros(len(flat)), np.concatenate([dense_edge(p[:, side], 0.02) for side in (0, -1)])
    for n, spot in enumerate(flat):
        v2 = spot - a[:, :2]
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1])[good] / den[good]
        w = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1])[good] / den[good]
        hit = np.flatnonzero((u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6))
        if len(hit):
            out[n] = (a[good][hit, 2] + u[hit] * (b - a)[good][hit, 2] + w[hit] * (c - a)[good][hit, 2]).max()
        else:
            out[n] = brink[np.hypot(*(brink[:, :2] - spot).T).argmin(), 2]
    return out


def skew_grate(road, s, skew=1.5, wide=0.3, fit=0.0, origin=ORIGIN, count=25):
    at = np.interp([s - skew, s + skew], road.s, np.arange(len(road.s)))
    ends = []
    for x, f in zip(at, (0.02, 0.98)):
        i = int(np.clip(x, 0, len(road.s) - 2))
        ends.append(road.position([f])[i, 0] * (i + 1 - x) + road.position([f])[i + 1, 0] * (x - i))
    middle = ends[0] + np.linspace(0, 1, count)[:, None] * (ends[1] - ends[0])
    way = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    flat = np.array([-way[1], way[0]]) * wide / 2
    lines = [middle + flat * m for m in (-1, 1)]
    p = np.concatenate([to_track(np.c_[line, paved_height(road, s, line) + 0.012 if fit else road_height(road, line) + 0.008], origin) for line in lines])
    along = np.linspace(0, np.linalg.norm(ends[1] - ends[0]), count)
    uv = np.r_[np.c_[along, np.zeros(count)], np.c_[along, np.ones(count)]]
    k = np.arange(count - 1)
    t = np.concatenate([np.c_[k, k + 1, k + count + 1], np.c_[k, k + count + 1, k + count]])
    return {"grate": towards((p, uv, np.tile(UP, (2 * count, 1)), t), UP)}


def lid(road, s, side, long=2.0, deep=1.5, gap=0.3, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap + deep / 2, origin)
    top = foot + UP * 0.07
    corners = [top + right * x * long / 2 + facing * y * deep / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    face = quad(corners, ((0, 0), (long, 0), (long, 3), (0, 3)), double=False)
    return {"grate": towards(face, UP), "concrete": box(foot - UP * 0.64, right, (long + 0.36, 0.7, deep + 0.36))}


def green_fence(road, side, start, end, high=1.5, gap=1.0, origin=ORIGIN):
    made = fence(road, side, start, end, high, 0.0, gap, origin)
    return {"chain": made["chain"], "paint_green": made["steel"]}


def green_gate(road, s, side, wide=3.6, high=1.8, gap=1.5, origin=ORIGIN):
    foot, _facing, right = frame(road, s, side, gap, origin)
    bars, nets = [], []
    for sign in (-1, 1):
        a, b = foot + right * sign * 0.04, foot + right * sign * wide / 2
        for p, r in ((a, 0.025), (b, 0.04)):
            bars.append(tube([p - UP * 0.3, p + UP * high], [r, r], 8))
        bars += [pipe([a + UP * h, b + UP * h], 0.022) for h in (0.1, high / 2, high - 0.03)]
        p, uv, n, t = strip(np.array([a, b]), UP * 0.1, UP * high)
        nets += [(p, uv * TILE, n, t), (p, uv * TILE, -n, t[:, ::-1])]
    return {"paint_green": join(bars), "chain": join(nets)}


def gauge(road, s, side, gap=2.0, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap, origin)
    panel = box(foot + UP * 4.0 + facing * 0.065, right, (0.6, 0.45, 0.04), tilt=0.6)
    boxes = [box(foot + UP * h + facing * 0.15, right, (0.2, 0.28, 0.12)) for h in (1.3, 1.9)]
    bands = [box(foot + UP * (h + e) - facing * 0.085, right, (0.17, 0.03, 0.17)) for h in (1.3, 1.9) for e in (0.04, 0.21)]
    return {"steel": join([tube([foot - UP * 0.5, foot + UP * 4.5], [0.07, 0.06], 12), *bands]), "bluewall": panel, "v_base": join(boxes)}


def waymark(road, s, side, gap=1.0, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap, origin)
    arms = [box(foot + UP * h + right * x * 0.36 + facing * 0.09, right, (0.8, 0.15, 0.035)) for h, x in ((1.2, 1), (1.0, -1))]
    return {"wood": join([box(foot - UP * 0.4, right, (0.14, 1.95, 0.14)), *arms])}


def trail_map(road, s, side, gap=1.6, roof=0.0, origin=ORIGIN, face="road"):
    foot, facing, right = facing_way(road, s, side, gap, face, origin)
    wide, high, low = 1.5, 1.0, 0.8
    posts = [box(foot + right * x - UP * 0.4, right, (0.1, 2.3, 0.1)) for x in (-0.82, 0.82)]
    bars = [box(foot + UP * h, right, (wide + 0.1, 0.07, 0.08)) for h in (low - 0.07, low + high)]
    back = box(foot + UP * low, right, (wide, high, 0.03))
    made = {"trailmap": sheet(foot + UP * (low + high / 2) + facing * 0.03, right, wide, high, facing)}
    made["wood"] = join([*posts, *bars, back])
    if roof:
        ridge = foot + UP * 2.25
        slopes = []
        for sign in (1, -1):
            eave = ridge + facing * sign * 0.5 - UP * 0.28
            ends = [eave - right * 1.05, eave + right * 1.05, ridge + right * 1.05, ridge - right * 1.05]
            slopes.append(quad(ends, ((0, 1), (2, 1), (2, 0), (0, 0))))
        made["roofing"] = join(slopes)
    return made


def plates(road, s, side, gap=0.9, high=1.7, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap, origin)
    middle = foot + UP * (high + 0.31)
    back = box(middle - UP * 0.31 - facing * 0.04, right, (0.24, 0.62, 0.05))
    return {"plate47": sheet(middle, right, 0.22, 0.6, facing), "steel": back}


def screen(road, s, side, gap=1.4, wide=2.0, high=1.5, posts=6, bars=3, origin=ORIGIN):
    foot, _facing, right = frame(road, s, side, gap, origin)
    upright = [box(foot + right * x - UP * 0.4, right, (0.09, high + 0.4, 0.09)) for x in np.linspace(-wide / 2, wide / 2, int(posts))]
    level = [box(foot + UP * h, right, (wide, 0.08, 0.08)) for h in ((0.25, 0.8, high - 0.1) if int(bars) == 3 else np.linspace(0.25, high - 0.1, int(bars)))]
    return {"steel": join([*upright, *level])}


def weir(road, s, side, gap=5.0, wide=3.2, high=1.6, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap, origin)
    low, top = foot - UP * 0.6 + facing * 0.3, foot + UP * high * 0.55
    a, b = right * wide / 2, right * (wide / 2 - 0.15)
    face = quad([low - a, low + a, top + b, top - b], double=True)
    rng, leaves, stems = np.random.default_rng(int(s * 10)), [], []

    def rooted(across, out):
        spot = foot + right * across + facing * out
        land = seat.level(spot[0] + origin[0], origin[1] - spot[2], spot[1])
        shelf = high * 0.55 if abs(across) < wide / 2 and -0.9 < out < 0.1 else -np.inf
        return np.array([spot[0], max(float(np.ravel(land)[0]), spot[1] + shelf), spot[2]])

    for _ in range(130):
        across, out = rng.uniform(-1.6, 1.6) * wide, rng.uniform(-4.0, 0.5)
        if abs(across) < 0.4 * wide and out > 0.1:
            continue
        p, uv, n, t = bush(rng, 9)
        leaves.append(put((p * rng.uniform(0.8, 1.5), uv, n, t), rooted(across, out) + UP * rng.uniform(0.0, 0.25), rng.uniform(0, 6.28)))
    for _ in range(11):
        across, out = rng.choice((-1, 1)) * rng.uniform(0.45, 1.6) * wide, rng.uniform(-4.0, -0.4)
        tree = broadleaf(rng.uniform(2.6, 4.6), rng, 18)
        root, turn = rooted(across, out), rng.uniform(0, 6.28)
        stems.append(put(tree["oak_bark"], root, turn))
        leaves.append(put(tree["leaf"], root, turn))
    return {"weirface": face, "leaf_dark": join(leaves), "oak_bark": join(stems)}


def stake(road, s, side, colour="paint_white", high=1.0, gap=0.6, origin=ORIGIN):
    foot, _, _ = frame(road, s, side, gap, origin)
    return {colour: tube([foot - UP * 0.3, foot + UP * high, foot + UP * (high + 0.03)], [0.04, 0.04, 0.005], 10)}


def plank(road, s, side, gap=0.8, high=1.2, origin=ORIGIN):
    foot, _facing, right = frame(road, s, side, gap, origin)
    return {"wood": box(foot - UP * 0.2, right, (0.2, high + 0.2, 0.03))}


def warned(road, s, side, picture="rocks", gap=0.8, face="up", origin=ORIGIN):
    made = board(road, s, side, f"diamond_{picture}", 0.6, 0.6, 1.7, gap, face, origin)
    plate = "plate_rocks" if "rock" in picture else "whiteboard"
    below = board(road, s, side, plate, 0.55, 0.22, 1.28, gap, face, origin)
    return {**made, plate: below[plate], "steel": join([made["steel"], below["steel"]])}


def faded(font, back, mark, seed, rows):
    image = Image.new("RGB", (256, 256), back)
    ink = tuple(int(0.4 * b + 0.6 * m) for b, m in zip(back, mark))
    high = 224 / len(rows)
    for j, row in enumerate(rows):
        wide = 224 / len(row)
        for i, letter in enumerate(row):
            fitted(image, font, letter, (16 + wide * i + wide * 0.08, 16 + high * j + high * 0.08, 16 + wide * (i + 1) - wide * 0.08, 16 + high * (j + 1) - high * 0.08), ink, "maru_h")
    return weathered(image, seed, rust=0.08, fade=0.12, edge=0.4, specks=0.15, stain=0.15)


def surprise(font, back, ink):
    image = Image.new("RGB", (362, 362), back)
    fitted(image, font, "!", (160, 96, 202, 266), ink, "maru_h")
    image = image.rotate(-45, resample=Image.Resampling.BICUBIC, fillcolor=back).crop((53, 53, 309, 309))
    ImageDraw.Draw(image).rectangle((8, 8, 247, 247), outline=ink, width=5)
    return weathered(image, 30, rust=0.1, fade=0.1, edge=0.3, specks=0.2, stain=0.1)


def pictures(font):
    def words(size, back, lines, edge=None):
        image = Image.new("RGB", size, back)
        draw = ImageDraw.Draw(image)
        for text, y, high, ink in lines:
            fit = load(str(font), "goth_b", int(min(high, size[0] * 0.9 / len(text))))
            draw.text((size[0] / 2, y), text, font=fit, fill=ink, anchor="mm")
        if edge:
            draw.rectangle((4, 4, size[0] - 5, size[1] - 5), outline=edge, width=8)
        return image

    white, ink, red, yellow = (222, 222, 214), (30, 30, 30), (186, 40, 34), (214, 172, 40)
    chart = Image.new("RGB", (768, 512), (150, 178, 120))
    draw = ImageDraw.Draw(chart)
    pick = np.random.default_rng(7)
    for _ in range(60):
        x, y, r = pick.uniform(0, 768), pick.uniform(0, 512), pick.uniform(20, 70)
        shade = int(pick.uniform(-18, 18))
        draw.ellipse((x - r, y - r * 0.6, x + r, y + r * 0.6), fill=(146 + shade, 176 + shade, 112 + shade))
    draw.line([(40, 450), (160, 380), (230, 400), (330, 300), (460, 280), (520, 190), (700, 120)], fill=(236, 232, 214), width=12, joint="curve")
    draw.line([(330, 300), (300, 180), (380, 90)], fill=red, width=7, joint="curve")
    draw.line([(520, 190), (470, 110), (380, 90)], fill=red, width=7, joint="curve")
    for x, y in ((160, 380), (330, 300), (520, 190), (380, 90)):
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=white, outline=ink, width=3)
    plate = Image.new("RGB", (192, 512), white)
    draw = ImageDraw.Draw(plate)
    draw.rectangle((0, 256, 192, 512), fill=(36, 78, 140))
    for y, colour in ((128, ink), (384, white)):
        draw.text((96, y), "47", font=load(str(font), "digit", 110), fill=colour, anchor="mm", stroke_width=3, stroke_fill=colour)
    draw.line((0, 256, 192, 256), fill=(90, 90, 86), width=8)
    return {
        "trailmap": chart.resize((512, 512)),
        "plate47": plate.resize((256, 256)),
        **{f"faded_{name}": faded(font, back, mark, 20 + i, rows) for i, (name, back, mark, rows) in enumerate((
            ("white", white, (96, 104, 120), "路肩注意"), ("yellow", yellow, (120, 70, 40), ("凍結", "注意")), ("brown", (112, 52, 38), (186, 176, 150), ("保安林", "東京都")),
            ("blue", (38, 78, 136), (170, 184, 196), "警笛鳴らせ"), ("black", (38, 38, 36), (150, 150, 144), ("立入", "禁止"))))},
        "diamond_plain": surprise(font, yellow, ink),
        "diamond_rocks": words((512, 512), yellow, [("落石", 190, 130, ink), ("注意", 330, 130, ink)]),
    }


def numbers(row):
    return [float(x) for x in (row.get("size") or "").split(";") if x]


SPANS = {"shortrail": short_rail, "greenfence": green_fence}
SPOTS = {"lid": lid, "greengate": green_gate, "gauge": gauge, "waymark": waymark, "trailmap": trail_map, "plates": plates, "screen": screen, "plank": plank, "weir": weir}


def parts(road, row):
    style, _, choice = row["style"].partition("/")
    given = numbers(row)
    if style == "tagwall":
        return tagged_wall(road, row["side"], row["start"], row["end"], *given)
    if style == "pipefence":
        return pipe_fence(road, row["side"], row["start"], row["end"], *given)
    if style in SIGNS:
        return SIGNS[style](road, row["start"], row["side"], choice, *given)
    if style in SPANS:
        return SPANS[style](road, row["side"], row["start"], row["end"], *given)
    if style == "skewgrate":
        return skew_grate(road, row["start"], *given)
    if style == "stake":
        return stake(road, row["start"], row["side"], choice or "paint_white", *given)
    if style == "warned":
        picture, _, face = choice.partition("/")
        return warned(road, row["start"], row["side"], picture, *given, face=face or "up")
    if style == "trailmap":
        return trail_map(road, row["start"], row["side"], *given, face=choice or "road")
    return SPOTS[style](road, row["start"], row["side"], *given)
