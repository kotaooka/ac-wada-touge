import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .grid import ORIGIN
from .landmarks import box, quad, stand
from .mesh import to_track
from .roadside import guardrail
from .scenery import join, tube
from .street import TILE, board, fence, pipe, strip, towards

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


def short_rail(road, side, start, end, origin=ORIGIN):
    return {"rail": join(list(guardrail(road, None, side, start, end, origin, spacing=2.0).values()))}


def skew_grate(road, s, skew=1.5, wide=0.3, origin=ORIGIN):
    f = np.linspace(0.02, 0.98, 13)
    i = np.array([int(np.argmin(abs(road.s - (s + skew * (2 * x - 1))))) for x in f])
    k = np.arange(13)
    middle = np.c_[road.position(f)[i, k], road.surface(f)[i, k]]
    way = np.gradient(middle, axis=0)
    way /= np.linalg.norm(way[:, :2], axis=1, keepdims=True)
    flat = np.c_[-way[:, 1], way[:, 0]] * wide / 2
    ahead = road.centre[i + 1] - road.centre[i - 1]
    tilt = (road.surface(f)[i + 1, k] - road.surface(f)[i - 1, k]) / (ahead**2).sum(1)
    lift = (flat * ahead).sum(1) * tilt
    p = np.concatenate([to_track(np.c_[middle[:, :2] + flat * m, middle[:, 2] + lift * m + 0.006], origin) for m in (-1, 1)])
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
    uv = np.r_[np.c_[along, np.zeros(13)], np.c_[along, np.ones(13)]]
    k = np.arange(12)
    t = np.concatenate([np.c_[k, k + 1, k + 14], np.c_[k, k + 14, k + 13]])
    return {"grate": towards((p, uv, np.tile(UP * np.sign(np.cross(p[1] - p[0], p[14] - p[0])[1]), (26, 1)), t), UP)}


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
    panel = box(foot + UP * 4.0 + facing * 0.12, right, (0.6, 0.45, 0.04), tilt=0.6)
    boxes = [box(foot + UP * h + facing * 0.2, right, (0.4, 0.5, 0.25)) for h in (1.1, 1.9)]
    return {"steel": tube([foot - UP * 0.5, foot + UP * 4.5], [0.07, 0.06], 12), "bluewall": panel, "whiteboard": join(boxes)}


def waymark(road, s, side, gap=1.0, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap, origin)
    arms = [box(foot + UP * h + right * x * 0.36 + facing * 0.09, right, (0.8, 0.15, 0.035)) for h, x in ((1.2, 1), (1.0, -1))]
    return {"wood": join([box(foot - UP * 0.4, right, (0.14, 1.95, 0.14)), *arms])}


def trail_map(road, s, side, gap=1.6, roof=0.0, origin=ORIGIN):
    foot, facing, right = frame(road, s, side, gap, origin)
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


def screen(road, s, side, gap=1.4, wide=2.0, high=1.5, origin=ORIGIN):
    foot, _facing, right = frame(road, s, side, gap, origin)
    upright = [box(foot + right * x - UP * 0.4, right, (0.09, high + 0.4, 0.09)) for x in np.linspace(-wide / 2, wide / 2, 6)]
    level = [box(foot + UP * h, right, (wide, 0.08, 0.08)) for h in (0.25, 0.8, high - 0.1)]
    return {"steel": join([*upright, *level])}


def stake(road, s, side, colour="paint_white", high=1.0, gap=0.6, origin=ORIGIN):
    foot, _, _ = frame(road, s, side, gap, origin)
    return {colour: tube([foot - UP * 0.3, foot + UP * high, foot + UP * (high + 0.03)], [0.04, 0.04, 0.005], 10)}


def plank(road, s, side, gap=0.8, high=1.2, origin=ORIGIN):
    foot, _facing, right = frame(road, s, side, gap, origin)
    return {"wood": box(foot - UP * 0.2, right, (0.2, high + 0.2, 0.03))}


def warned(road, s, side, picture="rocks", gap=0.8, face="up", origin=ORIGIN):
    made = board(road, s, side, f"diamond_{picture}", 0.6, 0.6, 1.7, gap, face, origin)
    below = board(road, s, side, "whiteboard", 0.45, 0.2, 1.3, gap, face, origin)
    return {**made, "whiteboard": below["whiteboard"], "steel": join([made["steel"], below["steel"]])}


def faded(back, mark, seed, lines=6):
    pick = np.random.default_rng(seed)
    image = Image.new("RGB", (256, 256), back)
    draw = ImageDraw.Draw(image)
    for y in np.linspace(60, 200, lines):
        x, end = pick.uniform(40, 80), pick.uniform(150, 215)
        draw.line((x, y, end, y), fill=tuple(int(0.45 * b + 0.55 * m) for b, m in zip(back, mark)), width=9)
    return image


def pictures(font):
    def words(size, back, lines, edge=None):
        image = Image.new("RGB", size, back)
        draw = ImageDraw.Draw(image)
        for text, y, high, ink in lines:
            fit = ImageFont.truetype(font, int(min(high, size[0] * 0.9 / len(text))))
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
        draw.text((96, y), "47", font=ImageFont.truetype(font, 120), fill=colour, anchor="mm")
    draw.line((0, 256, 192, 256), fill=(90, 90, 86), width=8)
    ring = Image.new("RGB", (256, 256), red)
    draw = ImageDraw.Draw(ring)
    draw.ellipse((30, 30, 226, 226), fill=(34, 70, 150))
    draw.line((58, 58, 198, 198), fill=red, width=24)
    return {
        "round_nopark": ring,
        "slow": words((512, 512), white, [("徐行", 130, 150, red)] + [("――――――――", y, 34, (96, 96, 92)) for y in (250, 300, 350, 400, 450)], ink),
        "rockfall": words((256, 1024), yellow, [(t, 140 + 248 * i, 190, red) for i, t in enumerate("落石注意")], ink).resize((256, 512)),
        "trailmap": chart.resize((512, 512)),
        "plate47": plate.resize((256, 256)),
        "dumping": words((320, 576), yellow, [("不法投棄", 190, 90, red), ("禁止", 370, 130, red)], ink).resize((256, 512)),
        **{f"faded_{name}": faded(back, mark, 20 + i) for i, (name, back, mark) in enumerate((
            ("white", white, (96, 104, 120)), ("yellow", yellow, (120, 70, 40)), ("brown", (112, 52, 38), (186, 176, 150)),
            ("blue", (38, 78, 136), (170, 184, 196)), ("black", (38, 38, 36), (150, 150, 144))))},
        "diamond_plain": faded(yellow, (110, 92, 40), 30, 2),
        "diamond_rocks": words((512, 512), yellow, [("落石", 190, 130, ink), ("注意", 330, 130, ink)]),
    }


def numbers(row):
    return [float(x) for x in (row.get("size") or "").split(";") if x]


SPANS = {"shortrail": short_rail, "greenfence": green_fence}
SPOTS = {"lid": lid, "greengate": green_gate, "gauge": gauge, "waymark": waymark, "trailmap": trail_map, "plates": plates, "screen": screen, "plank": plank}


def parts(road, row):
    style, _, choice = row["style"].partition("/")
    given = numbers(row)
    if style in SPANS:
        return SPANS[style](road, row["side"], row["start"], row["end"], *given)
    if style == "skewgrate":
        return skew_grate(road, row["start"], *given)
    if style == "stake":
        return stake(road, row["start"], row["side"], choice or "paint_white", *given)
    if style == "warned":
        picture, _, face = choice.partition("/")
        return warned(road, row["start"], row["side"], picture, *given, face=face or "up")
    return SPOTS[style](road, row["start"], row["side"], *given)
