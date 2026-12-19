from itertools import pairwise

import numpy as np

from .facades import planks, squared
from .landmarks import box, quad
from .lettering import lines, noise, step, weathered, write
from .scenery import join, tube
from .shopfronts import BLUE, INK, NAVY, RED, WHITE, blank, cloth, column
from .summit import stone
from .village import HOUSES, UP, collect, flat
from .walls import grain, picture


def plywood():
    a = planks((152, 130, 104), 5, 701, wear=0.08) * np.clip(grain(702, (512, 512), (1, 1, 1), (70, 3), 0.1), 0.7, 1.25)
    y, x = np.mgrid[0:512, 0:512]
    rng = np.random.default_rng(703)
    for _ in range(150):
        cx, cy = rng.uniform(0, 512, 2)
        d = np.hypot(x - cx, (y - cy) / 1.4)
        a *= (1 - 0.6 * np.clip(1 - d / rng.uniform(2.5, 5), 0, 1))[..., None]
    low = (np.clip((y - 330) / 180, 0, 1) * step(noise(704, (512, 512), (30, 12)), -0.8, 1.2))[..., None] * 0.55
    return picture(a * (1 - low) + np.array([86, 80, 66]) * low)


def pictures(font):
    made = {"v_innply": plywood()}
    image, draw = blank((128, 512), (34, 84, 158))
    column(draw, font, "終点到着後に", 92, 14, 330, 46, WHITE, "heavy")
    column(draw, font, "車内点検実施", 38, 150, 490, 46, WHITE, "heavy")
    made["v_lastbus"] = weathered(image, 705, rust=0.06, edge=0.25, specks=0.03)
    for name, back, foot in (("v_thief", (34, 132, 84), (224, 224, 216)), ("v_thief_red", (196, 70, 56), (222, 218, 208))):
        image, draw = blank((128, 512), back)
        column(draw, font, "空巣ねらい注意", 64, 28, 432, 60, WHITE, "heavy")
        draw.rectangle((0, 448, 127, 511), fill=foot)
        write(draw, font, "防犯協会", (64, 480), 26, INK, "print", "mm", 110)
        made[name] = weathered(image, 706, rust=0.08, edge=0.25, specks=0.04)
    image, draw = blank((128, 512), (40, 150, 206))
    column(draw, font, "みんなで創ろう", 92, 22, 366, 46, WHITE, "heavy")
    column(draw, font, "育てよう地域の絆", 38, 22, 366, 42, (246, 226, 90), "heavy")
    write(draw, font, "町会・自治会", (64, 396), 20, WHITE, "print", "mm", 116)
    for k, colour in enumerate(((232, 120, 96), (246, 206, 92), (120, 190, 110))):
        draw.ellipse((10 + 38 * k, 430, 42 + 38 * k, 462), fill=colour)
        draw.rectangle((14 + 38 * k, 462, 38 + 38 * k, 496), fill=colour)
    made["v_bond"] = cloth(image, 707, 2)
    made["v_tarpgreen"] = picture(grain(708, (256, 256), (24, 122, 92), (8, 16), 0.2))
    made["v_crate"] = picture(np.where(((np.arange(256) // 16 % 2)[:, None] * (np.arange(256) // 16 % 2)[None])[..., None], -90, 0) * 1.0 + np.array([150, 116, 78]))
    image, draw = blank((384, 512), (216, 216, 208))
    write(draw, font, "お 知 ら せ", (192, 36), 36, RED, "heavy")
    lines(draw, font, 24, 360, range(66, 190, 18), INK, 709, 11)
    rng = np.random.default_rng(710)
    path = np.c_[np.linspace(40, 340, 13), 320 + 60 * np.sin(np.linspace(0, 5, 13)) + rng.normal(0, 9, 13)]
    draw.line([tuple(p) for p in path], fill=(90, 92, 92), width=5, joint="curve")
    draw.line([tuple(p) for p in path[4:8]], fill=RED, width=7, joint="curve")
    lines(draw, font, 24, 360, range(420, 500, 18), INK, 711, 11)
    made["v_localmap"] = weathered(image, 712, rust=0, edge=0.15, specks=0.03)
    image, draw = blank((256, 1024), (206, 208, 206))
    draw.rectangle((0, 0, 255, 330), fill=(236, 206, 44))
    write(draw, font, "西東京バス", (128, 36), 34, RED, "heavy", "mm", 190)
    draw.rectangle((0, 66, 255, 142), fill=BLUE)
    write(draw, font, "陣馬高原下", (128, 104), 48, WHITE, "heavy", "mm", 236)
    draw.rounded_rectangle((86, 164, 170, 190), 8, fill=RED)
    write(draw, font, "行 先", (128, 177), 20, WHITE, "print")
    write(draw, font, "高尾駅北口", (128, 232), 46, NAVY, "heavy", "mm", 230)
    for top, low in ((352, 500), (520, 690), (706, 856)):
        draw.rectangle((14, top, 242, low), fill=(228, 228, 222), outline=(168, 168, 162), width=2)
        for y in range(top + 18, low - 8, 14):
            draw.line((24, y, 232, y), fill=(140, 142, 148), width=1)
        for x in range(50, 232, 30):
            draw.line((x, top + 18, x, low - 10), fill=(160, 162, 166), width=1)
    made["v_buspanel"] = weathered(image, 713, rust=0, edge=0.1, specks=0.01)
    return {k: squared(v) for k, v in made.items()}


def placed(ground, x, y, way):
    way = np.array([way[0], 0.0, -way[1]]) / np.hypot(*way)
    return ground.put([(x, y)])[0], way, np.cross(UP, way)


def plate(foot, way, right, name, wide, high, low, back="steel", thick=0.02):
    from .corner import card
    return card(foot, way, right, name, wide, high, low, back, thick)


def sides(name):
    house = HOUSES[name]
    a, b = np.array(house["a"]), np.array(house["b"])
    way = (b - a) / np.hypot(*(b - a))
    return a, b, way, np.array([-way[1], way[0]])


def valance(ground):
    a, b, way, back = sides("inn awning")
    deep, count = HOUSES["inn awning"]["deep"], 22
    foot = ground.put([(a + b) / 2])[0]
    level = foot[1] + HOUSES["inn awning"]["high"][0]
    long = np.hypot(*(b - a))
    parts = []
    for k in range(count):
        p, q = a + way * long * k / count, a + way * long * (k + 1) / count
        t = np.linspace(0, 1, 7)
        flats = np.array([p + (q - p) * x for x in t])
        edge = ground.put(flats)
        drop = 0.1 + 0.1 * np.sin(np.pi * t)
        for i, j in pairwise(range(7)):
            c = [[edge[i][0], level - drop[i], edge[i][2]], [edge[j][0], level - drop[j], edge[j][2]], [edge[j][0], level + 0.04, edge[j][2]], [edge[i][0], level + 0.04, edge[i][2]]]
            parts.append(quad(c, uv=[(t[i], 1), (t[j], 1), (t[j], 0), (t[i], 0)]))
    arms = [tube([foot * [0, 1, 0] + ground.put([p])[0] * [1, 0, 1] + UP * 2.2, foot * [0, 1, 0] + ground.put([p + back * deep])[0] * [1, 0, 1] + UP * 1.5], [0.016, 0.016], 6) for p in (a + way * 0.25, b - way * 0.25)]
    return {"v_awning": join(parts), "v_oldwood_up": join(arms)}


def last_bus(ground):
    _, b, way, back = sides("inn")
    foot, look, right = placed(ground, *(b + way * 0.35 - back * 0.1), -back)
    post = box(foot - UP * 0.2 - look * 0.05, right, (0.08, 2.4, 0.08))
    return plate(foot, look, right, "v_lastbus", 0.32, 1.5, 0.35) | {"v_oldwood_up": post}


def lean_to(ground):
    a, b, way, back = sides("corner")
    foot = ground.put([b])[0]
    out, along = flat(way), flat(back)
    inner, outer = foot + UP * 2.62, foot + out * 0.62 + UP * 2.34
    roof = [quad([outer - along * 0.25, outer + along * 4.1, inner + along * 4.1, inner - along * 0.25], uv=[(0, 1), (4, 1), (4, 0), (0, 0)])]
    side = -flat(back)
    start = foot - flat(way) * np.hypot(*(b - a)) * 0.45
    inner2, outer2 = start + UP * 2.62, start + side * 0.5 + UP * 2.38
    span = flat(way) * np.hypot(*(b - a)) * 0.45 + out * 0.3
    roof.append(quad([outer2, outer2 + span, inner2 + span, inner2], uv=[(0, 1), (2, 1), (2, 0), (0, 0)]))
    pipes = tube([foot + side * 0.06 + out * 0.06 - UP * 0.1, foot + side * 0.06 + out * 0.06 + UP * 3.6], [0.035, 0.035], 8)
    return {"v_tin_red": join(roof), "v_cream": pipes}


def heap(ground):
    _, b, way, back = sides("corner")
    cloth_at = ground.put([b - way * 1.25 - back * 0.75])[0]
    crate = ground.put([b - way * 0.5 - back * 0.3])[0]
    made = {"v_tarpgreen": join([stone(cloth_at + UP * 0.05, (1.0, 0.75, 0.8), 81, 0.62, 0.13), stone(cloth_at + flat(way) * 0.4, (0.7, 0.4, 0.6), 82, 0.7, 0.12), stone(crate + UP * 0.22, (0.46, 0.2, 0.32), 83, 0.6, 0.1)]),
            "v_crate": box(crate, flat(way), (0.52, 0.28, 0.36))}
    foot, look, right = placed(ground, *(b + way * 0.05 - back * 0.55), (way - back))
    return made, plate(foot, look, right, "v_localmap", 0.78, 1.05, 0.12)


def warnings(ground):
    from .corner import banner
    a, _, way, back = sides("corner")
    made = []
    for step_out, along, name in ((1.1, 0.55, "v_thief"), (0.75, 0.95, "v_thief_red")):
        foot, look, right = placed(ground, *(a + way * along - back * step_out), (way * 0.8 - back))
        made += [plate(foot, look, right, name, 0.34, 1.2, 0.55), {"paint_white": tube([foot - UP * 0.2 - look * 0.03, foot + UP * 1.85 - look * 0.03], [0.02, 0.02], 8)}]
    spot = a + way * 1.65 - back * 0.4
    facing = way * 0.7 - back
    return [*made, banner(ground, *spot, np.degrees(np.arctan2(facing[1], facing[0])), "v_bond", 0.42, 1.6)]


def bus_panel(ground):
    a, _, way, back = sides("toilet")
    foot, look, right = placed(ground, *(a - way * 0.55 - back * 0.45), -way)
    frame = [box(foot + right * e * 0.25 - UP * 0.2, right, (0.05, 2.62, 0.09)) for e in (-1, 1)]
    frame += [box(foot + UP * h, right, (0.5, 0.06, 0.09)) for h in (0.06, 2.36)]
    return plate(foot + look * 0.02, look, right, "v_buspanel", 0.45, 2.2, 0.14) | {"steel": join([*frame, box(foot + UP * 0.14, right, (0.46, 2.2, 0.04))])}


def gather(road, dem, origin):
    from .corner import Ground
    ground = Ground(road, dem, origin)
    parts = {}
    for group in (valance(ground), last_bus(ground), lean_to(ground), *heap(ground), *warnings(ground), bus_panel(ground)):
        for name, part in group.items():
            collect(parts, name, part)
    return parts
