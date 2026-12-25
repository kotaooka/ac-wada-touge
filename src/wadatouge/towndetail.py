from itertools import pairwise

import numpy as np

from .facades import N, squared
from .landmarks import box, quad
from .lettering import lines, noise, step, weathered, write
from .scenery import join, spar, tube
from .shopfronts import BLUE, INK, NAVY, RED, WHITE, blank, cloth, column
from .solids import beam
from .street import pipe
from .village import HOUSES, THICK, UP, collect, flat, floor, outline, roof_height
from .walls import grain, picture, rusted


def plywood(size=(1024, 512), sheets=5.5):
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(float)
    wide = w / sheets
    index = (x // wide).astype(int)
    count = int(np.ceil(sheets))
    rng = np.random.default_rng(701)
    lean = rng.uniform(-3, 3, count)[index] * (x % wide) / wide
    field = noise(702, (h, w), (70, 9)) * 2.2 + noise(703, (h, w), (25, 5)) * 0.5 + rng.uniform(0, 40, count)[index] + lean
    rings = 0.5 + 0.5 * np.sin(field * 7.0)
    tone = rng.uniform(0.86, 1.08, count)[index] * (0.78 + 0.22 * rings**0.6)
    warm = rng.uniform(-0.03, 0.08, count)[index]
    a = np.array([162, 150, 132.0]) * tone[..., None] * np.stack([1 + warm, np.ones_like(warm), 1 - warm], -1)
    for _ in range(46):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(3, 7)
        d = np.hypot(x - cx, (y - cy) / 1.6) / r
        a *= (1 - 0.55 * np.clip(1.3 - d, 0, 1) + 0.2 * np.clip(1 - abs(d - 1.6), 0, 1) * (d > 1.3))[..., None]
    line = 0.56 + 0.07 * noise(704, (w,), 40) + 0.05 * noise(705, (w,), 4)
    damp = step(y / h, line[None], line[None] + 0.2) * 0.5 + step(noise(706, (h, w), (60, 3)), 0.6, 2.2) * 0.25
    a = a * (1 - damp[..., None]) + np.array([84, 80, 70.0]) * damp[..., None]
    a *= np.where(x % wide < 2.5, 0.45, 1.0)[..., None] * (0.8 + 0.2 * step(y, 0, h * 0.07))[..., None]
    return picture(a * np.clip(grain(707, (h, w), (1, 1, 1), (30, 2), 0.06), 0.8, 1.2))


def glazing(size, across, rows, frame, seed, sky=((128, 142, 150), (50, 58, 60)), frosted=0, pale=(150, 156, 148), solid=0, stile=11, rail=5):
    w, h = size
    rng = np.random.default_rng(seed)
    a = np.array(frame, float) * np.clip(grain(seed + 1, (h, w), (1, 1, 1), (3, 30), 0.1), 0.7, 1.25)
    glass = np.zeros((h, w), bool)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    shine = 1 + 0.16 * step(np.sin((x + y * 0.7) / w * 2 * np.pi * 2.5 + rng.uniform(0, 6)), 0.75, 1.0)
    edges = np.linspace(stile * 1.3, h - stile * 1.3, rows + 1)
    for i in range(across):
        x0, x1 = int(i * w / across + stile), int((i + 1) * w / across - stile)
        for j in range(rows):
            y0, y1 = int(edges[j] + rail / 2), int(edges[j + 1] - rail / 2)
            part = (slice(y0, y1), slice(x0, x1))
            if j >= rows - solid:
                continue
            if j >= rows - solid - frosted:
                a[part] = np.array(pale, float) * rng.uniform(0.88, 1.06) * (1 + 0.03 * noise(seed + 9 + i * 7 + j, (y1 - y0, x1 - x0), 12))[..., None]
                continue
            t = (y[part] / h)[..., None]
            a[part] = (np.array(sky[0], float) * (1 - t) + np.array(sky[1], float) * t) * rng.uniform(0.86, 1.1) * shine[part][..., None]
            glass[part] = True
    return a, glass


def window(*args, **more):
    return picture(glazing(*args, **more)[0])


def curtained(size=(1024, 512), across=5, rows=4, seed=724):
    w, h = size
    a, glass = glazing(size, across, rows, (76, 60, 48), seed, sky=((58, 62, 60), (30, 32, 30)))
    rng = np.random.default_rng(seed + 20)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    fold = 0.86 + 0.14 * np.sin(x / 9.0 + 2.0 * noise(seed + 21, (h, w), (80, 14)))
    drape = np.array([204, 202, 192.0]) * fold[..., None] * (0.9 + 0.1 * step(y / h, 0.0, 0.5))[..., None]
    lace = y / h < 0.2 + 0.03 * np.abs(np.sin(x / w * np.pi * across * 4))
    drape[lace] = drape[lace] * 0.5 + np.array([226, 224, 216.0]) * 0.5
    leaf = (x * across // w).astype(int)
    left, right = rng.uniform(0.0, 0.2, across), rng.uniform(0.8, 1.0, across)
    left[0], right[-1], right[1] = 0.45, 0.35, 1.0
    inside = (x * across / w) % 1
    drawn = (inside > left[leaf]) & (inside < right[leaf]) | lace
    drawn &= ~((leaf == 1) & (inside < 0.5) & (y / h > 0.7))
    cover = glass & drawn
    a[cover] = drape[cover]
    return picture(a)


def patched_tin(count=26, sheets=((182, 146, 128), (156, 98, 62), (118, 82, 60), (170, 124, 96))):
    x = np.arange(N)
    wave = 0.9 + 0.16 * np.sin(x / N * 2 * np.pi * count)
    each = np.array(sheets, float)[x * len(sheets) // N]
    a = each[None] * wave[None, :, None] * np.clip(grain(731, (N, N), (1, 1, 1), (40, 4), 0.09), 0.7, 1.3)
    blot = step(noise(732, (N, N), (30, 12)) + 0.5 * noise(733, (N, N), 3), 0.2, 1.8)[..., None] * 0.55
    a = a * (1 - blot) + np.array([122, 70, 42.0]) * wave[None, :, None] * blot
    a[:, x * len(sheets) % N < 5] *= 0.62
    a[N // 2 : N // 2 + 5] *= 0.7
    return picture(rusted(a, 734, 0.3))


def formwork(size=(1024, 512), panels=6.33, top=0.74):
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(float)
    wide = w / panels
    index = (x // wide).astype(int)
    rng = np.random.default_rng(741)
    a = np.array([170, 170, 162.0]) * (rng.uniform(0.92, 1.05, int(np.ceil(panels)))[index] * (1 + 0.035 * noise(742, (h, w), (40, 12)) + 0.02 * noise(743, (h, w), 2)))[..., None]
    a *= np.where((x % wide < 3) | (abs(y - h * top * 0.5) < 1.5), 0.72, 1.0)[..., None]
    for row in (0.2, 0.55):
        d = np.hypot((x % wide) - wide / 2, y - h * top * row) / 5
        a *= (1 - 0.4 * np.clip(1.2 - d, 0, 1))[..., None]
    drip = step(noise(744, (h, w), (50, 4)), 0.9, 2.4) * 0.22 + step(y / h, top - 0.16, top) * 0.16
    a = a * (1 - drip[..., None]) + np.array([104, 104, 96.0]) * drip[..., None]
    a[y > h * top] *= 0.8
    return picture(a)


def pictures(font):
    made = {"v_innply": plywood(), "v_glass_inn5": window((1024, 512), 5, 5, (84, 62, 48), 721, frosted=1), "v_glass_inn4": window((1024, 512), 4, 5, (84, 62, 48), 722, frosted=1),
            "v_glass_frost": window((1024, 256), 6, 1, (66, 52, 42), 723, frosted=1, pale=(146, 152, 142), stile=9), "v_glass_curtain": curtained(), "v_tin_patch": patched_tin(), "v_formwork": formwork()}
    image, draw = blank((128, 512), (34, 84, 158))
    column(draw, font, "終点到着後に", 92, 14, 330, 46, WHITE, "heavy")
    column(draw, font, "車内点検実施", 38, 150, 490, 46, WHITE, "heavy")
    made["v_lastbus"] = weathered(image, 705, rust=0.06, edge=0.25, specks=0.03)
    for name, back, foot in (("v_thief_red", (196, 70, 56), (222, 218, 208)),):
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
    lines(draw, font, 24, 360, range(72, 200, 25), INK, ("和田峠へ向かう陣馬街道は、", "道幅が狭く、カーブが続きます。", "大雨のときは通行止めになります。", "お出かけの前に、", "道路情報をご確認ください。"), 13)
    rng = np.random.default_rng(710)
    path = np.c_[np.linspace(40, 340, 13), 320 + 60 * np.sin(np.linspace(0, 5, 13)) + rng.normal(0, 9, 13)]
    draw.line([tuple(p) for p in path], fill=(90, 92, 92), width=5, joint="curve")
    draw.line([tuple(p) for p in path[4:8]], fill=RED, width=7, joint="curve")
    lines(draw, font, 24, 360, range(424, 500, 25), INK, ("赤い線の区間は、雨量による", "通行規制の区間です。", "東京都南多摩西部建設事務所"), 13)
    made["v_localmap"] = weathered(image, 712, rust=0, edge=0.15, specks=0.03)
    image, draw = blank((256, 1024), (206, 208, 206))
    draw.rectangle((0, 0, 255, 330), fill=(236, 206, 44))
    write(draw, font, "路線バス", (128, 36), 34, RED, "heavy", "mm", 190)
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
    inn, count = HOUSES["inn"], 22
    reach = (np.array(inn["a"]) - a) @ back + inn["out"]
    foot = ground.put([(a + b) / 2])[0]
    level = foot[1] + HOUSES["inn awning"]["high"][0]
    long = np.hypot(*(b - a))
    parts = []
    for k in range(count):
        p, q = a + way * long * k / count, a + way * long * (k + 1) / count
        t = np.linspace(0, 1, 7)
        flats = np.array([p + (q - p) * x - back * 0.03 for x in t])
        edge = ground.put(flats)
        drop = 0.1 + 0.1 * np.sin(np.pi * t)
        for i, j in pairwise(range(7)):
            c = [[edge[i][0], level - drop[i], edge[i][2]], [edge[j][0], level - drop[j], edge[j][2]], [edge[j][0], level + 0.04, edge[j][2]], [edge[i][0], level + 0.04, edge[i][2]]]
            parts.append(quad(c, uv=[((k + t[i]) / 8, 1), ((k + t[j]) / 8, 1), ((k + t[j]) / 8, 0), ((k + t[i]) / 8, 0)]))
    arms = [spar([foot * [0, 1, 0] + ground.put([p])[0] * [1, 0, 1] + UP * 2.2, foot * [0, 1, 0] + ground.put([p + back * reach])[0] * [1, 0, 1] + UP * 1.5], [0.016, 0.016], 6) for p in (a + way * 0.5, b - way * 0.5)]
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
    level = floor(ground, HOUSES["corner"])[0] - foot[1]
    inner, outer = foot - out * 0.37 + UP * (level + 1.96), foot + out * 0.12 + UP * (level + 1.78)
    roof = [quad([outer + along * 1.4, outer + along * 3.6, inner + along * 3.6, inner + along * 1.4], uv=[(1.5, 1), (3.5, 1), (3.5, 0), (1.5, 0)])]
    side = -flat(back)
    start = foot - flat(way) * np.hypot(*(b - a)) * 0.45
    inner2, outer2 = start - side * 0.37 + UP * 2.79, start + side * 0.5 + UP * 2.38
    span = flat(way) * (np.hypot(*(b - a)) * 0.45 - 0.8)
    roof.append(quad([outer2, outer2 + span, inner2 + span, inner2], uv=[(0, 1), (2, 1), (2, 0), (0, 0)]))
    pipes = tube([foot + side * 0.06 + out * 0.06 - UP * 0.1, foot + side * 0.06 + out * 0.06 + UP * 3.6], [0.035, 0.035], 8)
    return {"v_tin_red": join(roof), "v_cream": pipes}


def tarp(ground, x, y, way, size, seed, rows=15, columns=21):
    rng = np.random.default_rng(seed)
    long, wide, high = size
    along = np.asarray(way, float) / np.hypot(*way)
    across = np.array([-along[1], along[0]])
    u, v = np.meshgrid(np.linspace(-1, 1, columns), np.linspace(-1, 1, rows))
    edge = np.maximum(abs(u), abs(v))
    body = np.clip(1 - edge**5, 0, 1) ** 0.5
    angle = np.arctan2(v * wide, u * long)
    folds = sum(a * np.sin(angle * k + f) for a, k, f in zip((0.06, 0.04, 0.025), (7, 11, 17), rng.uniform(0, 6, 3), strict=True))
    lump = 0.1 * np.sin(u * 2.3 + rng.uniform(0, 6)) * np.cos(v * 1.9 + rng.uniform(0, 6))
    lift = high * body * (1 + lump + folds * edge**2)
    flare = 1 + edge**4 * (0.05 + folds)
    flat_spots = np.array([x, y]) + (u * flare * long / 2)[..., None] * along + (v * flare * wide / 2)[..., None] * across
    p = ground.put(flat_spots.reshape(-1, 2)).reshape(rows, columns, 3)
    p[..., 1] += lift - 0.015
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n *= np.where(n[..., 1:2] < 0, -1, 1)
    i = np.arange(rows * columns).reshape(rows, columns)
    q = [i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    points = p.reshape(-1, 3)
    face = np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]])
    t[face[:, 1] < 0] = t[face[:, 1] < 0][:, ::-1]
    uv = np.stack([u * long / 2, v * wide / 2], -1).reshape(-1, 2)
    ropes = [pipe(p[:, k] + n[:, k] * 0.012, 0.008, 4) for k in (columns // 4, columns - 1 - columns // 4)]
    return {"v_tarpgreen": (points, uv, n.reshape(-1, 3), np.concatenate([t, t[:, ::-1]])), "wire": join(ropes)}


def heap(ground):
    from .corner import rested, stood
    _, b, way, back = sides("corner")
    crate = ground.put([b - way * 0.5 - back * 0.3])[0]
    made = tarp(ground, *(b - way * 1.25 - back * 0.58), way, (1.15, 0.8, 0.7), 81) | rested(ground, {"v_crate": box(crate, flat(way), (0.52, 0.28, 0.36))})
    look = way - back
    return made, stood(ground, *(b + way * 0.05 - back * 0.55), np.degrees(np.arctan2(look[1], look[0])), "v_localmap", 0.78, 1.05, 0.12, "steel", "steel")


def warnings(ground):
    from .corner import banner
    a, _, way, back = sides("corner")
    made = []
    for step_out, along, name in ((0.75, 0.3, "v_thief_red"),):
        foot, look, right = placed(ground, *(a + way * along - back * step_out), (way * 0.8 - back))
        made += [plate(foot, look, right, name, 0.34, 1.2, 0.55), {"paint_white": tube([foot - UP * 0.2 - look * 0.03, foot + UP * 1.85 - look * 0.03], [0.02, 0.02], 8)}]
    spot = a + way * 0.2 - back * 0.25
    facing = way * 0.7 - back
    return [*made, banner(ground, *spot, np.degrees(np.arctan2(facing[1], facing[0])), "v_bond", 0.42, 1.6)]


def local(ground, name):
    house = HOUSES[name]
    a, b, _, d = outline(house)
    long, deep = np.hypot(*(b - a)), house["deep"]
    along, back = flat((b - a) / long), flat((d - a) / deep)
    corner = ground.put(((a + b) / 2 - (d - a) / deep * 0.4)[None])[0] - along * long / 2 + back * 0.4

    def at(x, y, z):
        return corner + along * x + back * y + UP * z

    def under(y):
        return float(roof_height(house, y)) - THICK

    return at, under, along, back, long, deep


def inn_trim(ground):
    at, under, along, back, long, deep = local(ground, "inn")
    out, over = HOUSES["inn"]["out"], 0.35
    wood = []
    for x in np.linspace(0.12, long - 0.12, 14):
        for y0, y1 in ((0.0, out + 0.05), (deep, deep - out - 0.05)):
            wood.append(beam([at(x, y0, under(y0) - 0.1), at(x, y1, under(y1) - 0.1)], along, 0.06, 0.09))
    for y in (0.9, deep / 2, deep - 0.9):
        for x0, x1 in ((0.0, over + 0.03), (long, long - over - 0.03)):
            wood.append(beam([at(x0, y, under(y) - 0.17), at(x1, y, under(y) - 0.17)], back, 0.1, 0.14))
    edge = long - over
    wood.append(box(at(edge, out, 3.18), along, (0.13, 1.52, 0.13)))
    wood.append(box(at(long / 2, out - 0.03, 3.17), along, (long - 2 * over + 0.1, 0.07, 0.1)))
    wood.append(box(at(edge + 0.03, out + 1.76, 3.17), back, (3.56, 0.07, 0.1)))
    y0, y1, reach = out - 0.15, out + 3.75, 0.5
    hood = quad([at(edge + reach, y0, 4.78), at(edge + reach, y1, 4.78), at(edge, y1, 4.97), at(edge, y0, 4.97)], uv=[(0, 0.25), (1.95, 0.25), (1.95, 0), (0, 0)])
    wood.append(box(at(edge + reach, (y0 + y1) / 2, 4.72), back, (y1 - y0, 0.06, 0.04)))
    wood += [beam([at(edge, y, 4.71), at(edge + reach, y, 4.71)], back, 0.05, 0.06) for y in np.linspace(y0 + 0.05, y1 - 0.05, 5)]
    return {"v_eaves": join(wood), "v_tin_brown": hood}


def rafters(ground, name, gap=0.45):
    at, under, along, back, long, deep = local(ground, name)
    out = HOUSES[name]["out"]
    wood = []
    for x in np.arange(0.12, long - 0.05, gap):
        for y0, y1 in ((0.0, out + 0.05), (deep, deep - out - 0.05)):
            wood.append(beam([at(x, y0, under(y0) - 0.1), at(x, y1, under(y1) - 0.1)], along, 0.06, 0.09))
    for y in (out, deep / 2, deep - out):
        for x0, x1 in ((0.0, 0.4), (long, long - 0.4)):
            wood.append(beam([at(x0, y, under(y) - 0.17), at(x1, y, under(y) - 0.17)], back, 0.1, 0.14))
    return {"v_eaves": join(wood)}


def balcony(ground):
    at, _, along, _, long, _ = local(ground, "blue")
    y = HOUSES["blue"]["out"] - 0.45
    bars = [box(at(x, y, 3.35), along, (0.03, 0.8, 0.03)) for x in np.arange(0.8, long - 0.7, 0.16)]
    bars += [box(at(long / 2, y, z), along, (long - 1.5, 0.05, 0.05)) for z in (3.35, 4.12)]
    return {"steel_old": join(bars), "v_eaves": box(at(long / 2, y + 0.2, 3.24), along, (long - 1.4, 0.1, 0.6))}


def shelter_frame(ground):
    at, under, along, _, long, deep = local(ground, "shelter")
    low = HOUSES["shelter"]["high"][0]
    old = [box(at(long / 2, 0.08, low - THICK - 0.28), along, (long, 0.28, 0.1)), box(at(long / 2, deep - 0.3, under(deep - 0.3) - 0.24), along, (long, 0.14, 0.1))]
    old += [beam([at(x, 0.12, under(0.12) - 0.1), at(x, deep - 0.05, under(deep - 0.05) - 0.1)], along, 0.07, 0.1) for x in np.linspace(0.2, long - 0.2, 7)]
    old += [box(at(x, deep - 0.3, 2.2), along, (0.13, under(deep - 0.3) - 2.3, 0.13)) for x in (0.2, long - 0.2)]
    gutter = pipe(np.array([at(-0.05, -0.06, low - 0.17), at(long + 0.05, -0.06, low - 0.2)]), 0.05, 6)
    return {"v_oldwood": join(old), "v_tin_brown": gutter}


def east_front(ground):
    at, _, along, _, long, _ = local(ground, "inn east")
    out = HOUSES["inn east"]["out"]
    hood = quad([at(0.4, out - 0.28, 2.5), at(long - 0.4, out - 0.28, 2.5), at(long - 0.4, out, 2.64), at(0.4, out, 2.64)], uv=[(0, 0.15), (2.2, 0.15), (2.2, 0), (0, 0)])
    return {"v_eaves": box(at(long / 2, out - 0.04, 2.22), along, (long - 0.75, 0.24, 0.1)), "v_tin_brown": hood, "v_base": box(at(long / 2, out - 0.24, -0.1), along, (long - 0.8, 0.22, 0.44))}


def toilet_front(ground):
    at, under, along, back, long, deep = local(ground, "toilet")
    house = HOUSES["toilet"]
    out, over = house["out"], house["over"]
    frames = []
    for start, wide, low, high in [h[1:5] for h in house["holes"] if h[5] == "v_hole"]:
        middle = out + start + wide / 2
        frames += [box(at(over - 0.05, middle, z), back, (wide + 0.1, 0.05, 0.06)) for z in (low - 0.05, low + high)]
        frames += [box(at(over - 0.05, out + y, low), back, (0.05, high, 0.06)) for y in (start - 0.025, start + wide + 0.025)]
    posts, screens = [], []
    for y, wall in ((0.14, out), (deep - 0.14, deep - out)):
        top = under(y) - 0.02
        for x in (over, long - over):
            posts.append(box(at(x, y, -0.3), along, (0.13, top + 0.3, 0.13)))
            posts.append(beam([at(x, y, top - 0.16), at(x, wall, top - 0.16)], along, 0.1, 0.14))
        posts.append(box(at(long / 2, y, top - 0.16), along, (long - 2 * over, 0.14, 0.1)))
        screens.append(box(at(long / 2 + 0.25, y, 0.3), along, (long - 2 * over - 0.63, 1.7, 0.04)))
    left = out + deep - 2 * out - 0.25
    white = [box(at(over - 0.07, left, 2.0), back, (0.12, 0.17, 0.1)), box(at(over - 0.02, left, 1.4), back, (0.2, 0.2, 0.02)), box(at(over + 0.3, out - 0.07, 2.0), along, (0.12, 0.17, 0.1))]
    white.append(box(at(over - 0.02, out + 0.95, 1.5), back, (0.3, 0.26, 0.02), 0.25))
    return {"v_newwood": join(frames), "v_cabin": join(posts), "v_redwood": join(screens), "paint_white": join(white)}


def gather(road, dem, origin):
    from .corner import Ground
    ground = Ground(road, dem, origin)
    parts = {}
    for group in (valance(ground), last_bus(ground), lean_to(ground), *heap(ground), *warnings(ground), inn_trim(ground), *[rafters(ground, name) for name in ("south", "blue", "lane end tall")], balcony(ground), shelter_frame(ground), east_front(ground), toilet_front(ground)):
        for name, part in group.items():
            collect(parts, name, part)
    return parts
