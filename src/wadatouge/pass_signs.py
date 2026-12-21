from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw

from .grid import ORIGIN
from .hardware import rail
from .landmarks import box
from .lettering import lines, load, painted, write
from .mesh import to_track
from .scenery import cylinder, join, spar, tube
from .signs import BLUE, INK, RED, UP, WHITE, YELLOW, sheet, turned, worn
from .summit import (
    ARCHES,
    WAY_LIFT,
    Place,
    band,
    frame,
    lane,
    rest,
    roadward,
    slab,
    stone,
    world,
)
from .walls import grain, picture

RIM = np.array([(-0.06, 0.0), (-0.2, 0.18), (-0.27, 0.36), (-0.25, 0.46), (-0.16, 0.5), (0.16, 0.5), (0.25, 0.46), (0.27, 0.36), (0.2, 0.18), (0.06, 0.0)])


def pictures(font):
    def blank(dims, back):
        image = Image.new("RGB", dims, back)
        return image, ImageDraw.Draw(image)

    def across(draw, text, at, high, ink, wide=None, pen="print"):
        write(draw, font, text, at, high, ink, pen, "mm", wide)

    def small(draw, left, right, rows, ink, text, high=7):
        lines(draw, font, left, right, rows, ink, text, high)

    def wander(draw, start, stop, seed, ink, width, reach=30, n=14):
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 1, n)[:, None]
        way = np.array(start) * (1 - t) + np.array(stop) * t + rng.normal(0, reach, (n, 2)) * np.sin(t * np.pi)
        draw.line([tuple(p) for p in way], fill=ink, width=width, joint="curve")

    made = {}
    image, draw = blank((512, 256), WHITE)
    across(draw, "和田峠駐車場料金", (256, 28), 40, (128, 112, 92), 440, "goth_b")
    for i, (text, price) in enumerate((("マイクロ・中型", "1,500円"), ("普　通　車", "800円"), ("オートバイ", "500円"), ("自　転　車", "200円"))):
        write(draw, font, text, (18, 78 + 50 * i), 40, INK, "goth_b", "lm", 250)
        write(draw, font, price, (496, 78 + 50 * i), 44, INK, "goth_b", "rm", None, 0.12)
    draw.rectangle((0, 0, 511, 255), outline=(150, 152, 150), width=6)
    made["fee"] = worn(image, 700, 0.35)

    image, draw = blank((1024, 512), (206, 210, 212))
    ways = (((60, 190), (640, 170)), ((640, 170), (960, 60)), ((640, 170), (560, 500)), ((60, 190), (200, 60)), ((640, 170), (780, 40)))
    for k, (a, b) in enumerate(ways):
        wander(draw, a, b, 710 + k, (176, 60, 70) if k == 2 else (84, 86, 92), 5, 22)
    rng = np.random.default_rng(715)
    for x, y in rng.uniform((40, 30), (980, 480), (16, 2)):
        for d in (0, 14, 28):
            draw.polygon([(x + d, y), (x + d + 8, y + 24), (x + d - 8, y + 24)], fill=(96, 170, 108))
    draw.rectangle((320, 130, 470, 210), fill=(70, 96, 120))
    draw.polygon([(320, 210), (380, 160), (420, 190), (470, 150), (470, 210)], fill=(44, 62, 50))
    draw.rectangle((486, 150, 566, 250), fill=(92, 116, 84))
    draw.rectangle((446, 410, 506, 496), fill=(58, 96, 160))
    draw.rectangle((30, 262, 420, 500), fill=(206, 210, 212))
    for i, text in enumerate(("佐野川：甲州裏街道", "「やすらぎの小径", "和田峠～", "陣馬山・生藤山」")):
        write(draw, font, text, (36, 268 + 56 * i), 46, (62, 78, 104), "kai_b", "la")
    story = ("この道は、甲州街道の裏街道として", "古くから人々が行き来した峠道です。", "和田峠から陣馬山・生藤山へ続く", "尾根道は、四季を通じて歩けます。", "ごみは持ち帰り、草花を大切に。", "山火事を防ぎましょう。")
    small(draw, 670, 990, range(296, 480, 30), (96, 100, 106), story, 12)
    made["wadamap"] = worn(image, 717, 0.05)

    image, draw = blank((1024, 128), (48, 38, 32))
    across(draw, "和田自治会", (820, 64), 66, (214, 214, 206), 340, "maru_b")
    made["wadaplank"] = worn(image, 718, 0.05)

    image, draw = blank((256, 512), (214, 218, 222))
    across(draw, "林道情報", (128, 44), 58, RED, 236, "goth_b")
    across(draw, "この先", (128, 112), 54, INK, None, "goth_b")
    for y, back, text, ink in ((172, YELLOW, "落 石", INK), (262, (226, 226, 222), "危 険", RED)):
        draw.rectangle((26, y, 230, y + 74), fill=back, outline=INK, width=5)
        across(draw, text, (128, y + 35), 56, ink, None, "goth_b")
    across(draw, "東京都森林事務所", (128, 386), 32, INK, 240, "goth_b")
    draw.rectangle((0, 0, 255, 511), outline=(206, 110, 50), width=4)
    made["forestinfo"] = worn(image, 720, 0.08)

    image, draw = blank((256, 256), (34, 132, 92))
    for text, y, high in (("林 道", 44, 46), ("醍醐線", 104, 54), ("起 点", 160, 34), ("東京都", 206, 26)):
        across(draw, text, (128, y), high, WHITE, None, "goth_b")
    made["daigo"] = worn(image, 722, 0.1)

    image, draw = blank((256, 256), (222, 160, 46))
    across(draw, "ヘビ・ハチ", (128, 82), 52, RED, 232, "maru_h")
    draw.text((128, 172), "注 意！", font=load(str(font), "heavy", 58), fill=(214, 214, 204), stroke_width=5, stroke_fill=RED, anchor="mm")
    made["snakes"] = worn(image, 724, 0.1)

    image, draw = blank((256, 256), (206, 204, 196))
    draw.rectangle((14, 14, 241, 241), outline=RED, width=14)
    draw.line((24, 24, 232, 232), fill=RED, width=10)
    across(draw, "関係者以外", (150, 52), 28, INK, None, "goth_b")
    across(draw, "立入禁止", (100, 208), 34, INK, None, "goth_b")
    made["keepout"] = worn(image, 726, 0.2)

    image, draw = blank((512, 512), (214, 218, 222))
    draw.rectangle((0, 0, 511, 511), outline=BLUE, width=10)
    across(draw, "高尾鳥獣保護区・特別保護地区 区域案内図", (256, 36), 30, (30, 52, 120), 490, "goth_b")
    small(draw, 60, 460, (66,), (96, 102, 112), ("この区域では、鳥や獣をとることはできません。",), 10)
    image.paste(picture(grain(741, (292, 392), (160, 196, 130), (40, 40), 0.25)), (60, 84))
    draw.polygon([(110, 130), (200, 100), (330, 110), (420, 170), (430, 260), (380, 330), (290, 320), (240, 220), (130, 190)], fill=(128, 190, 176), outline=RED)
    draw.polygon([(64, 300), (110, 290), (150, 330), (120, 350), (64, 340)], fill=(48, 104, 180))
    small(draw, 24, 280, range(404, 500, 21), (96, 100, 108), ("鳥獣保護区では、野生の鳥や獣を", "捕まえることが禁じられています。", "特別保護地区で木を伐るときなどは、", "許可が必要です。"), 10)
    small(draw, 306, 486, range(404, 500, 21), (96, 100, 108), ("赤い線　保護区の境界", "水色　　特別保護地区", "青　　　湖", "東京都"), 10)
    made["wildlifemap"] = worn(image, 744, 0.05)

    image, draw = blank((512, 512), (186, 38, 44))
    across(draw, "鳥獣保護区", (256, 96), 96, WHITE, 440, "goth_b")
    across(draw, "東 京 都", (256, 222), 62, WHITE, None, "goth_b")
    draw.line((40, 296, 472, 296), fill=WHITE, width=7)
    across(draw, "WILDLIFE PROTECTION AREA", (256, 358), 44, WHITE, 440, "number")
    across(draw, "TOKYO METROPOLITAN GOVERNMENT", (256, 438), 44, WHITE, 440, "number")
    made["wildlife"] = worn(image, 746, 0.05)

    image = picture(grain(748, (128, 512), (168, 166, 156), (3, 60), 0.12))
    painted(image, font, "有料駐車場", (36, 8, 476, 120), (36, 44, 58), "kai_b", 749, False, 0.05, 0.84, 0.25)
    made["paidparking"] = image

    image, draw = blank((256, 256), (176, 166, 132))
    across(draw, "保 安 林 区 域", (128, 28), 30, (52, 50, 46), 200, "kyo")
    for k in range(9):
        wander(draw, (60 + 14 * k, 60), (40 + 20 * k, 190), 750 + k, (112, 106, 88), 2, 14)
    draw.polygon([(112, 110), (140, 118), (150, 140), (126, 132)], fill=(52, 58, 84))
    small(draw, 14, 242, (212, 236), (88, 82, 68), ("木を伐るとき、土地の形を変えるときは", "知事の許可が必要です。　東京都"), 9)
    made["reserve"] = worn(image, 761, 0.4)

    image = picture(grain(763, (512, 512), (98, 90, 84), (6, 6), 0.16))
    draw = ImageDraw.Draw(image)
    faint = (132, 56, 62)
    across(draw, "車両通行制限", (256, 44), 46, faint, 420, "maru_m")
    rules = ("　この林道は、森林経営のために作られており、", "一般道路と異なり、カーブがきつく、防護施設等", "が十分でありませんので、下記以外の者の通行を", "禁止します。", "　　　　　　　　　　記", "　1　林　業　関　係　者", "　2　地　元　関　係　者", "　3　林道沿線施設利用関係者", "ただし、つぎの注意事項を守り、通行願います。")
    for i, text in enumerate(rules):
        write(draw, font, text, (22, 84 + 31 * i), 21, (40, 36, 36), "maru_r", "la")
    for i, text in enumerate(("注　意　事　項", "　1　制限速度", "　2　制限重量", "　3　大雨、積雪時の通行禁止")):
        write(draw, font, text, (26, 366 + 29 * i), 23, faint, "maru_r", "la")
    made["limits"] = worn(image, 764, 0.3)

    image, draw = blank((256, 512), (214, 212, 202))
    across(draw, "林道情報", (128, 66), 60, RED, 220, "goth_b")
    across(draw, "この先", (128, 146), 56, INK, None, "goth_h")
    for y, text, ink in ((204, "路面凍結", (96, 92, 92)), (310, "通行注意", (204, 78, 74))):
        draw.rectangle((24, y, 232, y + 84), fill=(204, 202, 192), outline=(150, 148, 140), width=4)
        across(draw, text, (128, y + 40), 48, ink, 196, "goth_m")
    across(draw, "神奈川県 県央地域県政総合センター", (128, 438), 26, INK, 240, "goth_m")
    made["roadinfo2"] = worn(image, 766, 0.15)

    back = grain(768, (128, 1024), (184, 136, 42), (30, 6), 0.2)
    back *= (1 - 0.35 * np.clip(np.arange(1024) / 1024 - 0.6, 0, 1) / 0.4)[None, :, None]
    image = picture(back)
    draw = ImageDraw.Draw(image)
    x = 34
    for text, ink in (("豪雨・路面凍結・地震時は", (58, 44, 54)), ("通行止", (170, 54, 40))):
        write(draw, font, text, (x, 62), 60, ink, "goth_b", "lm", None, 0.06)
        x += draw.textlength(text, font=load(str(font), "goth_b", 60)) + 60 * 0.06 * len(text) + 4
    made["passboard2"] = worn(image, 769, 0.8)

    made["logwood"] = picture(grain(776, (256, 512), (146, 124, 100), (3, 70), 0.12))
    made["cone_red"] = Image.new("RGB", (16, 16), (204, 44, 30))
    return made


def lane_picture(folder):
    def tiled(name, size):
        photo = Image.open(folder / name / "Diffuse.jpg").convert("RGB").resize((size, size), Image.LANCZOS)
        return np.tile(np.asarray(photo).astype(np.float32), (-(-1024 // size), -(-512 // size), 1))[:1024, :512]

    mud, litter = tiled("forest_ground_04", 512), tiled("forest_leaves_04", 512)
    across = np.linspace(0, 1, 512)
    ruts = sum(np.exp(-(((across - at) / 0.08) ** 2)) for at in (0.27, 0.73))
    verge = np.clip(np.exp(-(((across - 0.5) / 0.1) ** 2)) + np.exp(-((np.minimum(across, 1 - across) / 0.09) ** 2)), 0, 1)
    patchy = np.clip(grain(779, (1024, 512), (0.5,), (40, 14), 0.9)[..., 0], 0, 1)
    damp = np.clip(grain(777, (1024, 512), (0.5,), (60, 30), 0.8)[..., 0], 0, 1)
    soil = mud / mud.mean((0, 1)) * np.array([60.0, 47.0, 34.0]) * (1 - 0.22 * ruts)[None, :, None] * (0.82 + 0.3 * damp)[..., None]
    fallen = litter / litter.mean((0, 1)) * np.array([62.0, 52.0, 34.0])
    cover = (verge[None] * patchy * 0.85)[..., None]
    return picture(soil * (1 - cover) + fallen * cover)


def lane_level(road, at):
    flat, _, rise, *_ = lane()
    k = int(np.argmin(np.hypot(*(flat - np.asarray(at, float)).T)))
    return frame(road)[3] + rise[k] + WAY_LIFT * min(0.6 + k / 10, 1.0)


def raised(placed, road, high):
    foot, way, right = placed
    return foot + UP * (high - frame(road)[3]), way, right


def bent(path, radius, out, sides=12):
    path = np.asarray(path, float)
    way = np.gradient(path, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    up = np.cross(out, way)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    n = np.cos(a)[None, :, None] * out + np.sin(a)[None, :, None] * up[:, None]
    p = path[:, None] + n * radius
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    flat, normal = p.reshape(-1, 3), n.reshape(-1, 3)
    face = np.cross(flat[t[:, 1]] - flat[t[:, 0]], flat[t[:, 2]] - flat[t[:, 0]])
    turn = (face * normal[t].mean(1)).sum(1) < 0
    t[turn] = t[turn][:, ::-1]
    return flat, np.tile([0.5, 0.5], (len(flat), 1)), normal, t


def spot(road, at, look, origin):
    level = frame(road)[3]
    foot, tip = to_track(np.c_[world(road, [at, np.add(at, look)]), [level, level]], origin)
    way = (tip - foot) / np.linalg.norm(tip - foot)
    return foot, way, np.cross(UP, way)


def board(road, at, look, name, wide, high, low, origin, legs="steel", lean=0.0, thick=0.05, over=0.0):
    foot, way, right = spot(road, at, look, origin)
    a, b = (foot + right * wide / 2 * x + way * (thick / 2 + 0.005) for x in (-1, 1))
    xs = (0.0,) if wide < 0.8 else (-wide / 2 + thick, wide / 2 - thick)
    posts = [box(foot + right * x - UP * 0.5 - way * thick, right, (thick, low + high + over + 0.5, thick)) for x in xs]
    back = box(foot + UP * low, right, (wide, high, 0.03))
    return turned({name: sheet(a, b, low, low + high, way), legs: join([*posts, back])}, foot, way, lean)


def gather(*parts):
    groups = {}
    for part in parts:
        for name, made in part.items():
            groups.setdefault(name, []).append(made)
    return {name: join(made) for name, made in groups.items()}


def banded(foot, high=0.72):
    made = {"cone_red": [], "paint_white": []}
    for k, (a, b) in enumerate(pairwise(np.linspace(0.04, 1, 7))):
        ring = [foot + UP * high * t for t in (a, b)]
        made["paint_white" if k in (2, 4) else "cone_red"].append(tube(ring, [0.15 * (1 - t) + 0.025 for t in (a, b)], 12))
    return {**{k: join(v) for k, v in made.items()}, "wire": box(foot, np.array([1.0, 0, 0]), (0.38, 0.05, 0.38))}


def striped(a, b, count=12, sag=0.04):
    f = np.linspace(0, 1, count + 1)[:, None]
    way = a * (1 - f) + b * f - UP * sag * 4 * f * (1 - f)
    bars = [spar([p, q], 0.018, 8) for p, q in pairwise(way)]
    return {"paint_yellow": join(bars[::2]), "wire": join(bars[1::2])}


def crossing(road, at, look, choice, origin):
    foot, way, right = spot(road, at, look, origin)
    made = {
        "way_wood": [tube([foot + UP * 0.2, foot + UP * 2.0, foot + UP * 2.06], [0.1, 0.1, 0.07], 14)],
        "concrete": [tube([foot - UP * 0.5, foot + UP * 0.22], [0.102, 0.102], 14)],
        "way_wada": [sheet(foot - right * 0.055 + way * 0.105, foot + right * 0.055 + way * 0.105, 0.5, 0.92, way)],
    }
    for name, sign in ((f"way_bus_{choice}", 1), (f"way_pass_{choice}", -1)):
        ends = sorted((0.13 * sign, 0.86 * sign))
        made[name] = [sheet(*(foot + right * x + way * 0.03 for x in ends), 1.6, 1.84, way)]
        made["way_wood"].append(box(foot + right * 0.47 * sign + UP * 1.58, right, (0.86, 0.28, 0.045)))
    return {k: join(v) for k, v in made.items()}


def track_bed(road, origin):
    flat, side, rise, half, _ = lane()
    half = half[:, None]
    level = frame(road)[3]
    lead = np.r_[-0.3, np.zeros(len(flat))][:, None]
    flat, side, half = (np.vstack([k[:1], k]) for k in (flat, side, half))
    out = roadward(road, flat[0])
    edge = np.array([-out[1], out[0]]) * np.sign(np.array([-out[1], out[0]]) @ side[0])
    blend = np.clip(np.arange(len(side)) / 6, 0, 1)[:, None]
    side = edge * (1 - blend) + side * blend
    side /= np.hypot(*side.T)[:, None]
    flat = flat + np.c_[side[:, 1], -side[:, 0]] * lead
    high = np.r_[rise[0] - 0.15, rise + WAY_LIFT * np.clip(0.6 + np.arange(len(rise)) / 10, 0, 1)] + level
    reach = np.r_[0, np.cumsum(np.hypot(*np.diff(flat, axis=0).T))]
    lines = []
    for across, more, drop in ((-1.0, -0.7, 0.55), (-1.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.7, 0.55)):
        spots = to_track(np.c_[world(road, flat - side * (half * across + more)), high - drop], origin)
        lines.append((spots, np.c_[np.full(len(flat), (across + 1) / 2 + more / 3.2), reach / 8.0]))
    return join([band(a, b, ua, ub, UP) for (a, ua), (b, ub) in pairwise(lines)])


def left_rail(road, origin, out=2.45):
    flat, side, rise, _, (gate, *_) = lane()
    level = frame(road)[3]
    path = to_track(np.c_[world(road, flat + side * out), level + rise + WAY_LIFT - 0.05], origin)[gate - 1 :]
    inner = to_track(np.c_[world(road, flat + side * (out - 1.0)), level + rise + WAY_LIFT - 0.05], origin)[gate - 1 :]
    facing = (inner - path) * [1.0, 0.0, 1.0]
    made = rail(path, facing / np.linalg.norm(facing, axis=1, keepdims=True))
    return {"rail": join([*made["rail"], *made["rail_post"]])}


def forest_road(road, origin=ORIGIN):
    ends = np.array(ARCHES, float)
    across = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
    look = np.array([-across[1], across[0]])
    hoops = []
    for p in ends:
        foot, out, right = raised(spot(road, p, look, origin), road, lane_level(road, p))
        legs = [foot + right * 0.41 * e + UP * z for e in (-1, 1) for z in (-0.4, 0.1, 0.54)]
        arc = [foot - right * 0.41 * np.cos(t) + UP * (0.54 + 0.41 * np.sin(t)) for t in np.linspace(0, np.pi, 17)[1:-1]]
        hoops.append(bent([*legs[:3], *arc, *legs[:2:-1]], 0.045, out, 14))
    stands = [ends.mean(0) + across * x + look * 0.35 for x in (-0.95, 0.95)]
    feet = [raised(spot(road, p, look, origin), road, lane_level(road, p) + 0.01)[0] for p in stands]
    bar = [p + UP * 0.69 for p in feet]
    at = ends.mean(0) + look * 0.35
    middle, way, right = raised(spot(road, at, look, origin), road, lane_level(road, at))
    flag = sheet(middle - right * 0.17 + way * 0.03, middle + right * 0.17 + way * 0.03, 0.3, 0.66, way)
    stump, pylon = (raised(spot(road, at, (0, 1), origin), road, rest(road, at, lift))[0] for at, lift in (((8.0, -4.1), -0.03), ((7.6, -4.2), 0.01)))
    info_at = ends[0] - across * 1.75 + look * 0.3
    shield = Place(road, info_at - across * 0.5 - look * 0.15, across, origin)
    face, plate = slab(shield, RIM * 1.1, 1.72, 0.03, 1 if spot(road, info_at, look, origin)[1] @ shield.y > 0 else -1)
    stake = tube([shield.at(0, 0, -0.5), shield.at(0, 0, 1.8)], [0.025, 0.025], 8)
    old = spot(road, info_at - across * 0.85 - look * 0.3, (0, 1), origin)[0]
    post = (16.3, -6.9)
    return gather(
        {"hanging": flag, "paint_yellow": join(hoops), "dirtlane": track_bed(road, origin)},
        striped(bar[0], bar[1], 10, 0.01),
        *(banded(p) for p in feet),
        left_rail(road, origin),
        board(road, info_at, look, "forestinfo", 0.62, 1.5, 0.12, origin, "orange", 4),
        {"daigo": face, "steel": join([plate, stake])},
        board(road, ends[1] + look * 0.12, look, "snakes", 0.5, 0.45, 0.32, origin, "steel", 8),
        board(road, ends[1] + across * 0.75 + look * 1.0, look, "keepout", 0.4, 0.4, 0.5, origin, "paint_yellow"),
        {"logwood": join([cylinder(stump, 0.17, 0.48), tube([old + UP * z for z in (-0.4, 0.8, 1.25)], [0.07, 0.06, 0.03], 8)])},
        crossing(road, post, roadward(road, post), "d", origin),
        banded(pylon),
    )


def beside_monument(road, origin=ORIGIN):
    look, wide = (0.2, 1.0), 1.5
    foot, way, right = spot(road, (6.7, -5.1), look, origin)
    timber = [box(foot + right * x - UP * 0.5, right, (0.13, 2.75, 0.13)) for x in (-wide / 2 - 0.07, wide / 2 + 0.07)]
    timber += [box(foot + UP * low, right, (long, high, deep)) for low, long, high, deep in ((1.98, wide + 0.4, 0.14, 0.15), (0.62, wide + 0.4, 0.26, 0.15), (0.88, wide, 1.1, 0.04))]
    a, b = foot - right * wide / 2, foot + right * wide / 2
    maps = {"wadamap": sheet(a + way * 0.03, b + way * 0.03, 0.9, 1.96, way), "wadaplank": sheet(a + way * 0.08, b + way * 0.08, 0.63, 0.87, way), "wood": join(timber)}
    rocks = [stone(spot(road, (3.9, -3.9), look, origin)[0] + UP * 0.12, (0.75, 0.36, 0.4), 52, 0.5, 0.05)]
    logs = []
    for p, q, r in (((7.0, -3.5), (4.8, -2.95), 0.15), ((4.3, -2.8), (2.0, -2.25), 0.1)):
        p, q = (spot(road, k, look, origin)[0] + UP * r * 0.9 for k in (p, q))
        tip = (q - p) / np.linalg.norm(q - p) * 0.01
        logs += [spar([p, q], r, 12), spar([p, p - tip], [r, 0.01], 12), spar([q, q + tip], [r, 0.01], 12)]
    stones = {"cobble": join(rocks), "logwood": join(logs)}
    return gather(maps, board(road, (5.2, -4.7), look, "fee", 0.6, 0.45, 1.05, origin, "logwood", -2), stones)


def parking_signs(road, origin=ORIGIN):
    look = (0.9, -0.45)
    foot, way, right = spot(road, (-10.6, 9.0), look, origin)
    plank = sheet(foot - right * 0.6 + way * 0.07, foot + right * 0.6 + way * 0.07, 0.82, 1.1, way)
    fee = sheet(foot - right * 0.2 + way * 0.012, foot + right * 0.2 + way * 0.012, 0.48, 0.78, way)
    return gather(
        board(road, (-11.8, 6.2), look, "wildlifemap", 1.25, 1.3, 1.0, origin, "wood", thick=0.12, over=0.04),
        board(road, (-8.7, 13.9), (0.5, -0.87), "dumping_old", 0.5, 0.95, 1.3, origin, "logwood", -2, 0.08),
        board(road, (-10.6, 9.0), look, "wildlife", 0.6, 0.5, 2.0, origin),
        {"paidparking": plank, "fee": fee, "logwood": box(foot + UP * 0.82 + way * 0.04, right, (1.2, 0.28, 0.03))},
    )


PARTS = {"forest_road": forest_road, "beside_monument": beside_monument, "parking_signs": parking_signs}
