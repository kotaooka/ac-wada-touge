import numpy as np
from scipy.spatial import ConvexHull

from . import passhouse, village
from .grid import ORIGIN

ROADS = ("road_?", "lane", "v_asphalt", "v_slab")
LINES = ("mark_line", "mark_stop", "mark_tomare")
LOOSE = ("gravel", "lot", "dirt", "v_gravel")
GRASS = ("ground_?", "grasstrack")
WATER = ("streamwater",)
GLASS = ("v_glass_?",)
STONE = (
    "concrete", "kerb", "masonry", "blocks", "cobble", "rubble", "footwall", "shotcrete", "rockface", "granite", "weirface", "plinth", "grate", "manhole",
    "v_stone?", "v_boulder", "v_kenchi?", "v_drystone", "v_base", "v_bconc", "v_bmoss", "v_blitter", "v_wrubble", "v_wgutter", "v_wcoping", "v_redpave", "streambed",
)
SOAKED = (*ROADS, "concrete", "kerb", "masonry", "blocks", "cobble", "footwall", "shotcrete", "weirface", "v_bconc", "v_bmoss", "v_blitter", "v_base", "v_wgutter", "v_wcoping", "v_tarpgreen", "tea_tarp", "banner")
SMOOTH = (
    *GLASS, "v_machine_lit_?", "v_vend_?", "tea_bay_?", "mirror", "rail", "steel", "chain", "orange", "cone_red", "paint_?", "drum_?", "diamond_?", "round_?", "sign_?", "plate_?",
    "v_tin_?", "v_shutter?", "v_sheet", "v_panels", "v_buspanel", "v_phone", "tea_sheet", "tea_shutter", "redroof", "lamp_glow", "lamp_warm",
)
ROUGH = (*GRASS, *LOOSE, "far", "leaf", "leaf_dark", "cedar_leaf", "fern", "weed", "tuft", "cedar_full", "leaf_full", "cedar_bark", "cedar_trunk", "cedar_foot", "oak_bark", "bark", "rope", "logwood", "tea_log")
COVERED = (*ROADS, *LINES, *LOOSE, *STONE, *WATER)
USED = {
    "PUDDLES_MATERIALS": ROADS, "SOAKING_MATERIALS": SOAKED, "SMOOTH_MATERIALS": SMOOTH, "ROUGH_MATERIALS": ROUGH, "LINES_MATERIALS": LINES,
    "GRASS_MATERIALS": GRASS, "OCCLUDING_MATERIALS": COVERED, "Materials": WATER,
}
MIST = 8
MIST_FROM = 0.62


def names(group):
    return ", ".join(group)


def numbers(values):
    return ", ".join(f"{v:.2f}" for v in np.ravel(values))


def lid(points):
    p = np.asarray(points, float)
    flat = p[:, [0, 2]]
    hull = flat[ConvexHull(flat).vertices]
    best = None
    for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        way = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        axes = np.array([way, [-way[1], way[0]]])
        spread = hull @ axes.T
        low, high = spread.min(0), spread.max(0)
        area = np.prod(high - low)
        if best is None or area < best[0]:
            best = (area, np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]]) @ axes)
    corners = best[1]
    plane = np.linalg.lstsq(np.c_[flat, np.ones(len(flat))], p[:, 1], rcond=None)[0]
    return np.c_[corners[:, 0], np.c_[corners, np.ones(4)] @ plane, corners[:, 1]]


def eave(top):
    pairs = [(top[i], top[(i + 1) % 4]) for i in range(4)]
    return min(pairs, key=lambda pair: pair[0][1] + pair[1][1])


def sheltering(house):
    bay = any(village.BAY in hole for hole in house.get("holes", ()))
    return bay or (house.get("walls") is None and house["deep"] >= 1.5)


def covers(road, ground, origin=ORIGIN):
    made = [("teahouse canopy", lid(passhouse.canopy(passhouse.Home(road, origin))["tea_sheet"][0][0]))]
    g = village.Ground(road, ground, origin)
    for name, house in village.HOUSES.items():
        if sheltering(house):
            made.append((name, lid(np.concatenate([part[0] for part in village.building(g, house)[house["roof"]]]))))
    return made


def spread(points, gap):
    kept = []
    for p in points:
        if all(np.linalg.norm(p - q) > gap for q in kept):
            kept.append(p)
    return kept


def mists(road, ground, meshes=(), origin=ORIGIN, reach=9.0, lift=1.2):
    g = village.Ground(road, ground, origin)
    wet = [m.points for m in meshes if m.material in WATER]
    made = spread(np.concatenate(wet)[::7] + [0.0, lift, 0.0], 70.0) if wet else []
    count = max(MIST - len(made), 0)
    rows = np.linspace(len(road.centre) * MIST_FROM, len(road.centre) - 1, count + 2)[1:-1].astype(int)
    across = road.left[rows] - road.right[rows]
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    sides = np.stack([g.put(road.centre[rows] + across * e * (road.width[rows, None] / 2 + reach) - village.CORNER) for e in (1, -1)])
    low = sides[np.argmin(sides[..., 1], axis=0), np.arange(count)]
    return [*made, *(low + [0.0, lift, 0.0])]


def rain(tops=()):
    lines = ["[RAIN_FX]", *(f"{key} = {names(USED[key])}" for key in ("PUDDLES_MATERIALS", "SOAKING_MATERIALS", "SMOOTH_MATERIALS", "ROUGH_MATERIALS", "LINES_MATERIALS"))]
    lines += [f"STREAM_EDGE_{i} = {numbers(eave(top))}" for i, (_, top) in enumerate(tops)]
    return "\n".join(lines) + "\n"


def smoke(spots):
    made = []
    for i, p in enumerate(spots):
        made.append(f"""[SMOKE_{i}]
POSITION = {numbers(p)}
DIRECTION = 0, 1, 0
SPEED = 0.05
SIZE = 7
COLOR = 0.78, 0.82, 0.86, 0.22
COLOR_CONSISTENCY = 0.9
SPREAD = 1
GROW = 0.4
INTENSITY = 0.05 * WADA_MIST_TIME + 0.05 * WADA_MIST_WET
THICKNESS = 0.3
LIFE = 30
TARGET_Y_VELOCITY = 0.02
""")
    return "\n".join(made)


FIXED = f"""
[GRASS_FX]
GRASS_MATERIALS = {names(GRASS)}
OCCLUDING_MATERIALS = {names(COVERED)}
ORIGINAL_GRASS_MATERIALS =
MASK_BLUR = 1
SHAPE_SIZE = 2.2
SHAPE_TIDY = 0
SHAPE_CUT = 0
SHAPE_WIDTH = 1

[INCLUDE: common/materials_track.ini]

[Material_Water]
Materials = {names(WATER)}
Type = POND
UnevenWaterFix = 1

[CONDITION_0]
NAME = WADA_MIST_TIME
INPUT = SUN
LUT = (|0=0.2|70=0.3|84=1|96=1|110=0.6|180=0.6|)
LAG = 0.97

[CONDITION_1]
NAME = WADA_MIST_WET
INPUT = RAIN_WETNESS
LUT = (|0=0|1=1|)
LAG = 0.97
"""


def config(tops=(), spots=()):
    return "\n".join(part for part in (rain(tops), FIXED, smoke(spots)) if part)


def site(road, ground, meshes=(), origin=ORIGIN):
    return config(covers(road, ground, origin), mists(road, ground, meshes, origin))


CONFIG = config()
