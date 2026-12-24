import numpy as np
from scipy.ndimage import gaussian_filter

from .stonework import (
    carpet,
    cloud,
    evened,
    grown,
    photo,
    picture,
    ramp,
    spread,
    streaked,
)

RUST = np.array([104.0, 62.0, 36.0])
GRIME = (44, 42, 36)
METRES = {
    "worn_corrugated_iron": 1.8, "rusty_corrugated_iron": 2.0, "corrugated_iron_02": 2.7, "box_profile_metal_sheet": 2.0, "painted_metal_shutter": 2.0,
    "rusty_metal_sheet": 2.0, "old_planks_02": 2.0, "wood_planks_grey": 1.5, "dark_planks": 2.0, "weathered_brown_planks": 1.8, "plywood": 0.5,
    "roof_09": 2.6, "roof_07": 2.0, "painted_plaster_wall": 2.0, "white_plaster_rough_01": 1.0, "river_small_rocks": 2.9, "concrete_wall_007": 3.0,
}
SOURCES = (*METRES, "concrete_moss", "forest_leaves_04")
PITCH = 32
LOOKS = {
    "v_black": ("old_planks_02", 2.0, (40, 33, 29), 0.5, 1024, {"streaks": 0.2}),
    "v_darkwood": ("old_planks_02", 2.0, (54, 44, 37), 0.6, 1024, {"streaks": 0.2}),
    "v_eaves": ("old_planks_02", 1.0, (70, 55, 44), 0.6, 512, {}),
    "v_oldwood_up": ("wood_planks_grey", 1.0, (80, 68, 58), 0.7, 512, {"streaks": 0.2}),
    "v_newwood": ("old_planks_02", 1.0, (142, 100, 66), 0.6, 512, {"streaks": 0.25}),
    "v_portwood": ("old_planks_02", 2.0, (138, 101, 68), 0.6, 512, {"streaks": 0.25}),
    "v_blackboard": ("old_planks_02", 2.0, (36, 35, 35), 0.3, 512, {"streaks": 0.15}),
    "woodwall": ("old_planks_02", 3.1, (48, 38, 31), 0.6, 512, {"streaks": 0.2}),
    "v_oldwood": ("weathered_brown_planks", 1.0, (92, 77, 64), 0.6, 512, {}),
    "wood": ("weathered_brown_planks", 1.0, (60, 46, 36), 0.6, 512, {}),
    "tea_plank": ("weathered_brown_planks", 1.0, (124, 111, 95), 0.5, 512, {}),
    "v_orange": ("dark_planks", 2.0, (142, 88, 52), 0.5, 512, {"streaks": 0.25}),
    "v_siding": ("dark_planks", 2.0, (156, 120, 82), 0.5, 512, {"streaks": 0.25}),
    "v_plyold": ("plywood", 1.0, (124, 108, 88), 0.6, 512, {"streaks": 0.25, "sheets": 1}),
    "v_cream": ("white_plaster_rough_01", 1.0, (174, 161, 134), 0.5, 512, {"streaks": 0.15}),
    "v_stucco": ("painted_plaster_wall", 2.0, (152, 144, 127), 0.7, 1024, {"streaks": 0.2, "stains": 0.15}),
    "v_whitewall": ("painted_plaster_wall", 2.0, (184, 182, 172), 0.7, 1024, {"streaks": 0.18, "stains": 0.1}),
    "whitewall": ("painted_plaster_wall", 2.0, (176, 171, 158), 0.7, 512, {"streaks": 0.18, "stains": 0.1}),
    "tea_gable": ("painted_plaster_wall", 2.7, (174, 172, 163), 0.7, 512, {"streaks": 0.2, "stains": 0.12}),
    "tea_side": ("white_plaster_rough_01", 3.0, (154, 138, 114), 0.6, 512, {"streaks": 0.2, "stains": 0.15}),
    "v_base": ("concrete_wall_007", 2.0, (128, 126, 118), 0.5, 1024, {"streaks": 0.3, "stains": 0.2, "moss": -0.7}),
    "v_slab": ("concrete_wall_007", 2.0, (136, 132, 121), 0.5, 1024, {"stains": 0.3}),
    "v_bconc": ("concrete_wall_007", 2.0, (132, 126, 114), 0.5, 512, {"streaks": 0.3, "stains": 0.2, "moss": -0.7}),
    "v_bmoss": ("concrete_wall_007", 2.0, (56, 51, 40), 0.5, 512, {"streaks": 0.3, "stains": 0.3, "moss": -0.15}),
    "v_bunder": ("concrete_wall_007", 2.0, (66, 66, 58), 0.5, 1024, {"streaks": 0.3, "stains": 0.2, "moss": 0.05}),
    "v_shed": ("corrugated_iron_02", 2.0, (64, 70, 74), 0.6, 512, {"streaks": 0.2}),
    "v_tin_white": ("worn_corrugated_iron", 2.0, (144, 145, 140), 0.8, 512, {"rust": 0.2, "streaks": 0.2}),
    "v_tin_brown": ("rusty_corrugated_iron", 2.0, (90, 70, 54), 0.7, 1024, {"streaks": 0.2}),
    "greywall": ("worn_corrugated_iron", 3.1, (122, 122, 118), 0.9, 512, {"rust": 0.6, "streaks": 0.2}),
    "tea_sheet": ("worn_corrugated_iron", 1.0, (196, 190, 168), 0.8, 512, {"rust": 0.35}),
    "redroof": ("rusty_corrugated_iron", 1.0, (122, 48, 44), 0.5, 512, {"rust": 0.3}),
    "v_tin_red": ("box_profile_metal_sheet", 2.0, (96, 34, 30), 0.8, 512, {"rust": 0.3, "streaks": 0.2}),
    "v_tin_pink": ("box_profile_metal_sheet", 2.0, (112, 72, 67), 0.5, 512, {"rust": 0.15, "streaks": 0.2}),
    "v_tin_grey": ("box_profile_metal_sheet", 2.0, (104, 108, 110), 0.1, 512, {"rust": 0.2, "streaks": 0.2}),
    "v_tin_moss": ("box_profile_metal_sheet", 2.0, (112, 118, 86), 0.1, 512, {"rust": 0.2, "streaks": 0.25}),
    "v_tin_dark": ("box_profile_metal_sheet", 1.0, (66, 68, 70), 0.1, 512, {"rust": 0.1, "streaks": 0.15}),
    "v_tin_blue": ("box_profile_metal_sheet", 2.0, (92, 119, 143), 0.1, 512, {"rust": 0.15, "streaks": 0.2}),
    "v_tin_sky": ("box_profile_metal_sheet", 3.0, (122, 168, 180), 0.1, 512, {"rust": 0.15, "streaks": 0.2}),
    "bluewall": ("rusty_metal_sheet", 1.0, (40, 80, 122), 0.3, 512, {"streaks": 0.15}),
    "v_shutter": ("painted_metal_shutter", 1.4, (156, 156, 149), 0.6, 512, {"rust": 0.1, "streaks": 0.1}),
    "v_shutter_dark": ("painted_metal_shutter", 2.3, (60, 54, 50), 0.5, 512, {"rust": 0.15}),
    "v_shutter_black": ("painted_metal_shutter", 1.0, (52, 56, 60), 0.5, 512, {"rust": 0.1}),
    "tea_shutter": ("painted_metal_shutter", 1.3, (38, 64, 96), 0.4, 512, {"rust": 0.3, "streaks": 0.2}),
    "v_kawara": ("roof_09", 2.0, (50, 53, 55), 0.12, 1024, {"moss": -0.9}),
    "v_kawara_brown": ("roof_09", 2.0, (60, 49, 41), 0.3, 1024, {"moss": -0.8}),
    "v_kawara_grey": ("roof_09", 2.0, (74, 77, 73), 0.12, 1024, {"moss": -0.6}),
    "v_shingle": ("roof_07", 2.0, (62, 61, 46), 0.5, 512, {"moss": -0.3}),
    "streambed": ("river_small_rocks", 1.6, (58, 56, 47), 0.6, 1024, {"wet": 0.25}),
}
BUMPY = (
    "v_shed", "v_tin_white", "v_tin_brown", "greywall", "tea_sheet", "redroof", "v_tin_red", "v_tin_pink", "v_tin_grey", "v_tin_moss", "v_tin_dark", "v_tin_blue", "v_tin_sky",
    "v_shutter", "v_shutter_dark", "v_shutter_black", "tea_shutter", "v_kawara", "v_kawara_brown", "v_kawara_grey", "v_shingle", "v_orange", "v_siding",
    "v_oldwood", "v_black", "v_darkwood", "streambed",
)


def seamless(a, size):
    edge = len(a) - size
    w = ramp(np.arange(edge) / edge, 0.0, 1.0)[None, :, None]
    b = a[:, :size].copy()
    b[:, :edge] = a[:, :edge] * w + a[:, size:] * (1 - w)
    w = w.transpose(1, 0, 2)
    out = b[:size].copy()
    out[:edge] = b[:edge] * w + b[size:] * (1 - w)
    return out


def fitted(folder, name, kind, tile, size, most=2048):
    share = tile / METRES[name]
    if share >= 1.5:
        return photo(folder, name, kind, size, min(round(share), 2))
    if share > 0.75:
        return photo(folder, name, kind, size)
    whole = min(round(size / share / 2) * 2, most)
    a = photo(folder, name, kind, whole)
    edge = min(size // 8, whole - size)
    return seamless(a[: size + edge, : size + edge], size)


def recoloured(a, colour, keep):
    shade = gaussian_filter(a.mean(-1), len(a) / 12, mode="wrap")
    a = evened(a * (shade.mean() / shade)[..., None] ** 0.9, 0.6)
    light = a.mean(-1, keepdims=True)
    hue = a - light
    scale = np.mean(colour) / light.mean()
    return np.array(colour, float) * light / light.mean() + keep * scale * (hue - hue.mean((0, 1)))


def rusted(base, seed, amount):
    size = len(base)
    k = cloud(seed, (70, 9), size) * 0.6 + cloud(seed + 1, 12, size) * 0.5 + cloud(seed + 2, 1.6, size) * 0.3
    spot = ramp(k, 2.3 - 1.6 * amount, 2.9 - 1.6 * amount)[..., None]
    halo = (0.45 * ramp(k, 1.5 - 1.6 * amount, 2.8 - 1.6 * amount))[..., None]
    fleck = (1 + 0.18 * cloud(seed + 3, 1.1, size))[..., None]
    base = base * (1 - halo) + RUST * 1.25 * halo
    return base * (1 - spot) + RUST * fleck * spot


def stained(base, seed, amount):
    size = len(base)
    k = (amount * ramp(cloud(seed, 40, size) * 0.7 + cloud(seed + 1, 9, size) * 0.5 + cloud(seed + 2, 2, size) * 0.2, 0.2, 1.9))[..., None]
    return base * (1 - k) + np.array(GRIME) * 1.6 * k


def sheeted(base, count):
    size = len(base)
    x = np.arange(size) / size * count % 1
    line = np.minimum(x, 1 - x) * size / count
    return base * (1 - 0.6 * ramp(1.6 - line, 0.0, 1.0) - 0.12 * ramp(5.0 - line, 0.0, 1.0))[None, :, None]


def made(folder, name, seed):
    source, tile, colour, keep, size, more = LOOKS[name]
    face = recoloured(fitted(folder, source, "Diffuse", tile, size), colour, keep)
    relief = fitted(folder, source, "nor_dx", tile, size)
    if "sheets" in more:
        face = sheeted(face, more["sheets"])
    if "rust" in more:
        face = rusted(face, seed, more["rust"])
    if "stains" in more:
        face = stained(face, seed + 5, more["stains"])
    if "streaks" in more:
        face = streaked(face, seed + 10, more["streaks"], GRIME)
    if "wet" in more:
        face = face * (1 - more["wet"] * ramp(cloud(seed + 15, 24, size), 0.0, 1.6))[..., None]
    if "moss" in more:
        moss = carpet(folder, size, 40, seed + 20)
        face, relief = grown(face, relief, moss, spread(seed + 25, size, more["moss"]))
    return face, relief


def grating(folder, wide=1024, high=256, seed=2400):
    steel = recoloured(photo(folder, "rusty_metal_sheet", "Diffuse", wide)[:high], (112, 108, 98), 0.9)
    litter = photo(folder, "forest_leaves_04", "Diffuse", wide)[:high]
    litter = (litter * 0.45 + litter.mean(-1, keepdims=True) * 0.55) / litter.mean() * np.array([54.0, 47.0, 36.0])
    x, y = np.arange(wide)[None, :], np.arange(high)[:, None]
    bar = ramp(4.0 - abs(x % PITCH - PITCH / 2), 0.0, 1.5)
    rod = 0.85 * np.max([ramp(4.5 - abs(y - high * f), 0.0, 2.0) for f in (1 / 6, 1 / 2, 5 / 6)], axis=0)
    rim = np.maximum(ramp(10.0 - np.minimum(y, high - 1 - y), 0.0, 1.5), ramp(5.0 - np.minimum(x, wide - 1 - x), 0.0, 1.5))
    top = np.maximum(np.maximum(bar, rod), rim)
    field = cloud(seed, 34, wide)[:high] * 0.7 + cloud(seed + 1, 7, wide)[:high] * 0.4
    full = ramp(field + 0.9 * ramp(abs(y / high - 0.5), 0.2, 0.5), 0.9, 1.5)
    across = (x - PITCH / 2 - 4) % PITCH / (PITCH - 8)
    side = (0.5 * np.clip(across, 0, 1) ** 3 + 0.12 * np.clip(1 - across, 0, 1) ** 3) * np.ones((high, 1))
    gap = np.array([15.0, 14.0, 13.0]) + steel * side[..., None]
    gap = gap * (1 - full[..., None]) + litter * (0.55 + 0.45 * full[..., None]) * full[..., None]
    wear = 1 + 0.16 * ramp(top, 0.85, 1.0) - 0.25 * (ramp(top, 0.2, 0.6) - ramp(top, 0.6, 0.95))
    solid = ramp(top, 0.25, 0.6)[..., None]
    grime = (0.3 * ramp(cloud(seed + 5, 40, wide)[:high] * 0.7 + cloud(seed + 6, 9, wide)[:high] * 0.5, 0.2, 1.9))[..., None]
    face = (steel * wear[..., None] * (1 - grime) + np.array(GRIME) * 1.6 * grime) * solid + gap * (1 - solid)
    level = gaussian_filter(np.maximum(top, 0.6 * full * (1 + 0.15 * cloud(seed + 9, 1.5, wide)[:high])), 0.7, mode="wrap")
    lean = np.stack([-np.gradient(level, axis=1), -np.gradient(level, axis=0), np.full(level.shape, 0.28)], -1)
    lean /= np.linalg.norm(lean, axis=-1, keepdims=True)
    return face, lean * 127.5 + 127.5


def littered(folder, size=512, seed=2500):
    road = recoloured(photo(folder, "concrete_wall_007", "Diffuse", size), (46, 45, 43), 0.3)
    leaves = photo(folder, "forest_leaves_04", "Diffuse", size)
    leaves = (leaves * 0.2 + leaves.mean(-1, keepdims=True) * 0.8) / leaves.mean() * np.array([43.0, 36.0, 28.0])
    deep = ramp(cloud(seed, 26, size) * 0.7 + cloud(seed + 1, 5, size) * 0.5, -0.7, 0.5)[..., None]
    return road * (1 - deep) + leaves * deep


def pictures(folder, only=None):
    out = {}
    if only is None or "v_blitter" in only:
        out["v_blitter"] = picture(littered(folder))
    if only is None or "grate" in only:
        out["grate"], out["grate_nm"] = (picture(a) for a in grating(folder))
    for i, name in enumerate(LOOKS):
        if only is not None and name not in only:
            continue
        face, relief = made(folder, name, 1200 + 40 * i)
        out[name] = picture(face)
        if name in BUMPY:
            out[f"{name}_nm"] = picture(relief).resize((512, 512))
    return out
