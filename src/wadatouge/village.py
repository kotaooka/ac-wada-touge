import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import bridges, props, scenery
from .grid import ORIGIN
from .landmarks import box, quad
from .mesh import dense_edge, inside_polygon, inside_road, to_track
from .scenery import join, tube
from .solids import beam, facing, loft
from .street import lamp, lens, pipe
from .surface import Soup

CORNER = np.array([-58400.0, -37200.0])
UP = np.array([0.0, 1.0, 0.0])
METRES = 2.0
THICK = 0.12
RECESS = 0.09
BAY = "bay"
UNSEEN = "unseen"
APRON = "apron"
SKIRT = 0.9

LEFT_EDGE = (
    (35.0, 63.1), (37.0, 62.8), (41.0, 62.6), (43.5, 62.4), (47.0, 61.9), (52.0, 60.9), (57.0, 60.5), (61.0, 59.5), (65.0, 57.6), (68.0, 56.3),
    (69.6, 55.7), (70.9, 54.1), (72.5, 52.8), (74.2, 51.8), (76.4, 50.9), (78.0, 50.6), (79.9, 50.9), (81.8, 51.5), (83.5, 52.2),
    (86.0, 53.2), (89.1, 54.4), (90.8, 55.3), (92.6, 56.3), (95.9, 58.4), (103.0, 63.4), (109.0, 67.9), (115.3, 72.4), (122.0, 78.2),
    (130.2, 85.7), (133.0, 88.5), (137.2, 92.6), (139.5, 94.8),
)
RIGHT_EDGE = (
    (35.0, 59.75), (41.0, 59.5), (44.0, 59.1), (50.0, 58.4), (55.0, 57.4), (60.0, 56.1), (65.0, 54.2), (68.0, 52.5), (71.0, 50.0),
    (74.0, 47.8), (77.0, 46.6), (80.3, 46.6), (83.8, 48.1), (87.5, 49.7), (92.9, 52.2), (98.1, 55.2), (101.5, 57.2), (104.8, 59.5),
    (108.3, 61.6), (111.6, 63.8), (115.0, 66.0), (118.2, 68.5), (122.6, 72.5), (127.1, 76.5), (133.1, 81.9), (139.0, 87.4), (141.5, 89.7),
)
COBBLE = ((66.4, 35.6), (72.1, 40.4), (78.6, 45.2), (80.9, 45.85), (84.1, 47.4), (87.95, 49.1))
STAIRS = {
    "house": {"left": ((79.2, 45.35), (80.3, 42.6)), "right": ((82.25, 46.5), (82.35, 43.4)), "low": 328.74, "high": 329.9, "steps": 6, "skin": "v_base", "rail": "right"},
    "inn": {"left": ((94.5, 51.4), (95.25, 50.2)), "right": ((93.1, 50.65), (93.85, 49.3)), "low": 328.4, "high": 330.0, "steps": 7, "skin": "v_base", "rail": "right"},
    "east": {"left": ((137.55, 84.95), (139.85, 82.45)), "right": ((135.85, 83.4), (138.15, 80.9)), "low": 326.08, "high": 327.25, "steps": 7, "skin": "v_slab", "rail": "left"},
}
HEDGE_WEST, HEDGE_BANK = ("right", 88.4, 92.75, 0.7), ("right", 93.7, 100.0, 0.7)
EAST, EAST_END = ("right", 123.5, 135.6, 0.7), ("right", 136.95, 140.4, 0.7)
ALLEY_WALL = ((121.7, 63.2), (126.2, 64.2), (127.4, 62.6))
ALLEY = ((122.05, 73.83), (131.49, 62.18))
ALLEY_NEAR = ((0.0, -1.4), (2.0, -1.4), (9.0, -1.65))
RAMP = ((100.2, 56.6), (101.86, 53.52), (103.88, 49.78), (104.35, 49.2), (105.1, 48.55), (106.0, 47.8), (107.0, 47.1))
RAMP_RISE = (
    (0.0, 327.94), (0.5, 327.96), (1.0, 328.03), (1.5, 328.16), (2.0, 328.3), (2.5, 328.43), (3.0, 328.53), (3.5, 328.66), (4.0, 328.76), (4.5, 328.84), (5.0, 328.93),
    (5.5, 329.03), (6.0, 329.1), (6.5, 329.19), (7.0, 329.27), (7.5, 329.36), (8.0, 329.43), (8.5, 329.53), (9.0, 329.6), (9.5, 329.65), (10.0, 329.71), (11.0, 329.72),
)
RAMP_BELOW = ((0.0, 327.9), (1.5, 328.1), (2.0, 328.25), (5.5, 328.35), (6.0, 328.5), (6.5, 328.9), (7.0, 329.4), (7.5, 400.0), (99.0, 400.0))
WALL_FOOT = (88.0, 100.4, 0.3, 1.4, 0.12)
RAMP_HALF, RAMP_LANE = 0.8, (0.3, -0.13)


def ramp_line(aside=0.0, start=0.0, end=99.0, step=0.25):
    q = dense_edge(np.array(RAMP, float), 0.05)
    q = q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 1e-6]]
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    smooth = np.stack([gaussian_filter1d(q[:, k], 8, mode="nearest") for k in (0, 1)], 1)
    smooth[[0, -1]] = q[[0, -1]]
    way = np.gradient(smooth, axis=0)
    way /= np.hypot(*way.T)[:, None]
    at = np.arange(max(start, 0.0), min(end, run[-1]) + 1e-9, step)
    line = smooth + np.c_[-way[:, 1], way[:, 0]] * aside
    return np.stack([np.interp(at, run, line[:, k]) for k in (0, 1)], 1), at


def ramp_strip(near, far):
    return tuple(map(tuple, np.round(np.r_[ramp_line(near)[0], ramp_line(far)[0][::-1]], 3)))


def alley_strip(far=1.7):
    a, b = np.array(ALLEY)
    long = np.hypot(*(b - a))
    way = (b - a) / long
    side = np.array([way[1], -way[0]])
    near = [a + way * at + side * aside for at, aside in (*ALLEY_NEAR, (long, -0.6))]
    return tuple(map(tuple, (*near, b + side * far, a + side * far)))


YARDS = (
    ("v_gravel", ((96.6, 57.4), (95.5, 60.0), (91.7, 67.8), (93.4, 69.6), (98.5, 73.0), (103.5, 76.2), (106.9, 76.7), (104.0, 69.8), (101.2, 62.2))),
    ("v_slab", ((110.6, 67.0), (101.2, 62.2), (104.0, 69.8), (106.9, 76.7), (114.9, 81.4), (113.5, 84.4), (117.0, 85.6), (120.3, 80.4), (126.0, 84.3), (123.4, 89.0), (123.9, 90.3), (127.2, 92.0), (130.5, 93.7), (134.1, 95.1), (137.5, 96.7), (139.6, 94.6), (133.2, 87.0), (122.0, 76.4))),
    ("v_asphalt", ((70.4, 51.2), (68.9, 45.8), (66.0, 41.2), (64.2, 37.8), (66.6, 36.4), (72.2, 41.0), (78.5, 45.3), (81.0, 47.6))),
    ("v_slab", ((69.6, 55.0), (71.4, 56.8), (73.9, 55.0), (78.4, 53.2), (87.6, 57.8), (90.2, 58.6), (94.8, 60.6), (96.4, 58.3), (90.5, 54.6), (79.0, 50.0), (73.0, 52.0))),
    ("v_slab", ((101.2, 57.1), (102.4, 55.6), (107.0, 58.3), (111.6, 61.6), (116.1, 64.3), (119.0, 65.8), (118.8, 69.2), (110.0, 63.1), (101.5, 57.6))),
    ("v_slab", ((102.0, 56.6), (106.2, 59.2), (108.5, 55.3), (104.3, 52.6))),
    ("v_slab", ((33.0, 63.0), (33.3, 63.5), (35.4, 64.2), (37.2, 65.0), (38.4, 63.4), (43.8, 65.0), (45.0, 62.3), (40.0, 62.9))),
    ("v_slab", ramp_strip(RAMP_HALF, RAMP_LANE[0])), ("v_asphalt", ramp_strip(*RAMP_LANE)), ("v_slab", ramp_strip(RAMP_LANE[1], -RAMP_HALF)),
    ("v_asphalt", alley_strip()),
)
PLAZA_SPOTS = ((105.7, 67.6, 327.36), (102.2, 70.3, 327.45), (111.4, 71.6, 327.16), (107.6, 74.2, 327.16))
PLAZA_EXIT = (97.5, 58.0)
DUCT_AT, DUCT_LOW, DUCT_HIGH = 4.74, 2.2, 4.95
HOUSES = {
    "gatehouse": {"a": (20.83, 59.48), "b": (10.63, 62.78), "deep": 5.0, "high": (2.6, 3.4), "seat": 1.2, "plinth": False, "walls": "v_black", "roof": "v_kawara_grey"},
    "long wall": {"a": (37.6, 58.9), "b": (21.8, 59.5), "deep": 2.2, "high": (2.0, 2.5), "ridge": 0.4, "out": 0.45, "seat": 1.2, "plinth": False, "walls": "v_black", "roof": "v_kawara_grey"},
    "farm": {"a": (31.2, 37.0), "b": (31.2, 55.2), "deep": 12.0, "high": (4.6, 8.0), "walls": "v_whitewall", "roof": "v_tin_grey",
             "holes": (("end_b", 1.5, 2.6, 3.0, 1.2, "v_glass_alu"), ("end_b", 7.0, 2.6, 3.0, 1.2, "v_glass_alu"))},
    "farm wing": {"a": (34.6, 48.7), "b": (34.6, 54.3), "deep": 4.3, "high": (3.3, 4.6), "ridge": 1.0, "walls": "v_whitewall", "roof": "v_tin_white"},
    "white": {"a": (47.0, 53.6), "b": (39.4, 44.8), "deep": 9.3, "high": (5.5, 8.1), "walls": "v_brownwood", "roof": "v_kawara_grey",
              "holes": (("end_a", 1.2, 2.4, 3.4, 1.2, "v_glass_alu"), ("end_a", 5.2, 2.4, 3.4, 1.2, "v_glass_alu"), ("front", 1.5, 2.6, 3.4, 1.2, "v_glass_alu"), ("front", 6.0, 2.6, 3.4, 1.2, "v_glass_alu"))},
    "white north": {"a": (55.6, 51.3), "b": (48.3, 57.2), "deep": 4.2, "high": (2.5, 4.4), "ridge": 1.0, "walls": "v_brownwood", "roof": "v_kawara_grey",
                    "holes": (("front", 1.0, 3.2, 0.3, 1.8, "v_glass_alu"), ("front", 5.2, 2.2, 0.8, 1.2, "v_glass_alu"))},
    "white west": {"a": (44.7, 55.2), "b": (40.6, 50.2), "deep": 3.0, "high": (3.0, 3.9), "ridge": 1.0, "walls": "v_brownwood", "roof": "v_kawara_grey"},
    "back": {"a": (36.2, 37.4), "b": (32.0, 32.0), "deep": 6.6, "high": (5.0, 6.0), "walls": "v_darkwood", "roof": "v_tin_grey"},
    "red": {"a": (50.3, 63.3), "b": (61.6, 65.0), "deep": 6.0, "high": (4.75, 6.3), "ridge": 0.62, "out": 0.6, "walls": "v_darkwood", "roof": "v_tin_red",
            "holes": (("front", 0.3, 9.5, 3.25, 1.05, "v_glass_red"), ("front", 0.3, 5.6, 0.35, 1.9, "v_panels"), ("front", 6.0, 1.8, 0.35, 1.9, "v_shutter_dark"), ("front", 8.1, 1.7, 0.1, 2.15, "v_door"))},
    "red pent": {"a": (50.4, 62.6), "b": (61.7, 64.3), "deep": 1.5, "high": (2.45, 2.95), "ridge": 1.0, "walls": None, "roof": "v_tin_red"},
    "red wing": {"a": (61.5, 66.3), "b": (65.1, 66.8), "deep": 3.6, "high": (3.4, 4.1), "ridge": 1.0, "walls": "v_oldwood_up", "roof": "v_tin_grey"},
    "tin shed": {"a": (38.4, 63.1), "b": (43.4, 64.7), "deep": 3.4, "high": (3.3, 2.8), "ridge": 1.0, "out": 0.12, "walls": "v_shed", "roof": "v_tin_grey", "trim": "v_red",
                 "holes": (("end_a", 0.15, 2.85, -0.1, 2.45, "v_shutter_black"),)},
    "corner": {"a": (68.4, 45.6), "b": (71.2, 48.8), "deep": 4.0, "high": (3.7, 4.65), "out": 0.35, "walls": "v_oldwood", "roof": "v_kawara_brown",
               "holes": (("end_b", 0.1, 3.0, 2.0, 1.25, "v_sheet"), ("end_b", 0.9, 1.0, 3.3, 0.5, "v_whitewall"), ("end_b", 0.15, 0.72, 1.05, 0.95, "v_poster"), ("end_b", 1.75, 0.8, 0.95, 1.05, "v_stamp"), ("back", 0.55, 2.9, 0.75, 1.5, "v_harika"))},
    "store": {"a": (63.2, 38.5), "b": (67.6, 43.6), "deep": 5.0, "high": (4.05, 5.05), "walls": "v_oldwood_up", "roof": "v_kawara_grey",
              "holes": (("front", 0.6, 2.2, 0.0, 2.2, "v_hole"), ("front", 3.4, 1.6, 0.1, 2.1, "v_darkwood"))},
    "store awning": {"a": (64.4, 37.7), "b": (68.9, 42.9), "deep": 1.95, "high": (2.35, 2.75), "ridge": 1.0, "walls": None, "roof": "v_tin_red"},
    "store link": {"a": (67.2, 43.9), "b": (69.2, 46.3), "deep": 3.6, "high": (2.9, 3.4), "ridge": 1.0, "walls": "v_oldwood_up", "roof": "v_tin_red"},
    "lane house": {"a": (57.8, 31.5), "b": (60.9, 36.4), "deep": 4.2, "high": (3.2, 4.0), "walls": "v_oldwood", "roof": "v_tin_grey"},
    "lane house 2": {"a": (57.5, 22.5), "b": (60.3, 30.0), "deep": 6.0, "high": (3.2, 4.2), "walls": "v_oldwood_up", "roof": "v_tin_grey"},
    "lane shed": {"a": (71.4, 38.0), "b": (65.9, 35.8), "deep": 4.4, "high": (4.6, 5.9), "walls": "v_redsiding", "roof": "v_kawara_grey",
                  "holes": (("front", 1.2, 1.5, 2.75, 1.15, "v_glass_wood"), ("front", 0.55, 0.55, 2.7, 1.25, "v_whitewall"), ("front", 2.8, 0.55, 2.7, 1.25, "v_whitewall"))},
    "shop": {"a": (77.6, 52.9), "b": (87.6, 57.1), "deep": 5.6, "high": (5.8, 7.2), "ridge": 0.45, "out": 0.9, "walls": "v_darkwood", "roof": "v_kawara",
             "holes": (("front", 0.2, 1.9, 3.75, 1.75, "v_shutter_dark"), ("front", 2.2, 2.8, 3.75, 1.75, "v_rain_doors"), ("front", 5.1, 1.9, 3.75, 1.75, "v_rain_doors"), ("front", 7.0, 1.1, 3.75, 1.75, "v_shutter"),
                       ("end_a", 0.1, 3.6, 3.4, 2.2, "v_whitewall"))},
    "shop floor": {"a": (78.4, 52.3), "b": (88.0, 56.7), "deep": 7.6, "high": (3.0, 3.0), "flat": True, "walls": "v_darkwood", "roof": "v_tin_dark",
                   "holes": (("front", 0.2, 1.1, 0.05, 2.05, "v_door"), ("front", 1.5, 2.7, 0.05, 2.0, "v_shutter_dark"), ("front", 4.3, 2.7, 0.05, 2.0, "v_shutter_dark"), ("front", 7.1, 2.6, 0.05, 2.0, "v_shutter_dark"))},
    "shop pent": {"a": (77.9, 51.4), "b": (88.6, 56.3), "deep": 2.6, "high": (2.95, 3.7), "ridge": 1.0, "walls": None, "roof": "v_kawara"},
    "kitchen": {"a": (73.5, 54.0), "b": (78.1, 52.0), "deep": 4.6, "high": (2.95, 3.3), "ridge": 1.0, "out": 0.25, "walls": "v_orange", "roof": "v_tin_dark",
                "holes": (("front", 0.0, 4.5, -0.5, 1.0, "v_base"), ("front", 0.3, 1.7, 1.15, 1.2, "v_lattice"))},
    "kitchen west": {"a": (71.1, 56.0), "b": (73.5, 54.4), "deep": 3.8, "high": (2.75, 3.1), "ridge": 1.0, "out": 0.2, "walls": "v_orange", "roof": "v_kawara"},
    "canopy": {"a": (88.4, 56.0), "b": (90.8, 57.2), "deep": 5.5, "high": (2.45, 2.6), "ridge": 1.0, "walls": None, "roof": "v_newwood"},
    "garage": {"a": (95.2, 59.9), "b": (91.4, 67.7), "deep": 5.0, "high": (3.1, 4.1), "ridge": 0.62, "out": 0.3, "walls": "v_cream", "roof": "v_kawara_brown",
               "bay": 4.4,
               "holes": (("end_a", 0.15, 3.0, -0.2, 2.3, BAY), ("front", 0.15, 5.2, 0.25, 1.85, "v_glass_low"), ("front", 5.5, 2.4, 0.1, 2.0, "v_oldwood_up"))},
    "garage pent": {"a": (95.9, 60.1), "b": (92.0, 68.1), "deep": 1.0, "high": (2.25, 2.45), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"},
    "garage door pent": {"a": (90.4, 57.2), "b": (95.6, 59.6), "deep": 0.8, "high": (2.25, 2.5), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"},
    "south": {"a": (99.7, 53.0), "b": (90.2, 46.3), "deep": 7.9, "high": (5.7, 7.8), "out": 0.8, "walls": "v_brownwood", "roof": "v_kawara_grey",
              "holes": (("front", 0.5, 3.3, 3.45, 1.75, "v_rain_dark"), ("front", 3.9, 3.3, 3.45, 1.75, "v_rain_dark"), ("front", 7.3, 3.2, 3.45, 1.75, "v_rain_dark"), ("front", 1.0, 2.6, 0.4, 1.95, "v_glass_wood"), ("front", 4.4, 2.6, 0.4, 1.95, "v_glass_wood"), ("front", 7.8, 1.9, 0.4, 1.95, "v_door"))},
    "south pent": {"a": (100.6, 53.9), "b": (89.6, 46.1), "deep": 1.9, "high": (2.7, 3.3), "ridge": 1.0, "walls": None, "roof": "v_kawara_grey"},
    "south side": {"a": (103.9, 47.8), "b": (100.4, 53.4), "deep": 1.6, "high": (3.2, 3.6), "ridge": 1.0, "walls": None, "roof": "v_tin_red"},
    "south wing": {"a": (107.5, 44.5), "b": (103.8, 48.5), "deep": 4.6, "high": (3.1, 4.0), "walls": "v_brownwood", "roof": "v_tin_red"},
    "blue": {"a": (87.6, 43.2), "b": (78.3, 36.9), "deep": 10.0, "high": (5.5, 7.9), "out": 0.8, "walls": "v_darkwood", "roof": "v_kawara_blue",
             "holes": (*[("front", 0.9 + 2.2 * k, 2.1, 3.45, 1.7, "v_glass_wood") for k in range(4)], *[("front", 0.9 + 2.2 * k, 2.1, 0.45, 1.95, "v_glass_curtain") for k in range(4)])},
    "blue pent": {"a": (87.0, 44.04), "b": (77.72, 37.76), "deep": 1.9, "high": (2.6, 3.2), "ridge": 1.0, "walls": None, "roof": "v_kawara_blue"},
    "blue wing": {"a": (97.8, 35.5), "b": (90.8, 44.3), "deep": 3.2, "high": (2.8, 3.6), "ridge": 1.0, "walls": "v_brownwood", "roof": "v_kawara_blue"},
    "shelter": {"pad": True, "a": (106.2, 59.1), "b": (101.9, 56.4), "deep": 4.9, "high": (2.4, 3.15), "ridge": 1.0, "walls": None, "roof": "v_tin_patch"},
    "inn": {"a": (110.9, 62.4), "b": (106.3, 59.1), "deep": 5.2, "high": (5.15, 6.1), "out": 0.5, "walls": "v_stucco", "roof": "v_tin_white",
            "holes": (("front", 0.3, 4.6, 3.25, 1.4, "v_glass_inn5"), ("end_b", 0.06, 3.4, 3.25, 1.4, "v_glass_inn4"), ("front", 0.0, 4.96, 0.0, 2.25, "v_innply"), ("end_b", 0.1, 4.0, 0.1, 2.3, "v_ply"))},
    "inn awning": {"a": (110.8, 62.5), "b": (106.2, 59.2), "deep": 0.8, "high": (2.2, 2.4), "ridge": 1.0, "walls": None, "roof": "v_awning"},
    "inn east": {"a": (115.4, 65.3), "b": (111.1, 62.5), "deep": 5.2, "high": (4.05, 5.15), "ridge": 0.55, "out": 0.4, "walls": "v_oldwood_up", "roof": "v_tin_pink",
                 "holes": (("front", 0.1, 4.2, 3.0, 0.85, "v_glass_frost"), ("front", 0.1, 4.2, 0.35, 1.8, "v_glass_curtain"))},
    "inn low": {"a": (118.2, 66.6), "b": (115.5, 65.2), "deep": 4.6, "high": (3.3, 3.7), "out": 0.2, "walls": "v_oldwood", "roof": "v_tin_pink",
                "holes": (("end_a", 0.5, 2.2, 0.6, 1.6, "v_glass_low"), ("front", 0.42, 0.42, 1.3, 0.62, "v_child"), ("front", 1.0, 1.25, 0.35, 1.45, "v_glass_low"))},
    "inn lean-to": {"a": (121.01, 62.87), "b": (118.91, 66.97), "deep": 1.15, "high": (2.5, 2.95), "on": "inn low", "ridge": 1.0, "walls": None, "roof": "v_tin_brown"},
    "shed": {"a": (114.8, 57.4), "b": (110.6, 54.3), "deep": 4.4, "high": (3.1, 3.3), "skirt": 2.6, "walls": "v_oldwood_up", "roof": "v_tin_blue"},
    "pink": {"a": (128.5, 57.5), "b": (119.3, 51.3), "deep": 7.0, "high": (3.0, 4.35), "walls": "v_stucco", "roof": "v_tin_pink",
             "holes": (("front", 1.0, 3.4, 0.4, 1.9, "v_glass_alu"), ("front", 6.0, 2.8, 0.4, 1.9, "v_glass_alu"))},
    "toilet": {"a": (114.8, 81.4), "b": (112.9, 84.8), "deep": 9.0, "high": (2.6, 4.3), "out": 1.65, "over": 0.45, "walls": "v_cabin", "roof": "v_tin_dark", "spout": "eave",
               "holes": (("end_a", 0.0, 5.7, -0.5, 1.9, "v_formwork"), ("end_a", 0.4, 1.7, 2.72, 0.28, "v_hole"), ("end_a", 2.25, 1.5, 2.72, 0.28, "v_hole"), ("back", 0.5, 0.9, 0.0, 2.0, "v_newwood"), ("front", 0.5, 0.9, 0.0, 2.0, "v_newwood"))},
    "ports": {"a": (126.0, 84.3), "b": (122.9, 89.0), "deep": 6.8, "high": (2.75, 3.75), "out": 0.35, "walls": "v_portwood", "roof": "v_tin_dark",
              "holes": (("end_a", 0.15, 2.85, -0.1, 2.35, "v_shutter_cream"), ("end_a", 3.08, 2.85, -0.1, 2.35, "v_shutter_cream"), ("front", 0.35, 1.0, 1.55, 0.52, "v_paid"), ("front", 2.0, 0.85, 1.15, 0.68, "v_poster"), ("front", 4.0, 0.78, 0.0, 1.95, "v_tin_brown"),
                        ("back", 0.1, 1.0, -0.1, 2.3, "v_shutter_cream"), ("back", 1.35, 0.5, 1.15, 0.65, "v_poster"))},
    "lane end": {"a": (133.41, 80.56), "b": (127.81, 75.36), "deep": 4.6, "plot": True, "high": (3.3, 3.8), "walls": "v_oldwood_up", "roof": "v_tin_brown", "holes": (*[("front", 0.15 + 1.6 * k, 1.5, 0.9, 1.9, "v_plastic") for k in range(4)], ("end_b", 0.4, 2.8, 0.9, 1.9, "v_plastic"))},
    "lane end tall": {"a": (139.5, 80.4), "b": (134.4, 75.6), "deep": 6.0, "high": (5.1, 6.9), "out": 0.8, "walls": "v_oldwood_up", "roof": "v_kawara_grey",
                      "holes": (("front", 0.4, 2.6, 3.0, 1.6, "v_rain_dark"), ("front", 3.1, 2.6, 3.0, 1.6, "v_rain_dark"), ("front", 0.6, 2.4, 0.35, 1.95, "v_glass_frost"), ("front", 3.3, 2.4, 0.35, 1.95, "v_glass_frost"))},
    "lane end pent": {"a": (139.0, 80.93), "b": (133.9, 76.13), "deep": 1.5, "high": (2.35, 2.8), "ridge": 1.0, "walls": None, "roof": "v_kawara_brown"},
    "sky": {"a": (74.6, 70.6), "b": (84.7, 70.6), "deep": 6.5, "high": (2.7, 3.35), "walls": "v_whitewall", "roof": "v_tin_sky", "holes": (("front", 1.0, 2.4, 0.6, 1.5, "v_glass_alu"), ("front", 5.0, 2.4, 0.6, 1.5, "v_glass_alu"))},
}
STONES = (
    ("v_stone", ((88.3, 56.5), (89.0, 56.0), (90.3, 56.6)), 0.4, 0.5),
)
FENCES = ()
HEDGES = (
    (((38.2, 58.4), (40.8, 57.9)), 2.6), (((46.0, 57.2), (52.0, 56.2), (59.0, 54.6)), 2.0), (((61.5, 53.6), (65.5, 52.2)), 2.8),
    (((54.5, 61.8), (60.5, 62.3)), 1.5), (((63.0, 60.3), (66.5, 58.8)), 2.6), (((84.0, 45.6), (89.5, 48.4), (91.8, 49.3)), 1.9),
    (((95.4, 70.2), (99.0, 73.6), (104.0, 77.0)), 1.5), (((127.9, 72.9), (129.8, 74.6)), 1.6),
)
GARDENS = (((79.6, 47.2), (82.0, 46.5), (85.9, 48.2), (91.5, 50.7), (96.0, 53.2), (99.0, 55.1), (99.8, 53.6), (99.4, 53.0), (89.6, 46.1), (87.6, 43.2), (80.0, 43.4)),)
BUSHES = (
    (85.2, 46.6, 1.5, 1.6), (87.3, 47.2, 2.7, 2.0), (90.6, 49.3, 1.4, 1.5), (91.9, 49.2, 2.3, 1.7), (96.0, 51.9, 1.7, 1.5),
    (96.7, 52.4, 2.1, 1.7), (98.7, 53.7, 1.5, 1.5),
)
BROOK = (
    (14.7, 66.9), (16.2, 68.0), (18.0, 68.3), (22.0, 68.0), (30.0, 66.8), (36.0, 68.0), (42.0, 71.5), (48.0, 75.0), (55.0, 78.5), (65.0, 79.5), (72.5, 81.0), (80.0, 82.0), (84.0, 81.5), (88.0, 81.0),
    (91.5, 80.0), (95.0, 81.0), (99.0, 82.0), (103.0, 84.0), (107.5, 86.5), (112.0, 88.5), (117.0, 90.5), (122.0, 92.5), (128.5, 95.5), (135.0, 98.5), (142.0, 101.0), (149.0, 103.0),
)
FALL, DEPTH, LINED, EVEN, WIND = 0.004, 0.14, 97.0, 8, 1.5
TREES = ((97.0, 72.2, 8.5), (67.8, 62.6, 8.0), (63.5, 51.6, 6.0), (91.8, 74.5, 10.0), (84.3, 43.9, 5.5), (77.6, 42.6, 5.0))
BRIDGES = (((79.3, 61.0), (76.6, 66.2)), ((85.6, 63.9), (83.0, 70.4)))
POLES = {
    "bridge": (4.7, 71.4, 0.0, 8.0), "shed": (43.7, 63.2, 200.0, 9.5), "corner": (71.2, 55.0, -50.0, 9.5), "lane": (62.6, 36.2, 0.0, 9.0),
    "inn": (101.65, 56.1, 120.0, 9.5), "stone": (121.9, 70.3, 135.0, 9.5), "bend": (138.9, 96.9, 135.0, 9.0),
}
SPANS = (("bridge", "shed"), ("shed", "corner"), ("corner", "lane"), ("corner", "inn"), ("inn", "stone"), ("stone", "bend"))
LAMPS = ("shed", "inn", "stone")
LEAN = {"stone": 0.5}
STANDING = ("bridge",)
BOARDS = (
    ("v_guide", 90.0, 55.9, -30.0, 1.25, 1.25, 2.3, 1), ("v_warning", 95.57, 61.19, 26.0, 0.5, 1.75, 0.35, 1), ("v_map_black", 94.36, 64.61, 26.0, 1.25, 1.1, 0.95, 2),
    ("v_map_wood", 93.17, 67.03, 26.0, 2.2, 1.3, 0.75, 2), ("v_nopark", 98.2, 71.4, -42.0, 1.75, 0.95, 1.0, 2), ("v_soba_tall", 90.9, 56.8, -62.0, 0.75, 1.5, 0.35, 2),
    ("v_busback", 102.9, 77.0, -55.0, 0.8, 1.7, 0.5, 2),
    ("v_wc", 112.87, 80.84, -60.0, 0.34, 0.22, 1.65, 0), ("diamond_jog_r", 122.05, 69.98, 201.0, 0.45, 0.45, 1.95, 1),
)
LEVELLED = {"v_map_wood": "v_map_black"}
SOFT = ("v_hole", "v_line", "v_redpave", "leaf", "wire", "chain")


def world(points):
    return np.asarray(points, float)[..., :2] + CORNER


def edges():
    return world(LEFT_EDGE), world(RIGHT_EDGE)


def yards():
    return [{"name": f"village {i}", "polygon": world(p), "z": None, "look": look} for i, (look, p) in enumerate(YARDS)]


def plaza_spots(count, origin=ORIGIN, lift=0.5):
    flat_spots = np.array(PLAZA_SPOTS[:count])
    here = to_track(np.c_[world(flat_spots[:, :2]), flat_spots[:, 2]], origin)
    there = to_track(np.c_[np.tile(world(PLAZA_EXIT), (count, 1)), flat_spots[:, 2]], origin)
    return [(p + [0, lift, 0], q - p) for p, q in zip(here, there, strict=True)]


def outline(house):
    a, b = (np.array(house[k], float) for k in "ab")
    way = (b - a) / np.hypot(*(b - a))
    back = np.array([-way[1], way[0]]) * house["deep"]
    return np.array([a, b, b + back, a + back])


def occupied(spots, margin=0.0):
    spots = np.asarray(spots, float)[:, :2]
    hit = np.zeros(len(spots), bool)
    for shape in [world(outline(h)) for h in HOUSES.values()] + [world(p) for _, p in YARDS] + [world(p) for p in GARDENS]:
        hit |= inside_polygon(spots, shape)
        if margin:
            hit |= cKDTree(dense_edge(np.vstack([shape, shape[:1]]))).query(spots)[0] < margin
    for a, b in SPANS:
        line = dense_edge(world([POLES[a][:2], POLES[b][:2]]))
        hit |= cKDTree(line).query(spots)[0] < 1.6
    hit |= cKDTree(dense_edge(world(BROOK))).query(spots)[0] < 3.0
    return hit


class Ground:
    def __init__(self, road, dem, origin=ORIGIN):
        self.road, self.dem, self.origin = road, dem, origin
        self.tree = cKDTree(road.centre)

    def level(self, points):
        p = world(points)
        z = self.dem.sample(p[..., 0].ravel(), p[..., 1].ravel())
        flat = p.reshape(-1, 2)
        on = inside_road(self.road, flat)
        if on.any():
            _, i = self.tree.query(flat[on])
            across = self.road.left[i] - self.road.right[i]
            f = ((flat[on] - self.road.right[i]) * across).sum(1) / (across**2).sum(1)
            columns = np.clip(f, 0, 1) * (self.road.heights.shape[1] - 1)
            low = np.minimum(columns.astype(int), self.road.heights.shape[1] - 2)
            part = columns - low
            z[on] = self.road.heights[i, low] * (1 - part) + self.road.heights[i, low + 1] * part
        if not np.isfinite(z).all():
            raise ValueError("no elevation under the village")
        return z.reshape(p.shape[:-1])

    def put(self, points, lift=0.0):
        p = np.asarray(points, float)
        flat = world(p).reshape(-1, 2)
        z = self.level(p).ravel() + lift
        return to_track(np.c_[flat, z], self.origin).reshape(*p.shape[:-1], 3)


def flat(way):
    return np.array([way[0], 0.0, -way[1]])


def look(degrees):
    a = np.radians(degrees)
    return np.array([np.cos(a), 0.0, -np.sin(a)])


def patch(corners, along, down, at=None):
    c = np.asarray(corners, float)
    start = c[0] if at is None else at
    uv = np.c_[(c - start) @ along, (c - start) @ down] / METRES
    return quad(c, uv=uv)


def collect(parts, name, part):
    parts.setdefault(name, []).append(part)


def roof_height(house, y):
    low, high = house["high"]
    if house.get("flat"):
        return np.full(np.shape(y), low, float)
    at = np.clip(np.asarray(y, float) / house["deep"], -0.2, 1.2)
    ridge = house.get("ridge", 0.5)
    rise = np.where(at <= ridge, at / ridge, (1 - at) / max(1 - ridge, 1e-6))
    return low + (high - low) * rise


def floor(ground, house):
    if house.get("on"):
        return floor(ground, HOUSES[house["on"]])
    shape = outline(house)
    a, b, _, d = shape
    raw = getattr(getattr(ground, "dem", None), "raw", None)
    raw = ground if raw is None else Ground(ground.road, raw, ground.origin)
    out = (d - a) / house["deep"]
    level = float(raw.put(((a + b) / 2 + out * house.get("seat", -0.4))[None])[0, 1])
    inner = np.array([shape[i] * (1 - f) + shape[(i + 1) % 4] * f for i in range(4) for f in np.linspace(0, 1, 9)[:-1]])
    if house.get("plot"):
        f = np.linspace(0.1, 0.9, 7)
        level = float(np.median(raw.put(np.array([a + (b - a) * x + (d - a) * y for x in f for y in f]))[:, 1]))
    lowest = min(float(ground.put(inner)[:, 1].min()), float(raw.put(shape)[:, 1].min()), level)
    return level, max(lowest - 0.6 - level, -house.get("skirt", SKIRT))


def building(ground, house):
    shape = outline(house)
    a, b, _, d = shape
    long, deep = np.hypot(*(b - a)), house["deep"]
    along, back = flat((b - a) / long), flat((d - a) / deep)
    foot = ground.put(((a + b) / 2 - (d - a) / deep * 0.4)[None])[0]
    foot[1], base = floor(ground, house)
    corner = foot - along * long / 2 + back * 0.4
    out, over = house.get("out", 0.5), house.get("over", 0.35)
    ridge = house.get("ridge", 0.5) * deep

    def at(x, y, z):
        return corner + along * x + back * y + UP * z

    def top(y):
        return float(roof_height(house, y))

    parts = {}
    rows = [0.0, deep] if house.get("flat") or ridge <= 0 or ridge >= deep else [0.0, ridge, deep]
    for y0, y1 in itertools.pairwise(rows):
        c = [at(0, y0, top(y0)), at(long, y0, top(y0)), at(long, y1, top(y1)), at(0, y1, top(y1))]
        fall = (c[0] - c[3]) / np.linalg.norm(c[0] - c[3]) * (1 if y0 == 0 else -1)
        collect(parts, house["roof"], patch(c, along, fall))
        collect(parts, "v_eaves", patch([p - UP * THICK for p in c], back, along))
    trim = house.get("trim", "v_eaves")
    for x in (0.0, long):
        for y0, y1 in itertools.pairwise(rows):
            c = [at(x, y0, top(y0) - THICK), at(x, y1, top(y1) - THICK), at(x, y1, top(y1)), at(x, y0, top(y0))]
            collect(parts, trim, patch(c, back, UP))
    for y in (0.0, deep):
        c = [at(0, y, top(y) - THICK), at(long, y, top(y) - THICK), at(long, y, top(y)), at(0, y, top(y))]
        collect(parts, trim, patch(c, along, UP))
    if house["walls"] is None:
        return parts
    x0, x1, y0, y1 = over, long - over, out, deep - out
    steps = [y0, *[y for y in rows[1:-1] if y0 < y < y1], y1]
    ends = [(y - y0, top(y) - THICK) for y in steps]
    sides = {
        "front": (at(x0, y0, 0), along, -back, [(0.0, top(y0) - THICK), (x1 - x0, top(y0) - THICK)]),
        "back": (at(x0, y1, 0), along, back, [(0.0, top(y1) - THICK), (x1 - x0, top(y1) - THICK)]),
        "end_a": (at(x0, y0, 0), back, -along, ends),
        "end_b": (at(x1, y0, 0), back, along, ends),
    }
    for side, (origin, way, face, crest) in sides.items():
        holes = [h for h in house.get("holes", ()) if h[0] == side]
        cut = [(h[1], h[1] + h[2], h[3], h[3] + h[4]) for h in holes if h[5] == BAY or sunk(h, crest, base)]
        for c in pierced(crest, base, cut):
            p = [origin + way * u + UP * z for u, z in c]
            collect(parts, house["walls"], facing(p, face, [(u / METRES, -z / METRES) for u, z in c]))
        lows = [h[3] for h in holes if h[3] > -0.2]
        plinth = min([0.32, *[low - 0.03 for low in lows]])
        if plinth > 0.08 and house.get("plinth", True):
            marks = [-0.03, *[u for h in holes if h[5] == BAY for u in (h[1], h[1] + h[2])], crest[-1][0] + 0.03]
            for u0, u1 in zip(marks[::2], marks[1::2], strict=True):
                for skin, foot, head in (("v_bunder", base, 0.0), ("v_base", 0.0, plinth)):
                    p = [origin + way * u + face * 0.03 + UP * z for u, z in ((u0, foot), (u1, foot), (u1, head), (u0, head))]
                    collect(parts, skin, facing(p, face, [(u / METRES, -z / METRES) for u, z in ((u0, foot), (u1, foot), (u1, head), (u0, head))]))
                lip = [origin + way * u + face * e + UP * plinth for u, e in ((u0, 0.03), (u1, 0.03), (u1, 0.0), (u0, 0.0))]
                collect(parts, "v_base", facing(lip, UP))
        for _, start, wide, low, high, name in holes:
            if name == BAY:
                for skin, part in bay(ground, origin, way, face, start, wide, low, high, house.get("bay", 4.2)).items():
                    collect(parts, skin, part)
                continue
            deepness = RECESS if sunk((side, start, wide, low, high, name), crest, base) else -0.035
            p = origin + way * start - face * deepness + UP * low
            c = [p, p + way * wide, p + way * wide + UP * high, p + UP * high]
            if np.cross(c[1] - c[0], c[2] - c[0]) @ face < 0:
                c = [c[1], c[0], c[3], c[2]]
            collect(parts, name, quad(c, double=False))
            if deepness > 0:
                rim = [origin + way * u + UP * z for u, z in ((start, low), (start + wide, low), (start + wide, low + high), (start, low + high))]
                frame = "steel" if name == "v_glass_alu" else "v_eaves"
                for i in range(4):
                    j = (i + 1) % 4
                    inward = (rim[(i + 2) % 4] + rim[(i + 3) % 4]) / 2 - (rim[i] + rim[j]) / 2
                    collect(parts, frame, facing([rim[i], rim[j], rim[j] - face * deepness, rim[i] - face * deepness], inward, [(0, 0), (1, 0), (1, 0.05), (0, 0.05)]))
            if name.startswith(("v_glass", "v_lattice", "v_door")):
                middle = origin + way * (start + wide / 2) + UP * low + face * 0.02
                for lift in (-0.07, high):
                    collect(parts, "v_eaves", box(middle + UP * lift, way, (wide + 0.14, 0.07, 0.07)))
                for x in (-0.035, wide + 0.035):
                    collect(parts, "v_eaves", box(origin + way * (start + x) + UP * low + face * 0.02, way, (0.07, high, 0.07)))
    if len(rows) == 3:
        crown = np.array([at(-0.03, ridge, top(ridge) - 0.03), at(long + 0.03, ridge, top(ridge) - 0.03)])
        collect(parts, house["roof"], beam(crown, back, 0.3, 0.09))
    if not house.get("flat") and out >= 0.3:
        for y, wall, e in ((0.0, y0, -1), (deep, y1, 1)):
            if e > 0 and len(rows) < 3:
                continue
            level = top(y) - THICK - 0.03
            run = np.array([at(0.02, y, level), at(long - 0.02, y, level)]) + back * e * 0.07
            arc = np.radians([180, 225, 270, 315, 360])
            trough = np.stack([run + back * np.cos(a) * 0.065 + UP * np.sin(a) * 0.065 for a in arc], 1)
            for flip in (False, True):
                collect(parts, "v_wgutter", loft(trough, closed=False, flip=flip))
            x = over + 0.12
            drop = [at(x, y + e * 0.07, level - 0.06), at(x, wall - e * 0.07, level - 0.1 - 0.5 * abs(wall - y)), at(x, wall - e * 0.07, base)]
            if house.get("spout") == "eave":
                drop = [at(x, y + e * 0.07, level - 0.06), at(x, y + e * 0.07, base)]
            collect(parts, "v_wgutter", pipe(np.array(drop), 0.032, 6))
    return parts


def bay(ground, origin, way, face, start, wide, low, high, deep):
    def at(u, z, d):
        return origin + way * u + UP * z - face * d

    spots = np.array([at(start + wide * f, 0.0, deep * g) for f in (0.0, 0.5, 1.0) for g in np.linspace(0.0, 1.0, 6)])
    flat_spots = np.c_[spots[:, 0] + ground.origin[0], ground.origin[1] - spots[:, 2]] - CORNER
    sill = max(low, float(ground.put(flat_spots)[:, 1].max() - origin[1]) + 0.03)
    top, end = low + high, start + wide
    made = {"v_slab": [facing([at(start, sill, -0.02), at(end, sill, -0.02), at(end, sill, deep), at(start, sill, deep)], UP, [(0, 0), (wide / METRES, 0), (wide / METRES, deep / METRES), (0, deep / METRES)])]}
    made["v_eaves"] = [facing([at(start, top, 0.0), at(end, top, 0.0), at(end, top, deep), at(start, top, deep)], -UP, [(0, 0), (wide, 0), (wide, deep), (0, deep)])]
    inside = [facing([at(start, sill, deep), at(end, sill, deep), at(end, top, deep), at(start, top, deep)], face, [(0, 0), (wide / METRES, 0), (wide / METRES, -high / METRES), (0, -high / METRES)])]
    for u, look in ((start, way), (end, -way)):
        inside.append(facing([at(u, sill, 0.0), at(u, sill, deep), at(u, top, deep), at(u, top, 0.0)], look, [(0, 0), (deep / METRES, 0), (deep / METRES, -high / METRES), (0, -high / METRES)]))
    made["v_darkwood"] = inside
    shelf = at(start + 0.28, sill, deep - 0.25)
    made["v_oldwood"] = [box(shelf + UP * z, way, (0.5, 0.04, 0.42)) for z in (0.5, 1.0, 1.5)] + [box(shelf + way * e, way, (0.04, 1.6, 0.42)) for e in (-0.25, 0.25)]
    made["v_crate"] = [box(at(end - 0.35, sill, deep - 0.3), way, (0.52, 0.28, 0.36)), box(at(end - 0.35, sill + 0.28, deep - 0.3), way, (0.52, 0.28, 0.36))]
    made[UNSEEN] = [box(at(start + wide / 2, low - 0.5, 0.1), way, (wide + 0.4, high + 0.5, 0.2))]
    return {k: join(v) for k, v in made.items()}


def sunk(hole, crest, base):
    _, start, wide, low, high, name = hole
    if not name.startswith(("v_glass", "v_lattice", "v_door")):
        return False
    u, z = np.array(crest).T
    roof = np.interp([start, start + wide], u, z).min()
    return start > 0.04 and start + wide < u[-1] - 0.04 and low > base + 0.02 and low + high < roof - 0.04


def pierced(crest, base, holes):
    u, z = np.array(crest, float).T
    marks = sorted({*u, *[e for h in holes for e in h[:2]]})
    made = []
    for a, b in itertools.pairwise(marks):
        if b - a < 1e-6:
            continue
        spans = sorted((h[2], h[3]) for h in holes if h[0] <= a + 1e-6 and h[1] >= b - 1e-6)
        low = base
        for z0, z1 in spans:
            if z0 > low + 1e-6:
                made.append([(a, low), (b, low), (b, z0), (a, z0)])
            low = max(low, z1)
        made.append([(a, low), (b, low), (b, float(np.interp(b, u, z))), (a, float(np.interp(a, u, z)))])
    return made


def draped(points, longest=0.5):
    return dense_edge(np.asarray(points, float), longest)


def wall(ground, name, points, high, thick):
    q = draped(points)
    way = np.gradient(q, axis=0)
    way /= np.hypot(*way.T)[:, None]
    side = np.c_[-way[:, 1], way[:, 0]] * thick / 2
    level = gaussian_filter1d(ground.level(q), 3, mode="nearest")
    tops = level + high
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    rows = []
    for e, z, v in ((side, level - 0.4, high + 0.4), (side, tops, 0.0), (-side, tops, -thick), (-side, level - 0.4, -thick - high - 0.4)):
        rows.append((to_track(np.c_[world(q + e), z], ground.origin), np.c_[s, np.full(len(s), v)] / METRES))
    faces = []
    for (p0, u0), (p1, u1) in itertools.pairwise(rows):
        for k in range(len(q) - 1):
            faces.append(quad([p0[k], p0[k + 1], p1[k + 1], p1[k]], uv=[u0[k], u0[k + 1], u1[k + 1], u1[k]]))
    for k in (0, -1):
        c = [r[0][k] for r in rows]
        faces.append(quad(c, uv=[(0, high / METRES), (0, 0), (thick / METRES, 0), (thick / METRES, high / METRES)]))
    return {name: join(faces)}


def picket(ground, points, low=0.95, high=0.75):
    q = draped(points, 1.0)
    p = ground.put(q)
    posts = [box(f + UP * low, [1, 0, 0], (0.07, high, 0.07)) for f in p[::2]]
    bars = [pipe(p + UP * (low + h), 0.022, 4) for h in (0.12, 0.3, 0.48, 0.66)]
    return {"paint_white": join(posts + bars)}


def panel(ground, name, x, y, degrees, wide, high, low, legs):
    foot, face = ground.put([(x, y)])[0], look(degrees)
    if name in LEVELLED:
        foot[1] = ground.put([next(b[1:3] for b in BOARDS if b[0] == LEVELLED[name])])[0][1]
    right = np.cross(UP, face)
    a, b = foot - right * wide / 2 + face * 0.04, foot + right * wide / 2 + face * 0.04
    c = [a + UP * low, b + UP * low, b + UP * (low + high), a + UP * (low + high)]
    if name.startswith("diamond"):
        middle, half = sum(c) / 4, wide / np.sqrt(2)
        c = [middle - UP * half, middle + right * half, middle + UP * half, middle - right * half]
    front = quad(c, double=False)
    if front[2][0] @ face < 0:
        front = quad([c[k] for k in (1, 0, 3, 2)], double=False)
    back = quad([q - face * 0.03 for q in c])
    frame = "v_newwood" if name == "v_map_wood" else "steel"
    spread = {0: (), 1: (0.0,), 2: (-wide / 2, wide / 2)}[legs]
    size = 0.11 if name == "v_map_wood" else 0.06
    posts = [box(foot + right * k - UP * 0.4, right, (size, low + high + 0.5, size)) for k in spread]
    rails = [box(foot + UP * at, right, (wide + 0.34, 0.1, 0.13)) for at in (low - 0.1, low + high)] if name == "v_map_wood" else []
    parts = {name: [front]}
    for part in [back, *rails]:
        collect(parts, frame, part)
    for part in posts:
        collect(parts, "paint_white" if name.startswith("diamond") else frame, part)
    return {k: join(v) for k, v in parts.items()}


def stop_post(ground, x, y, degrees):
    foot, face = ground.put([(x, y)])[0], look(degrees)
    right = np.cross(UP, face)
    made = {"v_base": tube([foot - UP * 0.08, foot + UP * 0.2, foot + UP * 0.201], [0.39, 0.36, 0.01], 18),
            "steel": join([tube([foot + UP * 0.2, foot + UP * 0.64], [0.045, 0.045], 10), box(foot + UP * 0.62, right, (0.44, 2.2, 0.1))])}
    faces = []
    for way in (face, -face):
        side = np.cross(UP, way)
        a, b = foot - side * 0.2 + way * 0.053 + UP * 0.64, foot + side * 0.2 + way * 0.053 + UP * 0.64
        front = quad([a, b, b + UP * 2.16, a + UP * 2.16], double=False)
        if front[2][0] @ way < 0:
            front = quad([b, a, a + UP * 2.16, b + UP * 2.16], double=False)
        faces.append(front)
    return {**made, "v_buspanel": join(faces)}


def poles(ground):
    made = {}
    tops = {}
    for name, (x, y, degrees, high) in POLES.items():
        foot, arm = ground.put([(x, y)])[0], look(degrees)
        tops[name] = foot + UP * high, arm
        if name in STANDING:
            continue
        collect(made, "concrete", tube([foot - UP, foot + UP * high], [0.17, 0.1], 12, (1.0, 3.0)))
        for drop, wide in ((0.35, 1.7), (0.95, 1.1)):
            collect(made, "steel", box(foot + UP * (high - drop), arm, (wide, 0.08, 0.08)))
        collect(made, "v_tin_dark", tube([foot + arm * 0.42 + UP * (high - 2.3), foot + arm * 0.42 + UP * (high - 2.3), foot + arm * 0.42 + UP * (high - 1.6), foot + arm * 0.42 + UP * (high - 1.6)], [0.01, 0.2, 0.2, 0.01], 12))
        for drop in (2.2, 1.72):
            collect(made, "steel", box(foot + arm * 0.2 + UP * (high - drop), arm, (0.46, 0.05, 0.06)))
        if name in LAMPS:
            spot = world([(x, y)])[0]
            near = int(ground.tree.query(spot)[1])
            over = ground.road.centre[near] - spot
            ahead = ground.road.centre[min(near + 4, len(ground.road.centre) - 1)] - ground.road.centre[max(near - 4, 0)]
            over = over / np.hypot(*over) + ahead / np.hypot(*ahead) * LEAN.get(name, 0.0)
            reach = np.array([over[0], 0.0, -over[1]]) / np.hypot(*over)
            curve = [foot + UP * 5.2, foot + UP * 5.7 + reach * 0.4, foot + UP * 5.9 + reach * 1.2, foot + UP * 5.85 + reach * 1.9]
            collect(made, "steel", pipe(curve, 0.035))
            collect(made, "paint_white", lamp(foot + UP * 5.85 + reach * 1.8, reach))
            collect(made, "lamp_glow", lens(foot + UP * 5.85 + reach * 1.8, reach))
        if name == "shed":
            collect(made, "orange", tube([foot + UP * 0.4, foot + UP * 1.7], [0.18, 0.175], 12))
    t = np.linspace(0, 1, 13)[:, None]
    for a, b in SPANS:
        (p, u), (q, v) = tops[a], tops[b]
        v = v if u @ v > 0 else -v
        for drop, reach in ((0.25, -0.7), (0.25, 0.0), (0.25, 0.7), (0.85, -0.4), (0.85, 0.4), (2.0, 0.1)):
            m, n = p - UP * drop + u * reach, q - UP * drop + v * reach
            sag = 0.016 * np.linalg.norm(n - m)
            collect(made, "wire", pipe(m * (1 - t) + n * t - UP * sag * 4 * t * (1 - t), 0.012, 4))
    corners = outline(HOUSES["toilet"])
    out = (corners[0] - corners[1]) / np.hypot(*(corners[0] - corners[1]))
    for spot in (corners[3] + (corners[0] - corners[3]) * 0.1,):
        foot = ground.put([tuple(spot + out * 0.16)])[0]
        collect(made, "steel", box(foot + UP * 2.34, look(0.0), (0.16, 0.04, 0.16)))
        collect(made, "lamp_warm", box(foot + UP * 2.2, look(0.0), (0.13, 0.14, 0.13)))
    return {k: join(v) for k, v in made.items()}


def shrubs(ground, seed=41, solids=None):
    rng = np.random.default_rng(seed)
    made = {}

    def over_road(points):
        return inside_road(ground.road, np.c_[points[:, 0] + ground.origin[0], ground.origin[1] - points[:, 2]])

    for points, high in HEDGES:
        q = draped(points, 0.9)
        for f in ground.put(q + rng.normal(0, 0.15, q.shape)):
            for name, part in scenery.broadleaf(6.0, rng, 64).items():
                if name != "leaf":
                    continue
                p, uv, n, t = part
                part = (p - [0, 1.5, 0]) * [high / 5.2, high / 4.2, high / 5.2] * rng.uniform(0.85, 1.15), uv, n, t
                part = scenery.clear_cards(scenery.put(part, f, rng.uniform(0, 6.28)), f + UP * 0.6, solids, blocked=over_road)
                if len(part[0]):
                    collect(made, name, part)
    for x, y, high in TREES:
        for name, part in scenery.broadleaf(high, rng, 70).items():
            collect(made, name, scenery.put(part, ground.put([(x, y)])[0], rng.uniform(0, 6.28)))
    for x, y, high, wide in BUSHES:
        foot = ground.put([(x, y)])[0]
        for turn in (0.0, 2.1, 4.2):
            p, uv, n, t = scenery.broadleaf(6.0, rng, 64)["leaf"]
            part = (p - [0, 1.5, 0]) * [wide / 4.6, high / 4.4, wide / 4.6], uv, n, t
            part = scenery.clear_cards(scenery.put(part, foot, turn + rng.uniform(0, 1.0)), foot + UP * 0.6, solids, blocked=over_road)
            if len(part[0]):
                collect(made, "leaf", part)
    return {k: join(v) for k, v in made.items()}


def stream(dem, step=0.5, reach=6.0, cell=0.25):
    path = dense_edge(np.array(BROOK, float), step)
    offsets = np.arange(-reach, reach + cell / 2, cell)

    def frame(line):
        way = gaussian_filter1d(np.gradient(line, axis=0), 4, axis=0, mode="nearest")
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        across = np.c_[-way[:, 1], way[:, 0]]
        spots = world(line[:, None] + across[:, None] * offsets[None, :, None]).reshape(-1, 2)
        return across, dem.sample(spots[:, 0], spots[:, 1]).reshape(len(line), -1)

    across, z = frame(path)
    core = abs(offsets) <= 4.5
    lowest = offsets[core][np.argmin(gaussian_filter1d(z[:, core], 2, axis=1, mode="nearest"), axis=1)]
    middle = gaussian_filter1d(path + across * gaussian_filter1d(lowest, 5, mode="nearest")[:, None], WIND, axis=0, mode="nearest")
    across, z = frame(middle)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(middle, axis=0).T))]
    floor = gaussian_filter1d(z[:, abs(offsets) <= 1.0].min(1), 2, mode="nearest")
    bed = gaussian_filter1d(np.minimum.accumulate(floor + FALL * run) - FALL * run, 3, mode="nearest")
    sides = {}
    for side in (-1, 1):
        column = {round(d / cell): k for k, d in enumerate(offsets * side)}
        land = np.stack([z[:, column[n]] for n in range(round(reach / cell) + 1)], 1)
        shelf = gaussian_filter1d(land[:, round(5.0 / cell) :].max(1), 4, mode="nearest")
        reached = land >= shelf[:, None] - 0.3
        reached[:, : round(2.2 / cell)] = False
        reached[:, round(4.8 / cell)] = True
        top = gaussian_filter1d(np.argmax(reached, axis=1) * cell, 3, mode="nearest")
        crest = gaussian_filter1d(np.array([np.interp(d + 0.25, np.arange(land.shape[1]) * cell, row) for d, row in zip(top, land, strict=True)]), 2, mode="nearest")
        sides[side] = {"top": top, "crest": np.maximum(crest, bed + 0.8)}
    lined = (middle[:, 0] >= LINED) & (sides[-1]["crest"] - bed > 1.5)
    if lined.sum() > 8:
        for name in ("top", "crest"):
            sides[-1][name][lined] = gaussian_filter1d(sides[-1][name][lined], EVEN, mode="nearest")
    return {"middle": middle, "across": across, "run": run, "bed": bed, "sides": sides, "lined": lined}


def lining(d, top, crest):
    return 0.2 + (crest - 0.2) * np.clip((d - 1.7) / np.maximum(top - 1.7, 0.1), 0, 1)


def sloped(points, road=None, spread=(-1.35, 0.84)):
    out = np.array(points, float)
    line, at = ramp_line(step=0.05)
    middle = world(line)
    near = np.flatnonzero((out[:, :2] > middle.min(0) - 2).all(1) & (out[:, :2] < middle.max(0) + 2).all(1))
    d, k = cKDTree(middle).query(out[near, :2], distance_upper_bound=1.5)
    keep = np.isfinite(d) & (k < len(middle) - 1)
    near, k = near[keep], k[keep]
    way = np.gradient(middle, axis=0)[k]
    way /= np.hypot(*way.T)[:, None]
    gap = out[near, :2] - middle[k]
    aside = way[:, 0] * gap[:, 1] - way[:, 1] * gap[:, 0]
    share = ((aside > spread[0]) & (aside < spread[1]) & ((gap * way).sum(1) > -0.03)).astype(float)
    share[(aside < -RAMP_HALF - 0.05) & (at[k] < 1.4)] = 0
    share *= np.clip((at[-1] - at[k]) / 1.0, 0, 1)
    if road is not None:
        away, i = cKDTree(road.centre).query(out[near, :2])
        share *= np.clip((away - road.width[i] / 2 - 0.02) / 0.5, 0, 1)
    out[near, 2] += (np.interp(at[k], *np.array(RAMP_RISE).T) - out[near, 2]) * share
    below = (aside >= spread[1]) & (aside < 1.65) & (at[k] > 1.0)
    out[near[below], 2] = np.minimum(out[near[below], 2], np.interp(at[k[below]], *np.array(RAMP_BELOW).T))
    return out


def footed(points, road):
    out = np.array(points, float)
    start, end, near, far, rise = WALL_FOOT
    away, i = cKDTree(road.centre).query(out[:, :2], distance_upper_bound=6.0)
    k = np.flatnonzero(np.isfinite(away))
    i, away = i[k], away[k]
    local = out[k, :2] - CORNER
    right = ((out[k, :2] - road.centre[i]) * (road.right[i] - road.centre[i])).sum(1) > 0
    beyond = away - road.width[i] / 2
    front = right & (road.s[i] > 3400) & (local[:, 0] > start) & (local[:, 0] < end) & (beyond > near) & (beyond < far)
    out[k[front], 2] = np.minimum(out[k[front], 2], road.heights[i[front], 0] + rise)
    return out


def beside(road, side, start, end, gap, turn=(0.0, 0.0)):
    here = (road.right if side == "right" else road.left) - CORNER
    there = (road.left if side == "right" else road.right) - CORNER
    keep = np.flatnonzero((road.s > 3400) & (here[:, 0] >= start) & (here[:, 0] <= end))
    out = here[keep] - there[keep]
    out /= np.hypot(*out.T)[:, None]
    line = here[keep] + out * gap
    head = [line[0] + out[0] * turn[0]] if turn[0] else []
    tail = [line[-1] + out[-1] * turn[1]] if turn[1] else []
    return np.array([*head, *line, *tail])


def stair_steps(spec, inset=0.0):
    (a, a2), (b, b2) = (np.array(spec[k], float) for k in ("left", "right"))
    f = np.linspace(0, 1, spec["steps"] + 1)[:, None]
    one, two = a + (a2 - a) * f, b + (b2 - b) * f
    out = (two - one) / np.hypot(*(two - one).T)[:, None] * inset
    rows = np.stack([one - out, two + out], 1)
    z = np.linspace(spec["low"], spec["high"], spec["steps"] + 1)
    return [(rows[k], rows[k + 1], z[k], z[k + 1]) for k in range(spec["steps"])]


def stepped(points, under=0.15, spread=0.3):
    out = np.array(points, float)
    for spec in STAIRS.values():
        for near, far, _, high in stair_steps(spec, spread):
            shape = world(np.array([near[0], near[1], far[1], far[0]]))
            close = np.flatnonzero((abs(out[:, :2] - shape.mean(0)) < 5).all(1))
            own = close[inside_polygon(out[close, :2], shape)]
            out[own, 2] = np.minimum(out[own, 2], high - under)
    return out


def from_edge(road, spots, step=0.02):
    s = np.arange(road.s[0], road.s[-1], step)
    lines = [np.c_[np.interp(s, road.s, line[:, 0]), np.interp(s, road.s, line[:, 1])] for line in (road.left, road.right)]
    gap, _ = cKDTree(np.vstack(lines)).query(spots)
    return np.maximum(gap - step, 0.0)


def smoothed(points, dem, road=None, far=1.7, ease=0.7, run=0.6):
    out = np.array(points, float)
    a, b = np.array(ALLEY)
    long = np.hypot(*(b - a))
    way = (b - a) / long
    side = np.array([way[1], -way[0]])
    at = np.arange(-1.0, long + 1.01, 0.25)
    lane = [dem.sample(*world(a + way * at[:, None] + side * e).T) for e in (0.5, 0.8, 1.1)]
    level = gaussian_filter1d(np.mean(lane, 0), 4, mode="nearest")
    gap = out[:, :2] - world(a)
    ahead, aside = gap @ way, gap @ side
    share = np.clip((ahead + 0.2) / run, 0, 1) * np.clip((long + ease - ahead) / ease, 0, 1)
    share *= np.clip((far + ease - aside) / ease, 0, 1) * (aside > np.interp(ahead, *np.array((*ALLEY_NEAR, (long, -0.6))).T) - 0.1)
    near = np.flatnonzero(share > 0)
    if road is not None and len(near):
        share[near] *= np.clip(from_edge(road, out[near, :2]) / run, 0, 1)
    out[near, 2] += (np.interp(ahead[near], at, level) - out[near, 2]) * share[near]
    return out


def tidied(points, dem, road):
    if road is None or road.s[-1] < 3400:
        return points if road is None else footed(cleared(points, COBBLE, dem, road), road)
    out = footed(cleared(points, COBBLE, dem, road), road)
    for row, turn in ((HEDGE_WEST, (0.0, 2.4)), (HEDGE_BANK, (2.4, 0.0)), (EAST, (7.0, 2.2)), (EAST_END, (2.2, 0.0))):
        out = cleared(out, beside(road, *row, turn=turn), dem, road, front=0.95, behind=0.8)
    return smoothed(stepped(out), dem, road)


def cleared(points, line, dem, road, front=0.6, behind=0.95, ahead=0.9, rise=0.05):
    out = np.array(points, float)
    q = world(dense_edge(np.array(line, float), 0.1))
    q = q[np.r_[True, np.hypot(*np.diff(q, axis=0).T) > 1e-6]]
    way = np.gradient(q, axis=0)
    way /= np.hypot(*way.T)[:, None]
    back = np.c_[way[:, 1], -way[:, 0]]
    level = gaussian_filter1d(dem.sample(*(q - back * ahead).T), 5, mode="nearest") + rise
    d, k = cKDTree(q).query(out[:, :2], distance_upper_bound=1.0)
    near = np.flatnonzero(np.isfinite(d))
    k = k[near]
    beyond = ((out[near, :2] - q[k]) * back[k]).sum(1)
    away, i = cKDTree(road.centre).query(out[near, :2])
    own = (beyond > -front) & (beyond < behind) & (away > road.width[i] / 2 + 0.1)
    out[near[own], 2] = np.minimum(out[near[own], 2], level[k[own]])
    return out


def channelled(dem, points, road=None, reach=5.6):
    out = sloped(tidied(points, dem, road), road)
    found = stream(dem)
    middle = world(found["middle"])
    low, high = middle.min(0) - reach, middle.max(0) + reach
    near = np.flatnonzero((out[:, :2] > low).all(1) & (out[:, :2] < high).all(1))
    d, k = cKDTree(middle).query(out[near, :2], distance_upper_bound=reach)
    near, d, k = near[np.isfinite(d)], d[np.isfinite(d)], k[np.isfinite(d)]
    inner = (k > 0) & (k < len(middle) - 1)
    near, d, k = near[inner], d[inner], k[inner]
    side = np.where(((out[near, :2] - middle[k]) * found["across"][k]).sum(1) > 0, 1, -1)
    bed = found["bed"][k]
    top, crest = (np.where(side > 0, found["sides"][1][name][k], found["sides"][-1][name][k]) for name in ("top", "crest"))
    wild = bed - 0.35 + 1.5 * np.maximum(d - 1.9, 0)
    built = bed + lining(d - 0.6, top, crest - bed) - 0.2
    built[d <= 1.5] = bed[d <= 1.5] - 0.35
    built[d > top + 0.3] = np.where(d > top + 1.3, np.inf, crest - 0.02)[d > top + 0.3]
    cut = np.minimum(out[near, 2], np.where((side < 0) & found["lined"][k], built, wild))
    if road is not None:
        gap, at = cKDTree(road.centre).query(out[near, :2])
        cut = np.where(gap < road.width[at] / 2 + 0.9, out[near, 2], cut)
    out[near, 2] = cut
    return out


def ribbon(found, ground, reach_out, lift, tile):
    spots = found["middle"][:, None] + found["across"][:, None] * reach_out[..., None]
    p = to_track(np.c_[world(spots.reshape(-1, 2)), lift.ravel()], ground.origin)
    uv = np.stack([np.repeat(found["run"][:, None], reach_out.shape[1], 1), reach_out], -1).reshape(-1, 2) / tile
    i = np.arange(len(p)).reshape(reach_out.shape)
    t = np.concatenate([np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()]])
    if np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])[1] < 0:
        t = t[:, ::-1]
    return p, uv, np.tile(UP, (len(p), 1)), t


def brook(ground):
    found = stream(getattr(ground.dem, "raw", None) or ground.dem)
    bed, run = found["bed"], found["run"]
    ones = np.ones(len(bed))
    edge = [0.8 + 0.18 * np.sin(run / 2.3 + phase) for phase in (0.0, 1.9)]
    reach_out = np.stack([-2.75 * ones, -2.7 * ones, -1.4 * ones, -edge[0], -0.3 * ones, 0.3 * ones, edge[1], 1.4 * ones, 2.7 * ones, 2.75 * ones], 1)
    rise = np.array([-0.3, 0.36, 0.28, 0.0, 0.0, 0.0, 0.0, 0.28, 0.36, -0.3])
    made = {"streambed": ribbon(found, ground, reach_out, bed[:, None] + rise[None], 1.6)}
    made["streamwater"] = ribbon(found, ground, np.stack([-1.3 * ones, 0 * ones, 1.3 * ones], 1), np.repeat(bed[:, None] + DEPTH, 3, 1), 1.2)
    lined = np.flatnonzero(found["lined"])
    if len(lined) > 1:
        part = {k: (v[lined] if isinstance(v, np.ndarray) else v) for k, v in found.items()}
        top, crest = found["sides"][-1]["top"][lined], found["sides"][-1]["crest"][lined] - bed[lined]
        columns = np.linspace(0, 1, 5)
        d = 1.7 + (top - 1.7)[:, None] * columns[None]
        face = ribbon(part, ground, -d, bed[lined, None] + lining(d, top[:, None], crest[:, None]), 3.0)
        slope = np.hypot(top - 1.7, crest - 0.2)
        face[1][:, 1] = (slope[:, None] * columns[None]).ravel() / 3.0
        made["v_kenchi_moss"] = face
        level = bed[lined] + crest

        def edge(out, z):
            return to_track(np.c_[world(part["middle"] - part["across"] * out[:, None]), z], ground.origin)

        made["concrete"] = loft(np.stack([edge(top - 0.05, level - 0.3), edge(top - 0.05, level + 0.12), edge(top + 0.3, level + 0.12), edge(top + 0.3, level - 1.2)], 1))
        back = part["middle"] - part["across"] * (top + 2.6)[:, None]
        paved = np.zeros(len(lined), bool)
        for look, shape in YARDS:
            if look == "v_slab":
                paved |= inside_polygon(back, np.array(shape, float))
        strips = []
        for run in np.split(np.flatnonzero(paved), np.flatnonzero(np.diff(np.flatnonzero(paved)) > 1) + 1):
            if len(run) < 2:
                continue
            piece = {k: (v[run] if isinstance(v, np.ndarray) else v) for k, v in part.items()}
            out = top[run, None] + np.array([0.3, 0.9, 1.6, 2.3])[None]
            spots = piece["middle"][:, None] - piece["across"][:, None] * out[..., None]
            lift = ground.put(spots.reshape(-1, 2))[:, 1].reshape(out.shape) + 0.03
            lift[:, 0] = level[run] + 0.02
            slope = lift[:, :1] + (lift[:, -1:] - lift[:, :1]) * (out - out[:, :1]) / (out[:, -1:] - out[:, :1])
            lift[:, 1:-1] = np.maximum(lift, slope)[:, 1:-1]
            p, _, n, t = ribbon(piece, ground, -out, lift, 1.0)
            strips.append((p, p[:, [0, 2]] / 2.6, n, t))
        if strips:
            made[APRON] = join(strips)
    return made


def footbridge(ground, a, b):
    p = ground.put([a, b])
    level = p[:, 1].max() + 0.05
    p[:, 1] = level
    way = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    side = np.cross(way, UP)
    reach = np.linalg.norm(p[1] - p[0])
    middle = p.mean(0)
    parts = [box(middle - UP * 0.2, way, (reach, 0.2, 1.3))]
    for e in (-0.6, 0.6):
        parts += [pipe(np.linspace(p[0], p[1], 5) + side * e + UP * h, 0.03, 5) for h in (0.5, 0.95)]
        parts += [box(p[0] + way * k + side * e, way, (0.06, 0.95, 0.06)) for k in np.linspace(0.1, reach - 0.1, 5)]
    return {"v_red": join(parts)}


def sign_on(ground, name, house, start, wide, low, high, gap):
    shape = outline(HOUSES[house])
    long = np.hypot(*(shape[1] - shape[0]))
    along, back = flat((shape[1] - shape[0]) / long), flat((shape[3] - shape[0]) / HOUSES[house]["deep"])
    middle = (shape[0] + shape[1]) / 2 - (shape[3] - shape[0]) / HOUSES[house]["deep"] * 0.4
    corner = ground.put(middle[None])[0] - along * long / 2 + back * (0.4 - gap)
    a, b = corner + along * start + UP * low, corner + along * (start + wide) + UP * low
    front = quad([a, b, b + UP * high, a + UP * high], double=False)
    if front[2][0] @ -back < 0:
        front = quad([b, a, a + UP * high, b + UP * high], double=False)
    rear = quad([p + back * 0.04 for p in (a, b, b + UP * high, a + UP * high)])
    made = {name: front, "v_sheet": rear}
    eave = floor(ground, HOUSES[house])[0] + float(roof_height(HOUSES[house], 0.0))
    if low + corner[1] > eave:
        made["steel"] = join([box(p * [1, 0, 1] + UP * (eave - 0.25) + back * 0.08, along, (0.05, low + corner[1] - eave + 0.25 + high * 0.8, 0.05)) for p in (a + along * wide * 0.12, b - along * wide * 0.12)])
    elif gap > 0.5:
        made["steel"] = join([box(p + UP * (high - 0.03) + back * 0.025, along, (0.02, 0.2, 0.02)) for p in (a + along * 0.1, b - along * 0.1)] + [box((a + b) / 2 + UP * (high - 0.02) + back * 0.025, along, (wide + 0.1, 0.03, 0.03))])
    return made


def bend(start, ahead, turn, radius, steps=8):
    a = np.linspace(0, np.pi / 2, steps + 1)[1:]
    return [start + ahead * radius * np.sin(k) + turn * radius * (1 - np.cos(k)) for k in a]


def ducting(path, out, wide, deep, corner=0.06, steps=3, tile=1.0, swell=None):
    path = np.asarray(path, float)
    way = np.gradient(path, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.cross(out, way)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    ring, lean = [], []
    for k, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for a in np.linspace(0, np.pi / 2, steps + 1) + k * np.pi / 2:
            ring.append((x * (wide / 2 - corner) + corner * np.cos(a), y * (deep / 2 - corner) + corner * np.sin(a)))
            lean.append((np.cos(a), np.sin(a)))
    ring, lean = np.array(ring + ring[:1]), np.array(lean + lean[:1])
    p = path[:, None] + side[:, None] * ring[None, :, :1] + out * ring[None, :, 1:]
    n = side[:, None] * lean[None, :, :1] + out * lean[None, :, 1:]
    if swell is not None:
        p = p + n * np.asarray(swell, float)[:, None, None]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    around = np.r_[0, np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]
    uv = np.stack(np.broadcast_arrays(around[None] / tile, along[:, None] / tile), -1)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    q = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    t = np.concatenate([np.c_[q[0], q[1], q[2]], np.c_[q[0], q[2], q[3]]])
    flat_p, flat_n = p.reshape(-1, 3), n.reshape(-1, 3)
    face = np.cross(flat_p[t[:, 1]] - flat_p[t[:, 0]], flat_p[t[:, 2]] - flat_p[t[:, 0]])
    if (face * flat_n[t[:, 0]]).sum() < 0:
        t = t[:, ::-1]
    return flat_p, uv.reshape(-1, 2), flat_n, t


def duct(ground):
    house = HOUSES["kitchen"]
    shape = outline(house)
    long = np.hypot(*(shape[1] - shape[0]))
    along, out = flat((shape[1] - shape[0]) / long), -flat((shape[3] - shape[0]) / house["deep"])
    base = ground.put(shape[:1])[0]
    base[1] = floor(ground, house)[0]
    wide, deep, radius, reach = 0.4, 0.38, 0.3, house.get("out", 0.0) + 0.02
    axis = base + along * DUCT_AT + out * (reach + deep / 2)
    path = [axis - along * 0.85 + UP * DUCT_LOW, axis - along * radius + UP * DUCT_LOW]
    path += bend(path[-1], along, UP, radius)
    path += [axis + UP * h for h in np.linspace(DUCT_LOW + radius + 0.3, DUCT_HIGH - radius, 6)]
    path += bend(path[-1], UP, -along, radius)
    path.append(path[-1] - along * 0.14)
    joints = [axis - along * radius + UP * DUCT_LOW, axis + UP * (DUCT_LOW + radius), axis - along * radius + UP * DUCT_HIGH]
    joints += [axis + UP * h for h in np.linspace(DUCT_LOW + radius, DUCT_HIGH - radius, 4)[1:]]
    turns = (along, UP, along, UP, UP, UP)
    flange = [ducting([j - w * 0.03, j - w * 0.02, j + w * 0.02, j + w * 0.03], out, wide, deep, swell=(0.0, 0.025, 0.025, 0.0)) for j, w in zip(joints, turns, strict=True)]
    hood = box(axis - along * 1.05 + UP * (DUCT_LOW - 0.25) - out * (reach + deep / 2) + out * (reach + deep + 0.05) / 2, along, (0.75, 0.5, reach + deep + 0.05))
    end = path[-1]
    mouth = facing([end + UP * y * (wide / 2 - 0.02) + out * x * (deep / 2 - 0.02) - along * 0.002 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], -along)
    return {"v_duct": join([ducting(path, out, wide, deep), hood, *flange]), "v_hole": mouth}


def soup(groups, others=()):
    parts = [part for group in groups for name, part in group.items() if name not in SOFT and len(part[0])] + [part for part in others if len(part[0])]
    if not parts:
        return None
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return Soup(np.concatenate([p[0] for p in parts]), np.concatenate([np.asarray(p[3]) + b for p, b in zip(parts, base, strict=True)]))


def lids(ground, spots=((1.15, 0.1, 0.11), (1.3, -0.56, 0.17)), count=24):
    turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    made = []
    for start, aside, size in spots:
        middle = ramp_line(aside, start, start + 0.01)[0][0]
        p = ground.put(np.r_[[middle], middle + ring * size], 0.012)
        k = np.arange(count)
        t = np.c_[np.zeros(count, int), 1 + k, 1 + (k + 1) % count]
        made.append((p, np.r_[[[0.5, 0.5]], 0.5 + ring * 0.5], np.tile(UP, (count + 1, 1)), t))
    return {"manhole": join(made)}


def gather(road, dem, origin=ORIGIN, others=None):
    g = Ground(road, dem, origin)
    made = [{k: join(v) for k, v in building(g, h).items()} for h in HOUSES.values()]
    made += [wall(g, *row) for row in STONES]
    made += [picket(g, row) for row in FENCES]
    solids = None if others is None else soup(made, others)
    made += [poles(g), shrubs(g, solids=solids), duct(g), stop_post(g, 112.79, 79.77, 29.2), brook(g), lids(g)]
    made += [panel(g, *row) for row in BOARDS]
    made += [bridges.footbridge(g, *row) for row in BRIDGES]
    made += [props.bench(g, 109.6, 78.5, -60.0, 1.7, "paint_white", board="v_bench_teal"), props.bench(g, 111.48, 79.55, -60.0, 1.9, "steel")]
    made += [props.machine(g, 85.3, 54.3, -66.0, "red"), props.machine(g, 86.3, 54.75, -66.0, "red", seed=1), props.machine(g, 87.56, 55.33, -66.0, "white", wide=1.16, seed=2), props.recycle(g, 83.92, 53.75, -65.4), props.recycle(g, 84.42, 53.98, -65.4)]
    made += [
        sign_on(g, "v_sign_shop", "kitchen", 0.2, 4.3, 3.35, 1.25, 0.05), sign_on(g, "v_sign_inn", "inn", 0.4, 4.86, 2.38, 0.84, -0.4),
        sign_on(g, "v_noren_shop", "shop floor", 5.0, 3.7, 1.95, 0.9, 0.9), sign_on(g, "v_noren_soba", "shop floor", 1.2, 3.7, 1.95, 0.9, 0.9),
    ]
    for house in ("canopy", "shelter", "inn lean-to"):
        shape, deep = outline(HOUSES[house]), HOUSES[house]["deep"]
        back = (shape[3] - shape[0]) / deep
        way = (shape[1] - shape[0]) / np.hypot(*(shape[1] - shape[0]))
        spots = [shape[0] + way * 0.2 + back * 0.3, shape[1] - way * 0.2 + back * 0.3, shape[2] - way * 0.2 - back * 0.3, shape[3] + way * 0.2 - back * 0.3]
        low = HOUSES[house]["high"][0]
        made.append({"v_newwood" if house == "canopy" else "v_oldwood_up": join([box(p - UP * 0.3, [1, 0, 0], (0.13, low + 0.25, 0.13)) for p in g.put(spots)])})
    parts = {}
    for group in made:
        for name, part in group.items():
            collect(parts, name, part)
    return parts
