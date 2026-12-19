import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import scenery
from .grid import ORIGIN
from .landmarks import box, quad
from .mesh import dense_edge, inside_polygon, inside_road, to_track
from .road import resample, smooth_line
from .scenery import join, tube
from .street import lamp, pipe

CORNER = np.array([-58400.0, -37200.0])
UP = np.array([0.0, 1.0, 0.0])
METRES = 2.0
THICK = 0.12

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
LINES = (
    (0.13, tuple(p for p in LEFT_EDGE if 69 < p[0] < 97), 0.22),
    (0.13, tuple(p for p in RIGHT_EDGE if p[0] > 80), -0.22),
    (0.13, tuple(p for p in LEFT_EDGE if p[0] > 130), 0.22),
)
DASHES = (((98.6, 60.4), (101.0, 62.1)), ((106.8, 66.3), (109.2, 68.1)), ((114.9, 72.1), (117.1, 73.8)))
YARDS = (
    ("v_gravel", ((96.6, 57.4), (95.5, 60.2), (95.4, 68.2), (98.5, 73.0), (103.5, 76.2), (106.9, 76.7), (110.5, 73.2), (110.6, 67.0))),
    ("v_asphalt", ((110.6, 67.0), (110.5, 73.2), (106.9, 76.7), (114.9, 81.4), (112.8, 90.0), (117.0, 91.0), (117.0, 85.6), (120.3, 80.4), (126.0, 84.3), (123.4, 89.0), (134.5, 98.5), (139.6, 94.6), (133.2, 87.0), (122.0, 76.4))),
    ("v_asphalt", ((70.4, 51.2), (68.9, 45.8), (66.0, 41.2), (64.2, 37.8), (66.6, 36.4), (72.2, 41.0), (78.5, 45.3), (81.0, 47.6))),
    ("v_slab", ((69.6, 55.0), (71.4, 56.8), (73.9, 55.0), (78.4, 53.2), (87.6, 57.8), (90.2, 58.6), (94.8, 60.6), (96.4, 58.3), (90.5, 54.6), (79.0, 50.0), (73.0, 52.0))),
    ("v_slab", ((98.8, 54.4), (102.4, 55.6), (107.0, 58.3), (111.6, 61.6), (116.1, 64.3), (119.0, 65.8), (118.8, 69.2), (110.0, 63.1), (101.5, 57.6))),
    ("v_slab", ((102.0, 56.6), (106.2, 59.2), (108.5, 55.3), (104.3, 52.6))),
    ("v_slab", ((33.0, 63.0), (33.4, 64.2), (36.8, 66.2), (38.4, 63.4), (43.8, 65.0), (45.0, 62.3), (40.0, 62.9))),
)
PLAZA_SPOTS = ((105.7, 67.6, 327.36), (102.2, 70.3, 327.45), (111.4, 71.6, 327.16), (107.6, 74.2, 327.16))
PLAZA_EXIT = (97.5, 58.0)
HOUSES = {
    "gatehouse": {"a": (21.0, 60.0), "b": (10.8, 63.3), "deep": 5.6, "high": (3.9, 4.7), "walls": "v_black", "roof": "v_kawara_grey"},
    "long wall": {"a": (37.6, 59.5), "b": (21.8, 60.1), "deep": 3.0, "high": (3.8, 4.35), "ridge": 0.4, "out": 0.45, "walls": "v_black", "roof": "v_kawara_grey"},
    "farm": {"a": (31.2, 37.0), "b": (31.2, 55.2), "deep": 12.0, "high": (4.6, 8.0), "walls": "v_whitewall", "roof": "v_tin_grey",
             "holes": (("end_b", 1.5, 2.6, 3.0, 1.2, "v_glass_alu"), ("end_b", 7.0, 2.6, 3.0, 1.2, "v_glass_alu"))},
    "farm wing": {"a": (34.6, 48.7), "b": (34.6, 54.3), "deep": 4.3, "high": (3.3, 4.6), "ridge": 1.0, "walls": "v_whitewall", "roof": "v_tin_white"},
    "white": {"a": (47.0, 53.6), "b": (39.4, 44.8), "deep": 9.3, "high": (5.5, 8.1), "walls": "v_whitewall", "roof": "v_kawara_grey",
              "holes": (("end_a", 1.2, 2.4, 3.4, 1.2, "v_glass_alu"), ("end_a", 5.2, 2.4, 3.4, 1.2, "v_glass_alu"), ("front", 1.5, 2.6, 3.4, 1.2, "v_glass_alu"), ("front", 6.0, 2.6, 3.4, 1.2, "v_glass_alu"))},
    "white north": {"a": (55.6, 51.3), "b": (48.3, 57.2), "deep": 4.2, "high": (2.5, 4.4), "ridge": 1.0, "walls": "v_whitewall", "roof": "v_tin_pink",
                    "holes": (("front", 1.0, 3.2, 0.3, 1.8, "v_glass_alu"), ("front", 5.2, 2.2, 0.8, 1.2, "v_glass_alu"))},
    "white west": {"a": (45.6, 56.3), "b": (40.6, 50.2), "deep": 3.0, "high": (3.0, 3.9), "ridge": 1.0, "walls": "v_whitewall", "roof": "v_tin_pink"},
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
    "store awning": {"a": (64.4, 37.7), "b": (68.9, 42.9), "deep": 1.7, "high": (2.35, 2.75), "ridge": 1.0, "walls": None, "roof": "v_tin_red"},
    "store link": {"a": (67.2, 43.9), "b": (69.2, 46.3), "deep": 3.6, "high": (2.9, 3.4), "ridge": 1.0, "walls": "v_oldwood_up", "roof": "v_tin_red"},
    "lane house": {"a": (57.8, 31.5), "b": (60.9, 36.4), "deep": 4.2, "high": (3.2, 4.0), "walls": "v_oldwood", "roof": "v_tin_grey"},
    "lane house 2": {"a": (57.5, 22.5), "b": (60.3, 30.0), "deep": 6.0, "high": (3.2, 4.2), "walls": "v_oldwood_up", "roof": "v_tin_grey"},
    "lane shed": {"a": (71.4, 38.0), "b": (65.9, 35.8), "deep": 4.4, "high": (4.6, 5.9), "walls": "v_stucco", "roof": "v_kawara_grey", "holes": (("front", 1.0, 2.0, 2.6, 1.0, "v_glass_wood"),)},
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
               "holes": (("end_a", 0.15, 3.0, -0.2, 2.3, "v_hole"), ("front", 0.15, 5.2, 0.25, 1.85, "v_glass_low"), ("front", 5.5, 2.4, 0.1, 2.0, "v_oldwood_up"))},
    "garage pent": {"a": (95.9, 60.1), "b": (92.0, 68.1), "deep": 1.0, "high": (2.25, 2.45), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"},
    "garage door pent": {"a": (90.4, 57.2), "b": (95.6, 59.6), "deep": 0.8, "high": (2.25, 2.5), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"},
    "south": {"a": (99.7, 53.0), "b": (90.2, 46.3), "deep": 7.9, "high": (5.7, 7.8), "walls": "v_stucco", "roof": "v_kawara_grey",
              "holes": (("front", 1.0, 3.2, 3.5, 1.4, "v_glass_wood"), ("front", 6.0, 3.2, 3.5, 1.4, "v_glass_wood"), ("front", 1.2, 4.0, 0.4, 1.9, "v_glass_wood"))},
    "south pent": {"a": (100.6, 53.9), "b": (89.6, 46.1), "deep": 1.9, "high": (2.7, 3.3), "ridge": 1.0, "walls": None, "roof": "v_kawara_grey"},
    "south side": {"a": (103.9, 47.8), "b": (100.4, 53.4), "deep": 1.6, "high": (3.2, 3.6), "ridge": 1.0, "walls": None, "roof": "v_tin_red"},
    "south wing": {"a": (107.5, 44.5), "b": (103.8, 48.5), "deep": 4.6, "high": (3.1, 4.0), "walls": "v_stucco", "roof": "v_tin_red"},
    "blue": {"a": (87.6, 43.2), "b": (78.3, 36.9), "deep": 10.0, "high": (5.5, 8.3), "walls": "v_whitewall", "roof": "v_tin_blue",
             "holes": (("front", 1.0, 3.0, 3.4, 1.4, "v_glass_alu"), ("front", 6.0, 3.0, 3.4, 1.4, "v_glass_alu"), ("front", 1.5, 3.4, 0.4, 1.9, "v_glass_alu"))},
    "blue wing": {"a": (97.8, 35.5), "b": (90.8, 44.3), "deep": 3.2, "high": (2.8, 3.6), "ridge": 1.0, "walls": "v_whitewall", "roof": "v_tin_navy"},
    "shelter": {"a": (106.2, 59.1), "b": (101.9, 56.4), "deep": 4.9, "high": (2.55, 3.15), "ridge": 0.62, "walls": None, "roof": "v_tin_peach"},
    "inn": {"a": (110.9, 62.4), "b": (106.3, 59.1), "deep": 5.2, "high": (5.15, 6.1), "out": 0.5, "walls": "v_stucco", "roof": "v_tin_white",
            "holes": (("front", 0.2, 4.3, 3.3, 1.45, "v_glass_wood"), ("end_b", 0.1, 3.8, 3.3, 1.45, "v_glass_wood"), ("front", 0.15, 5.3, 0.1, 2.0, "v_innply"), ("end_b", 0.1, 4.0, 0.1, 2.3, "v_ply"))},
    "inn awning": {"a": (110.8, 62.5), "b": (106.2, 59.2), "deep": 0.8, "high": (2.2, 2.4), "ridge": 1.0, "walls": None, "roof": "v_awning"},
    "inn east": {"a": (115.4, 65.3), "b": (111.1, 62.5), "deep": 5.2, "high": (4.05, 5.15), "ridge": 0.55, "out": 0.4, "walls": "v_oldwood_up", "roof": "v_tin_pink",
                 "holes": (("front", 0.1, 4.1, 2.5, 0.95, "v_glass_wood"), ("front", 0.2, 2.4, 0.35, 1.7, "v_glass_low"), ("front", 2.9, 1.2, 0.1, 2.0, "v_darkwood"))},
    "inn low": {"a": (118.2, 66.6), "b": (115.5, 65.2), "deep": 4.6, "high": (3.3, 3.7), "out": 0.2, "walls": "v_oldwood", "roof": "v_tin_pink",
                "holes": (("end_a", 0.5, 2.2, 0.6, 1.6, "v_glass_low"), ("front", 0.42, 0.42, 1.3, 0.62, "v_child"), ("front", 1.0, 1.25, 0.35, 1.45, "v_glass_low"))},
    "inn lean-to": {"a": (120.2, 63.2), "b": (118.3, 66.7), "deep": 1.9, "high": (2.7, 3.2), "ridge": 1.0, "walls": None, "roof": "v_tin_brown"},
    "shed": {"a": (114.8, 57.4), "b": (110.6, 54.3), "deep": 4.4, "high": (3.1, 3.3), "walls": "v_oldwood_up", "roof": "v_tin_blue"},
    "pink": {"a": (128.5, 57.5), "b": (119.3, 51.3), "deep": 7.0, "high": (3.0, 4.35), "walls": "v_stucco", "roof": "v_tin_pink",
             "holes": (("front", 1.0, 3.4, 0.4, 1.9, "v_glass_alu"), ("front", 6.0, 2.8, 0.4, 1.9, "v_glass_alu"))},
    "toilet": {"a": (114.8, 81.4), "b": (112.9, 84.8), "deep": 9.0, "high": (2.45, 3.95), "out": 1.15, "over": 0.45, "walls": "v_cabin", "roof": "v_tin_dark",
               "holes": (("end_a", 0.0, 6.7, -0.5, 1.75, "v_base"), ("end_a", 0.35, 1.45, 2.3, 0.28, "v_hole"), ("end_a", 2.0, 1.6, 2.3, 0.28, "v_hole"), ("back", 0.5, 0.9, 0.0, 2.0, "v_newwood"), ("front", 0.5, 0.9, 0.0, 2.0, "v_newwood"))},
    "ports": {"a": (126.0, 84.3), "b": (122.9, 89.0), "deep": 6.8, "high": (2.75, 3.75), "out": 0.35, "walls": "v_portwood", "roof": "v_tin_dark",
              "holes": (("end_a", 0.15, 2.85, -0.1, 2.35, "v_shutter_cream"), ("end_a", 3.08, 2.85, -0.1, 2.35, "v_shutter_cream"), ("front", 0.35, 1.0, 1.55, 0.52, "v_paid"), ("front", 2.0, 0.85, 1.15, 0.68, "v_poster"), ("front", 4.0, 0.78, 0.0, 1.95, "v_tin_brown"),
                        ("back", 0.1, 1.0, -0.1, 2.3, "v_shutter_cream"), ("back", 1.35, 0.5, 1.15, 0.65, "v_poster"))},
    "lane end": {"a": (133.0, 81.0), "b": (127.4, 75.8), "deep": 5.2, "high": (3.3, 3.8), "walls": "v_darkwood", "roof": "v_kawara_grey", "holes": (("front", 1.0, 3.0, 0.5, 1.6, "v_glass_wood"),)},
    "lane end tall": {"a": (139.5, 80.4), "b": (134.4, 75.6), "deep": 6.0, "high": (5.1, 6.9), "walls": "v_stucco", "roof": "v_kawara_grey", "holes": (("front", 1.0, 3.0, 3.3, 1.3, "v_glass_wood"),)},
    "sky": {"a": (74.6, 70.6), "b": (84.7, 70.6), "deep": 6.5, "high": (2.7, 3.35), "walls": "v_whitewall", "roof": "v_tin_sky", "holes": (("front", 1.0, 2.4, 0.6, 1.5, "v_glass_alu"), ("front", 5.0, 2.4, 0.6, 1.5, "v_glass_alu"))},
}
STONES = (
    ("v_stone", ((41.2, 57.9), (41.0, 58.9), (37.6, 59.25)), 1.5, 0.4),
    ("v_stone", ((72.2, 40.6), (78.6, 45.2)), 0.75, 0.4),
    ("v_base", ((66.4, 35.6), (72.0, 40.2)), 1.1, 0.16),
    ("v_stone", ((123.6, 71.7), (127.6, 75.2), (133.6, 80.6), (139.0, 85.6)), 0.95, 0.4),
    ("v_stone", ((88.3, 56.5), (89.0, 56.0), (90.3, 56.6)), 0.4, 0.5),
)
FENCES = (((123.7, 71.6), (127.7, 75.1), (133.7, 80.5), (139.1, 85.5)),)
HEDGES = (
    (((38.2, 58.4), (40.8, 57.9)), 2.6), (((46.0, 57.2), (52.0, 56.2), (59.0, 54.6)), 2.0), (((61.5, 53.6), (65.5, 52.2)), 2.8),
    (((54.5, 61.8), (60.5, 62.3)), 1.5), (((63.0, 60.3), (66.5, 58.8)), 2.6), (((79.5, 44.6), (84.0, 46.3), (89.5, 48.4), (97.0, 52.6)), 1.9),
    (((95.8, 64.4), (96.0, 68.8), (99.0, 73.6), (104.0, 77.0)), 1.5), (((120.2, 66.0), (123.2, 69.2)), 2.4), (((125.2, 71.8), (128.6, 74.6)), 2.0),
)
TREES = ((97.0, 72.2, 8.5), (67.8, 62.6, 8.0), (63.5, 51.6, 6.0), (91.8, 74.5, 10.0))
BRIDGES = (((79.3, 61.0), (76.6, 66.2)), ((85.6, 63.9), (83.0, 70.4)))
POLES = {
    "bridge": (4.7, 71.4, 0.0, 8.0), "shed": (43.7, 63.2, 200.0, 9.5), "corner": (71.2, 55.0, -50.0, 9.5), "lane": (62.6, 36.2, 0.0, 9.0),
    "inn": (101.1, 56.4, 120.0, 9.5), "stone": (121.9, 70.3, 135.0, 9.5), "end": (138.1, 85.2, 135.0, 9.0),
}
SPANS = (("bridge", "shed"), ("shed", "corner"), ("corner", "lane"), ("corner", "inn"), ("inn", "stone"), ("stone", "end"))
LAMPS = ("shed", "stone")
STANDING = ("bridge",)
BOARDS = (
    ("v_guide", 90.0, 55.9, -30.0, 1.25, 1.25, 2.3, 1), ("v_warning", 96.3, 60.3, -30.0, 0.5, 1.75, 0.35, 1), ("v_map_black", 95.9, 62.6, -32.0, 1.25, 1.1, 0.95, 2),
    ("v_map_wood", 95.4, 64.6, -32.0, 1.65, 1.2, 0.95, 2), ("v_nopark", 96.4, 69.6, -42.0, 1.75, 0.95, 1.0, 2), ("v_soba_tall", 90.9, 56.8, -62.0, 0.75, 1.5, 0.35, 0),
    ("v_busback", 102.9, 77.0, -55.0, 0.8, 1.7, 0.5, 2),
    ("v_wc", 113.3, 79.95, -60.0, 0.34, 0.22, 1.65, 0), ("diamond_right", 121.3, 70.2, 135.0, 0.55, 0.55, 2.2, 0),
)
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
    for shape in [world(outline(h)) for h in HOUSES.values()] + [world(p) for _, p in YARDS]:
        hit |= inside_polygon(spots, shape)
        if margin:
            hit |= cKDTree(dense_edge(np.vstack([shape, shape[:1]]))).query(spots)[0] < margin
    for a, b in SPANS:
        line = dense_edge(world([POLES[a][:2], POLES[b][:2]]))
        hit |= cKDTree(line).query(spots)[0] < 1.6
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


def building(ground, house):
    shape = outline(house)
    a, b, _, d = shape
    long, deep = np.hypot(*(b - a)), house["deep"]
    along, back = flat((b - a) / long), flat((d - a) / deep)
    foot = ground.put(((a + b) / 2 - (d - a) / deep * 0.4)[None])[0]
    corner = foot - along * long / 2 + back * 0.4
    base = min(ground.put(shape)[:, 1].min(), foot[1]) - 0.6 - foot[1]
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
    for y in (y0, y1):
        c = [at(x0, y, base), at(x1, y, base), at(x1, y, top(y) - THICK), at(x0, y, top(y) - THICK)]
        collect(parts, house["walls"], patch(c, along, -UP, at(x0, y, 0)))
    steps = [y0, *[y for y in rows[1:-1] if y0 < y < y1], y1]
    for x in (x0, x1):
        for p, q in itertools.pairwise(steps):
            c = [at(x, p, base), at(x, q, base), at(x, q, top(q) - THICK), at(x, p, top(p) - THICK)]
            collect(parts, house["walls"], patch(c, back, -UP, at(x, y0, 0)))
    for side, start, wide, low, high, name in house.get("holes", ()):
        origin, way, face = {
            "front": (at(x0, y0, 0), along, -back), "back": (at(x0, y1, 0), along, back),
            "end_a": (at(x0, y0, 0), back, -along), "end_b": (at(x1, y0, 0), back, along),
        }[side]
        p = origin + way * start + face * 0.035 + UP * low
        c = [p, p + way * wide, p + way * wide + UP * high, p + UP * high]
        if np.cross(c[1] - c[0], c[2] - c[0]) @ face < 0:
            c = [c[1], c[0], c[3], c[2]]
        collect(parts, name, quad(c, double=False))
        if name.startswith(("v_glass", "v_lattice", "v_door")):
            middle = p + way * wide / 2 + face * 0.02
            for lift in (-0.07, high):
                collect(parts, "v_eaves", box(middle + UP * lift, way, (wide + 0.14, 0.07, 0.07)))
            for x in (-0.035, wide + 0.035):
                collect(parts, "v_eaves", box(p + way * x + face * 0.02, way, (0.07, high, 0.07)))
    return parts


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


def stripe(ground, points, wide, shift=0.0, name="v_line", lift=0.012):
    q = resample(np.asarray(points, float), 0.4)
    q = smooth_line(q, 2.5) if len(q) > 24 else q
    way = np.gradient(q, axis=0)
    way /= np.hypot(*way.T)[:, None]
    side = np.c_[way[:, 1], -way[:, 0]]
    a, b = (ground.put(q + side * (shift + e), lift) for e in (wide / 2, -wide / 2))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))] / METRES
    v = wide / METRES
    made = []
    for k in range(len(q) - 1):
        c, uv = [a[k], a[k + 1], b[k + 1], b[k]], [(s[k], 0), (s[k + 1], 0), (s[k + 1], v), (s[k], v)]
        if np.cross(c[1] - c[0], c[2] - c[0])[1] < 0:
            c, uv = c[::-1], uv[::-1]
        made.append(quad(c, uv=uv, double=False))
    return {name: join(made)}


def pavement(ground, rows=24, cols=8):
    a, b = np.array([(133.0, 88.2), (139.4, 94.4)]), np.array([(133.4, 82.6), (141.2, 89.8)])
    t, f = np.linspace(0, 1, rows)[:, None], np.linspace(0, 1, cols)
    left, right = a[0] * (1 - t) + a[1] * t, b[0] * (1 - t) + b[1] * t
    grid = left[:, None] * (1 - f[None, :, None]) + right[:, None] * f[None, :, None]
    p = ground.put(grid, 0.01)
    made = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            c = [p[i, j], p[i, j + 1], p[i + 1, j + 1], p[i + 1, j]]
            if np.cross(c[1] - c[0], c[2] - c[0])[1] < 0:
                c = c[::-1]
            made.append(quad(c, uv=[(q[0] / METRES, q[2] / METRES) for q in c], double=False))
    return {"v_redpave": join(made)}


def panel(ground, name, x, y, degrees, wide, high, low, legs):
    foot, face = ground.put([(x, y)])[0], look(degrees)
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
    parts = {name: [front]}
    for part in [back, *posts]:
        collect(parts, frame, part)
    return {k: join(v) for k, v in parts.items()}


def bench(ground, x, y, degrees, wide, seat, board=None):
    foot, face = ground.put([(x, y)])[0], look(degrees)
    right = np.cross(UP, face)
    made = {seat: [box(foot + face * k + UP * 0.42, right, (wide, 0.035, 0.09)) for k in (-0.12, 0.0, 0.12)]}
    if board:
        front = quad([foot - face * 0.2 + right * x * wide / 2 + UP * y for x, y in ((-1, 0.62), (1, 0.62), (1, 0.88), (-1, 0.88))], double=False)
        collect(made, board, front)
        collect(made, "paint_green", box(foot - face * 0.22 + UP * 0.62, right, (wide, 0.26, 0.03)))
    else:
        for h in (0.6, 0.72, 0.84):
            collect(made, seat, box(foot - face * 0.22 + UP * h, right, (wide, 0.09, 0.03)))
    for k in (-0.4, 0.4):
        collect(made, "steel", box(foot + right * wide * k, face, (0.36, 0.42, 0.04)))
        collect(made, "steel", box(foot + right * wide * k - face * 0.2, right, (0.04, 0.9, 0.04)))
    return {k: join(v) for k, v in made.items()}


def machine(ground, x, y, degrees, name):
    foot, face = ground.put([(x, y)])[0], look(degrees)
    right = np.cross(UP, face)
    body = box(foot, right, (1.0, 1.83, 0.72))
    a, b = foot - right * 0.5 + face * 0.37, foot + right * 0.5 + face * 0.37
    front = quad([a, b, b + UP * 1.83, a + UP * 1.83], double=False)
    if front[2][0] @ face < 0:
        front = quad([b, a, a + UP * 1.83, b + UP * 1.83], double=False)
    return {name: front, "v_red" if "red" in name else "paint_white": body}


def stop_post(ground, x, y, degrees):
    foot, face = ground.put([(x, y)])[0], look(degrees)
    right = np.cross(UP, face)
    made = {"v_base": box(foot, right, (0.62, 0.16, 0.42)), "steel": box(foot + UP * 0.1, right, (0.4, 2.2, 0.1))}
    a, b = foot - right * 0.19 + face * 0.06 + UP * 0.45, foot + right * 0.19 + face * 0.06 + UP * 0.45
    front = quad([a, b, b + UP * 1.8, a + UP * 1.8], double=False)
    if front[2][0] @ face < 0:
        front = quad([b, a, a + UP * 1.8, b + UP * 1.8], double=False)
    return {**made, "v_stop": front}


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
        collect(made, "v_tin_dark", tube([foot + arm * 0.42 + UP * (high - 2.3), foot + arm * 0.42 + UP * (high - 1.6)], [0.2, 0.2], 12))
        if name in LAMPS:
            reach = np.cross(arm, UP)
            curve = [foot + UP * 5.2, foot + UP * 5.7 + reach * 0.4, foot + UP * 5.9 + reach * 1.2, foot + UP * 5.85 + reach * 1.9]
            collect(made, "steel", pipe(curve, 0.035))
            collect(made, "paint_white", lamp(foot + UP * 5.85 + reach * 1.8, reach))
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
    return {k: join(v) for k, v in made.items()}


def shrubs(ground, seed=41):
    rng = np.random.default_rng(seed)
    made = {}
    for points, high in HEDGES:
        q = draped(points, 0.9)
        for f in ground.put(q + rng.normal(0, 0.15, q.shape)):
            for name, part in scenery.broadleaf(6.0, rng, 64).items():
                if name != "leaf":
                    continue
                p, uv, n, t = part
                part = (p - [0, 1.5, 0]) * [high / 5.2, high / 4.2, high / 5.2] * rng.uniform(0.85, 1.15), uv, n, t
                collect(made, name, scenery.put(part, f, rng.uniform(0, 6.28)))
    for x, y, high in TREES:
        for name, part in scenery.broadleaf(high, rng, 70).items():
            collect(made, name, scenery.put(part, ground.put([(x, y)])[0], rng.uniform(0, 6.28)))
    return {k: join(v) for k, v in made.items()}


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
    rear = quad([p + back * 0.05 for p in (a, b, b + UP * high, a + UP * high)])
    return {name: front, "v_sheet": rear}


def duct(ground):
    foot = ground.put([(77.6, 51.4)])[0]
    along, out = look(-23.0), look(-113.0)
    path = [foot + UP * 2.2 - along * 1.1, foot + UP * 2.2, foot + UP * 2.3 + along * 0.15, foot + UP * 4.2 + along * 0.15]
    return {"v_tin_white": join([tube(path[2:], [0.27, 0.27], 4), box(path[0] + along * 0.6 + out * 0.05, along, (1.3, 0.42, 0.42))]),
            "paint_white": box(foot + along * 1.9 - out * 1.5 + UP * 3.9, along, (0.8, 0.6, 0.3))}


def gather(road, dem, origin=ORIGIN):
    g = Ground(road, dem, origin)
    made = [{k: join(v) for k, v in building(g, h).items()} for h in HOUSES.values()]
    made += [wall(g, *row) for row in STONES]
    made += [picket(g, row) for row in FENCES]
    made += [stripe(g, points, wide, shift) for wide, points, shift in LINES]
    made += [stripe(g, points, 0.15) for points in DASHES]
    made += [pavement(g), poles(g), shrubs(g), duct(g), stop_post(g, 113.9, 79.6, -60.0)]
    made += [panel(g, *row) for row in BOARDS]
    made += [footbridge(g, *row) for row in BRIDGES]
    made += [bench(g, 110.0, 77.9, -60.0, 1.7, "paint_white", board="v_bench_teal"), bench(g, 112.0, 79.1, -60.0, 1.9, "steel")]
    made += [machine(g, 85.3, 54.3, -66.0, "v_machine_red"), machine(g, 86.3, 54.75, -66.0, "v_machine_red"), machine(g, 87.5, 55.3, -66.0, "v_machine_white")]
    made += [
        sign_on(g, "v_sign_shop", "kitchen", 0.2, 4.3, 3.35, 1.25, 0.05), sign_on(g, "v_sign_inn", "inn", 0.5, 4.0, 2.45, 0.75, -0.4),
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
