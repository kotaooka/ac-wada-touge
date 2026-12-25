import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_road import synthetic

from wadatouge import landmarks, pass_signs, passart, passhouse, roadworks, signs
from wadatouge.mesh import inside_road
from wadatouge.road import extract_road

ZERO = (0.0, 0.0)
FONT = Path(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "meiryob.ttc")


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(5.0, 0.0)
    return extract_road(dem, line)


def made(road):
    return {
        "panel": signs.panel(road, 60, "right", "nango/up/steel", 1.25, 1.05, 0.9, 1.2, origin=ZERO),
        "leaning": signs.panel(road, 70, "left", "rockfall/down/wood", 0.5, 1.1, 0.8, 1.0, -4, origin=ZERO),
        "numbered": signs.numbered(road, 80, "left", "43", origin=ZERO),
        "single": signs.numbered(road, 80, "right", "32w", origin=ZERO),
        "waypost": signs.waypost(road, 90, "right", origin=ZERO),
        "crossing": signs.waypost(road, 92, "left", "c", origin=ZERO),
        "bent": signs.bent(road, 94, "left", "rockfall_torn/up", origin=ZERO),
        "framed": signs.panel(road, 96, "right", "burning/down/frame", 0.8, 0.8, 0.8, 1.2, -4, origin=ZERO),
        "drums": signs.drums(road, 98, "left", "a/b", origin=ZERO),
        "barricade": signs.barricade(road, 100, "right", origin=ZERO),
        "tagwall": signs.tagged_wall(road, "right", 110, 130, origin=ZERO),
        "mirror": landmarks.mirror(road, 120, "left", origin=ZERO, plate="caution"),
    }


def test_signs_are_sound_and_stand_beside_the_road(road):
    for name, parts in made(road).items():
        for material, (p, uv, n, t) in parts.items():
            assert len(p) == len(uv) == len(n) and t.max() < len(p), (name, material)
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            solid = np.linalg.norm(face, axis=1) > 1e-8
            assert ((face * n[t].mean(1)).sum(1)[solid] > 0).all(), (name, material)
            flat = np.c_[p[:, 0], -p[:, 2]]
            assert not inside_road(road, flat).any(), (name, material)
            level = road.heights[cKDTree(road.centre).query(flat)[1]].mean(1)
            assert (p[:, 1] < level + 4).all(), (name, material)


def test_letters_read_from_left_to_right(road):
    for name, parts in made(road).items():
        for material, (p, uv, n, t) in parts.items():
            if material in ("steel", "wood", "orange", "mirror", "tagwall", "way_wood", "concrete", "way_peak"):
                continue
            a, b, c = p[t[0]]
            (ua, va), (ub, vb), (uc, vc) = uv[t[0]]
            grow = np.linalg.solve([[ub - ua, vb - va], [uc - ua, vc - va]], np.array([b - a, c - a]))[0]
            assert grow @ np.cross([0.0, 1.0, 0.0], n[t[0, 0]]) > 0, (name, material)


@pytest.mark.skipif(not FONT.exists(), reason="needs the Windows font")
def test_every_placed_sign_has_a_picture():
    pictures = signs.pictures(FONT) | pass_signs.pictures(FONT) | roadworks.pictures(FONT)
    assert all(n & (n - 1) == 0 for image in pictures.values() for n in image.size)
    for row in landmarks.load("data/landmarks.csv"):
        style, _, choice = row["style"].partition("/")
        if row["kind"] == "trailside" and style == "panel":
            assert choice.split("/")[0] in pictures
        if row["kind"] == "trailside" and style == "numbered":
            assert f"plate_{choice.rstrip('wb')}w" in pictures
        if row["kind"] == "mirror" and choice:
            assert f"mirror_{choice.split('/')[0]}" in pictures


def test_the_overhead_sign_leaves_room_for_cars(road):
    parts = signs.overhead(road, 100, "right", origin=ZERO)
    p = np.concatenate([v[0] for v in parts.values()])
    flat = np.c_[p[:, 0], -p[:, 2]]
    level = road.heights[cKDTree(road.centre).query(flat)[1]].mean(1)
    over = inside_road(road, flat)
    assert over.any()
    assert (p[over, 1] - level[over]).min() > 4.4


def test_trees_in_front_of_a_sign_are_hidden(road):
    row = {"kind": "board", "start": 100, "end": 100, "side": "right", "style": "diamond_slip/road", "size": "0.6;0.6;1.6;0.9"}
    foot, look, right = signs.facing_way(road, 100, "right", 0.9, "road", ZERO)
    spots = np.array([foot + look * 3, foot - look * 3, foot + look * 3 + right * 2])
    assert signs.hidden(road, [row], np.c_[spots[:, 0], -spots[:, 2]]).tolist() == [True, False, False]


def test_the_pass_signs_have_pictures_and_sound_faces(road):
    plain = {"steel", "rail", "office", "whiteboard", "paint_green", "paint_blue", "roofing", "v_red", "v_cream", "v_redbox", "v_base", "v_tin_brown", "v_eaves", "way_bus_c", "wood", "orange", "concrete", "granite", "logwood", "trailsoil", "way_wood", "wire", "paint_white", "paint_yellow", "way_bus_d", "way_pass_d", "way_wada", "dumping_old", "dirtlane"}
    names = set(pass_signs.pictures(FONT) | passart.pictures(FONT)) if FONT.exists() else None
    for name, part in (pass_signs.PARTS | passhouse.PARTS).items():
        for material, (p, uv, n, t) in part(road, ZERO).items():
            assert len(p) == len(uv) == len(n) and t.max() < len(p), (name, material)
            assert np.isfinite(p).all(), (name, material)
            assert names is None or material in plain | names, (name, material)


def test_roadside_works_are_sound_and_leave_the_road_free(road):
    parts = {
        "fence": roadworks.tin_fence(road, "right", 60, 86, origin=ZERO),
        "gate": roadworks.swing_gate(road, "right", 100, 105, origin=ZERO),
        "board": roadworks.posted(road, 95, "left", "sign_narrow", 0.55, 1.45, 0.3, 0.62, ZERO, lean=3.0),
    }
    for name, made in parts.items():
        for material, (p, uv, n, t) in made.items():
            assert len(p) == len(uv) == len(n) and t.max() < len(p) and np.isfinite(p).all(), (name, material)
            assert not inside_road(road, np.c_[p[:, 0], -p[:, 2]]).any(), (name, material)


def test_a_pair_of_pipes_stands_at_the_wall_and_comes_out_of_it(road):
    made = signs.spout(road, 60, "left", "pair", 0.15, 0.65, 0.12, 0.4, 0.95, ZERO)
    assert set(made) == {"v_base", "steel_old", "wire"}
    level = road.heights[int(np.argmin(abs(road.s - 60))), -1]
    assert made["v_base"][0][:, 1].max() == pytest.approx(level + 0.65, abs=0.05)
    high = made["steel_old"][0][:, 1]
    assert level + 0.7 < high.min() and high.max() < level + 1.25
    for material, (p, uv, n, t) in made.items():
        assert len(p) == len(uv) == len(n) and t.max() < len(p) and np.isfinite(p).all(), material
        assert not inside_road(road, np.c_[p[:, 0], -p[:, 2]]).any(), material


def test_a_numbered_plate_leans_as_far_as_it_is_told(road):
    for lean in (0.0, 3.0, 12.0):
        p, uv, _, _ = signs.numbered(road, 80, "left", "43", lean=lean, origin=ZERO)["plate_43w"]
        foot = p[uv[:, 1] == uv[:, 1].max()]
        way = foot[1] - foot[0]
        assert np.degrees(np.arcsin(abs(way[1]) / np.linalg.norm(way))) == pytest.approx(lean, abs=0.01)


def test_the_numbered_plates_of_the_course_lean_no_more_than_three_degrees():
    for row in landmarks.load("data/landmarks.csv"):
        if row["kind"] == "trailside" and row["style"].startswith("numbered/"):
            assert abs(float(row["size"].split(";")[2])) <= 3, row
