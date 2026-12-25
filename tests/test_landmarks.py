from types import SimpleNamespace

import numpy as np
import pytest
from test_road import synthetic

from wadatouge.landmarks import (
    KINDS,
    barrier,
    box,
    clear_walls,
    grate,
    load,
    mirror,
    wall_style,
)
from wadatouge.road import extract_road


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(4.0, 0.0)
    return extract_road(dem, line)


def test_every_landmark_says_how_it_is_known():
    rows = load("data/landmarks.csv")
    assert len(rows) > 20
    for row in rows:
        assert row["kind"] in KINDS and row["evidence"] and row["certainty"] in ("確認", "目視", "推定位置", "実物なし")
        assert -57 <= row["start"] <= row["end"] <= 3605


def test_wall_style_depends_on_place_and_side():
    rows = [{"kind": "wall", "start": 10, "end": 20, "side": "left", "style": "net"}]
    s, left = np.array([15, 15, 25]), np.array([True, False, True])
    assert wall_style(rows, s, left).tolist() == ["net", "cliff", "cliff"]


def test_mirror_stands_off_the_road(road):
    parts = mirror(road, 100, "left", origin=(0.0, 0.0))
    p = np.concatenate([q[0] for q in parts.values()])
    low = p[p[:, 1] < road.heights.max() + 1]
    gap = [np.hypot(road.centre[:, 0] - x, road.centre[:, 1] + z).min() for x, _, z in low]
    i = np.argmin(abs(road.s - 100))
    assert min(gap) > road.width[i] / 2


def test_grate_covers_the_road_without_a_bump(road):
    p = grate(road, 100, origin=(0.0, 0.0))[0]
    i = np.argmin(abs(road.s - 100))
    f = np.linspace(0, 1, 41)
    near = slice(i - 2, i + 3)
    xy, z = road.position(f)[near].reshape(-1, 2), road.surface(f)[near].ravel()
    plane = np.linalg.lstsq(np.c_[xy, np.ones(len(xy))], z, rcond=None)[0]
    above = p[:, 1] - np.c_[p[:, 0], -p[:, 2], np.ones(len(p))] @ plane
    assert np.abs(above).max() < 0.02
    assert np.ptp(np.hypot(p[:, 0] - p[0, 0], p[:, 2] - p[0, 2])) > 0.9 * road.width[i]


def test_trees_are_moved_out_of_built_walls(road):
    rows = [{"kind": "wall", "start": 50, "end": 150, "side": "left", "style": "masonry"}]
    i = np.argmin(abs(road.s - 100))
    out = (road.left[i] - road.right[i]) / np.linalg.norm(road.left[i] - road.right[i])
    spots = np.stack([road.left[i] + out * 1.5, road.right[i] - out * 1.5])
    moved = clear_walls(road, rows, spots, reach=5.0)
    gap = np.hypot(*(moved[0] - road.centre).T).min() - road.width[i] / 2
    assert gap > 4.5
    assert np.allclose(moved[1], spots[1])


def test_a_tree_pushed_onto_the_other_leg_of_a_hairpin_is_dropped():
    turn = np.linspace(-np.pi / 2, np.pi / 2, 20)
    way = np.vstack([np.c_[np.linspace(-40, 0, 80), np.full(80, -4.0)], np.c_[4 * np.cos(turn), 4 * np.sin(turn)], np.c_[np.linspace(0, -40, 80), np.full(80, 4.0)]])
    step = np.gradient(way, axis=0)
    across = np.c_[-step[:, 1], step[:, 0]] / np.hypot(*step.T)[:, None] * 2
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
    bend = SimpleNamespace(centre=way, left=way + across, right=way - across, width=np.full(len(way), 4.0), s=s)
    rows = [{"kind": "wall", "start": 0, "end": 40, "side": "left", "style": "masonry"}]
    moved = clear_walls(bend, rows, np.array([[-20.0, -1.0], [-20.0, -8.0]]))
    assert np.isnan(moved[0]).all() and np.allclose(moved[1], [-20.0, -8.0])




def test_box_faces_point_outwards():
    p, _, n, t = box([0, 0, 0], [1, 0, 0], (2, 1, 3))
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    middle = p[t].mean(1) - [0, 0.5, 0]
    assert ((face * middle).sum(1) > 0).all() and ((face * n[t[:, 0]]).sum(1) > 0).all()


def test_end_barrier_spans_the_road(road):
    p = barrier(road, 200, 0.0, origin=(0.0, 0.0))["concrete"][0]
    i = np.argmin(abs(road.s - 200))
    along = road.centre[i + 2] - road.centre[i - 2]
    across = np.array([-along[1], along[0]]) / np.hypot(*along)
    reach = (np.c_[p[:, 0], -p[:, 2]] - road.centre[i]) @ across
    assert reach.min() < -road.width[i] / 2 and reach.max() > road.width[i] / 2
    assert p[:, 1].max() > road.heights[i].max() + 0.6


def test_an_inset_edge_is_not_taken_for_a_bridged_edge():
    from wadatouge.landmarks import edge_fixes, edge_insets

    rows = [
        {"kind": "edge", "side": "left", "start": 10.0, "end": 30.0, "style": "inset", "size": "0.4;6"},
        {"kind": "edge", "side": "right", "start": 40.0, "end": 50.0, "style": "inset", "size": ""},
        {"kind": "edge", "side": "right", "start": 60.0, "end": 70.0, "style": "straight", "size": ""},
    ]
    assert edge_insets(rows) == [("left", 10.0, 30.0, 0.4, 6.0), ("right", 40.0, 50.0, 0.5)]
    assert edge_fixes(rows) == [("right", 60.0, 70.0, True)]


def test_a_fan_row_is_not_a_level_spot():
    from wadatouge.landmarks import fan_spots, level_spots

    rows = [
        {"kind": "level", "side": "right", "start": 182.0, "end": 232.0, "style": "fan", "size": "6"},
        {"kind": "level", "side": "both", "start": 50.0, "end": 56.0, "style": "", "size": "2.5"},
    ]
    assert fan_spots(rows) == [("right", 182.0, 232.0, 6.0)]
    assert level_spots(rows) == [(50.0, 56.0, 0.025)]


def test_a_manhole_lies_on_the_side_its_row_names():
    for row in load("data/landmarks.csv"):
        if row["kind"] == "manhole" and row["side"] != "both":
            across = float(row["size"])
            assert (across > 0) == (row["side"] == "left"), row


def test_every_guardrail_in_the_course_has_a_row():
    import pickle
    from pathlib import Path

    from wadatouge import roadside
    from wadatouge.grid import Raster

    cache = Path("cache")
    if not all((cache / name).exists() for name in ("road.pkl", "dem.npz")):
        pytest.skip("needs the source data")
    course, data = pickle.loads((cache / "road.pkl").read_bytes()), np.load(cache / "dem.npz")
    rows = load("data/landmarks.csv")
    drop = roadside.seen_rails(course.s, roadside.valley_side(course, Raster(data["a"], data["b"][0], data["b"][3], 0.25)), rows)
    for side, flag in drop.items():
        listed = np.zeros(len(course.s), bool)
        for row in rows:
            if row["kind"] == "rail" and row["side"] == side:
                listed |= (course.s >= row["start"] - 1.0) & (course.s <= row["end"] + 1.0)
        for start, end in roadside.spans(course.s, flag, open_at=roadside.left_open(course.s, side, rows), keep=roadside.kept(course.s, side, rows)):
            bare = (course.s >= start) & (course.s <= end) & ~listed
            assert not bare.any(), (side, course.s[bare].min(), course.s[bare].max())
