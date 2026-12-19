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


def test_a_slanted_grate_crosses_the_road_at_an_angle(road):
    def lean(slant):
        p = grate(road, 100, origin=(0.0, 0.0), slant=slant)[0]
        i = np.argmin(abs(road.s - 100))
        way = road.centre[i + 1] - road.centre[i - 1]
        line = p[12] - p[0]
        return line[[0, 2]] * [1, -1] @ (way / np.linalg.norm(way))

    assert abs(lean(1.2) - lean(0.0) - 1.2 * 0.96) < 0.1
