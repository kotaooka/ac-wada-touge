import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_road import synthetic

from wadatouge import sideroad
from wadatouge.mesh import dense_edge, inside_road
from wadatouge.road import extract_road


def test_a_side_road_lies_on_the_ground_and_never_covers_the_course():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    way = (road.left[i] - road.right[i]) / road.width[i]
    row = {"name": "x", "width": 4.0, "points": np.array([road.centre[i] + way * r for r in (1.0, 6.0, 12.0)])}
    p, uv, n, t = sideroad.ribbon(road, dem, row, (0.0, 0.0))
    flat = np.c_[p[:, 0], -p[:, 2]]
    ground = dem.sample(*flat.T)
    on_road = inside_road(road, flat)
    assert on_road.any() and (p[on_road, 1] < ground[on_road] - 0.1).all()
    assert (abs(p[:, 1] - ground) < 1.2).all()
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (face[:, 1] > 0).all() and len(uv) == len(n) == len(p)


def test_trees_and_ground_make_room_for_a_side_road():
    row = {"width": 4.0, "points": np.array([[0.0, 0.0], [20.0, 0.0]])}
    spots = np.array([[10.0, 1.0, 5.0], [10.0, 9.0, 5.0]])
    assert sideroad.covered([row], spots).tolist() == [True, False]
    assert sideroad.carve([row], spots)[:, 2].tolist() == [5.0 - sideroad.HIDE, 5.0]


def test_a_side_road_can_widen_at_its_mouth_and_be_grassy():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    way = (road.left[i] - road.right[i]) / road.width[i]
    knots = np.array([road.centre[i] + way * r for r in (1.0, 6.0, 12.0)])
    row = {"name": "x", "style": "grassy", "width": 3.0, "points": knots, "widths": np.array([9.0, 3.0, 3.0])}
    side = np.array([-way[1], way[0]])
    assert sideroad.covered([row], knots[:1] + side * 4.0).tolist() == [True]
    assert sideroad.covered([row], knots[2:] + side * 4.0).tolist() == [False]
    p, uv, _, t = sideroad.ribbon(road, dem, row, (0.0, 0.0))
    assert uv[:, 0].min() == 0.0 and uv[:, 0].max() == 1.0
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (face[:, 1] > 0).all()
    assert sideroad.meshes(road, dem, [row])[0].name.startswith("1SHOULDER_")


def test_the_side_road_table_loads_widths_and_known_styles():
    rows = sideroad.load("data/sideroads.csv")
    assert all(row["style"] in sideroad.LOOKS for row in rows)
    assert any("widths" in row and len(row["widths"]) == len(row["points"]) for row in rows)


def test_a_side_road_meets_the_edge_of_the_course_at_its_height():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    way = (road.left[i] - road.right[i]) / road.width[i]
    row = {"name": "x", "width": 4.0, "points": np.array([road.centre[i] + way * r for r in (1.0, 6.0, 12.0)])}
    p, _, _, t = sideroad.ribbon(road, dem, row, (0.0, 0.0))
    edge = dense_edge(np.c_[road.left, road.heights[:, -1]], 0.01)
    gap, k = cKDTree(edge[:, :2]).query(np.c_[p[:, 0], -p[:, 2]])
    lip = gap < sideroad.PROUD + 0.005
    assert lip.sum() >= 5 and np.allclose(p[lip, 1], edge[k[lip], 2], atol=0.002)
    assert not inside_road(road, np.c_[p[lip, 0], -p[lip, 2]]).any()
    reached = np.unique(t[np.isin(t, np.flatnonzero(lip)).any(1)])
    assert (p[reached, 1] > p[lip, 1].min() - 0.2).any()


def test_a_wide_mouth_leaves_the_far_side_of_the_course_alone():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    way = (road.left[i] - road.right[i]) / road.width[i]
    knots = np.array([road.centre[i] + way * r for r in (0.0, 6.0, 12.0)])
    row = {"name": "x", "width": 3.0, "points": knots, "widths": np.array([14.0, 3.0, 3.0])}
    side = np.array([-way[1], way[0]])
    near, far = road.left[i] + way * 0.4 + side * 1.0, road.right[i] - way * 0.4 + side * 1.0
    spots = np.array([[*near, 5.0], [*far, 5.0]])
    assert sideroad.covered([row], spots, 0.2).tolist() == [True, True]
    assert sideroad.carve([row], spots, road)[:, 2].tolist() == [5.0 - sideroad.HIDE, 5.0]
    assert sideroad.carve([row], spots)[:, 2].tolist() == [5.0 - sideroad.HIDE, 5.0 - sideroad.HIDE]
    p, _, _, _ = sideroad.ribbon(road, dem, row, (0.0, 0.0))
    flat = np.c_[p[:, 0], -p[:, 2]]
    beyond = sideroad.opposite(road, row, flat)
    assert beyond.any() and (p[beyond, 1] < dem.sample(*flat[beyond].T) - 0.1).all()


def test_a_flush_side_road_brings_the_ground_up_to_its_edges():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    way = (road.left[i] - road.right[i]) / road.width[i]
    side = np.array([-way[1], way[0]])
    row = {"name": "x", "width": 3.0, "flush": True, "points": np.array([road.centre[i] + way * r for r in (1.0, 8.0, 16.0)])}
    p, _, _, _ = sideroad.ribbon(road, dem, row, (0.0, 0.0))
    y = p[:, 1].reshape(-1, len(sideroad.ACROSS))
    assert np.ptp(y[8:, 1:-1], axis=1).max() < 2 * sideroad.FALL * 1.5 + 0.01
    middle = road.centre[i] + way * 11.0
    spots = np.array([[*(middle + side * d), 99.0] for d in (0.0, 1.4, 1.9, 6.0)])
    inner = p.reshape(-1, len(sideroad.ACROSS), 3)[:, 1:-1].reshape(-1, 3)
    cut = sideroad.carve([row], spots, road, dem)[:, 2]
    for q, z in zip(spots[:3], cut[:3]):
        top = inner[np.argmin(np.hypot(inner[:, 0] - q[0], -inner[:, 2] - q[1])), 1]
        assert z == pytest.approx(top - sideroad.LIFT - sideroad.SKIN, abs=0.03)
    assert cut[3] == 99.0
    assert sideroad.carve([row], spots, road)[:, 2].tolist() == [99.0 - sideroad.HIDE, 99.0 - sideroad.HIDE, 99.0, 99.0]
