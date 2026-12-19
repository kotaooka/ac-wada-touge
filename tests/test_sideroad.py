import numpy as np
from test_road import synthetic

from wadatouge import sideroad
from wadatouge.mesh import inside_road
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
