import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_road import synthetic

from wadatouge import street
from wadatouge.mesh import inside_road
from wadatouge.road import extract_road

ZERO = (0.0, 0.0)


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(5.0, 0.0)
    return extract_road(dem, line)


def everything(road):
    return {
        "wall": {"blocks": street.revetment(road, "left", 40, 80, 3.0, origin=ZERO)},
        "fence": street.fence(road, "right", 40, 80, origin=ZERO),
        "shoulder": street.shoulder(road, "left", 40, 80, origin=ZERO),
        "rockfall": street.rockfall(road, "left", 85, 110, 4.0, 1.0, origin=ZERO),
        "railing": street.bridge_rail(road, "right", 90, 100, "blue", origin=ZERO),
        "pole": street.pole(road, 60, "left", "wood lamp", origin=ZERO),
        "drum": street.drum(road, 60, "right", origin=ZERO),
        "board": street.board(road, 60, "right", "notice", 1.5, 1.0, 0.8, 1.4, origin=ZERO),
        "diamond": street.board(road, 70, "right", "diamond_left", 0.5, 0.6, 1.8, 0.8, origin=ZERO),
        "round": street.board(road, 80, "left", "round_red", 0.6, 0.6, 1.8, 0.8, "down", origin=ZERO),
        "house": street.house(road, 120, "left", 1.5, 8, 5, 3, origin=ZERO),
    }


def test_roadside_objects_leave_the_road_free(road):
    for name, made in everything(road).items():
        for material, (p, uv, n, t) in made.items():
            flat = np.c_[p[:, 0], -p[:, 2]]
            level = road.heights[cKDTree(road.centre).query(flat)[1]].mean(1)
            low = p[:, 1] < level + 4.0
            assert not inside_road(road, np.c_[p[low, 0], -p[low, 2]]).any(), name
            assert len(p) == len(uv) == len(n) and t.max() < len(p), material
            assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5), material


def test_faces_point_the_way_their_normals_say(road):
    for name, made in everything(road).items():
        for p, _, n, t in made.values():
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            solid = np.linalg.norm(face, axis=1) > 1e-8
            assert ((face * n[t].mean(1)).sum(1)[solid] > 0).all(), name


def test_a_wall_is_as_high_as_written_and_the_ground_stays_behind_it(road):
    p = street.revetment(road, "left", 40, 80, 3.0, origin=ZERO)[0]
    i = np.argmin(abs(road.s - 60))
    along = road.centre[i + 1] - road.centre[i]
    near = abs((np.c_[p[:, 0], -p[:, 2]] - road.centre[i]) @ along / np.hypot(*along)) < 0.6
    assert p[near, 1].max() - road.heights[i].mean() == pytest.approx(3.0, abs=0.35)
    row = {"kind": "wall", "start": 40, "end": 80, "side": "left", "style": "blocks", "size": "3"}
    way = (road.left[i] - road.right[i]) / road.width[i]
    gaps = np.array([0.2, 0.5, 0.9, 1.3, 4.0])
    hill = np.c_[road.left[i] + way * gaps[:, None], np.full(5, road.heights[i].mean() + 5)]
    cut = street.carve(road, [row], hill)
    level = road.heights[i].mean()
    assert (cut[:4, 2] < level).all() and cut[4, 2] == hill[4, 2]
    assert np.array_equal(street.carve(road, [row | {"side": "right"}], hill), hill)


def test_wires_join_near_poles_only(road):
    rows = [{"kind": "pole", "start": s, "side": "left", "style": "wood", "size": ""} for s in (20, 60, 200)]
    p = street.wires(road, rows, ZERO)["wire"][0]
    reach = np.hypot(road.centre[:, None, 0] - p[:, 0], road.centre[:, None, 1] + p[:, 2]).argmin(0)
    assert road.s[reach].min() > 15 and road.s[reach].max() < 65
    assert street.wires(road, rows[2:], ZERO) == {}


def test_trees_inside_a_house_are_found(road):
    row = {"kind": "house", "start": 120, "end": 120, "side": "left", "size": "1.5;8;5;3"}
    i = np.argmin(abs(road.s - 120))
    way = (road.left[i] - road.right[i]) / road.width[i]
    assert street.in_house(road, [row], [road.left[i] + way * 4, road.right[i] - way * 4]).tolist() == [True, False]


def test_stairs_straight_up_through_a_wall_reach_its_top_and_lower_the_ground(road):
    row = {"kind": "stairs", "start": 60.0, "end": 61.4, "side": "left", "style": "up/concrete/blocks", "size": "1.4;1.9;0.3"}
    made = street.stairs(road, row, ZERO)
    assert set(made) == {"concrete", "blocks"}
    i = int(np.argmin(abs(road.s - 60.7)))
    level = road.heights[i, -1]
    for p, uv, n, t in made.values():
        assert len(p) == len(uv) == len(n) and t.max() < len(p) and np.isfinite(p).all()
        assert not inside_road(road, np.c_[p[:, 0], -p[:, 2]]).any()
        assert p[:, 1].max() == pytest.approx(level + 1.4, abs=0.1)
    walls = [{"kind": "wall", "start": 40.0, "end": 59.95, "side": "left", "style": "concrete", "size": "1.4"}, row]
    assert street.touching(walls, walls[0], 59.95) and not street.landing(walls, walls[0])
    out = (road.left[i] - road.right[i]) / road.width[i]
    spots = road.left[i] + out * np.array([[0.2], [1.2], [2.1]])
    cut = street.carve(road, walls, np.c_[spots, np.full(3, level + 5.0)])
    assert np.all(np.diff(cut[:, 2]) > 0.2) and cut[-1, 2] < level + 1.4


def test_stairs_along_a_wall_keep_inside_its_leaning_face_and_take_a_stone_edging(road):
    row = {"kind": "stairs", "start": 60.0, "end": 64.8, "side": "left", "style": "v_drystone/v_drystone/v_drystone", "size": "1.1;0.9;1.3;-1.3;1.2;0.3"}
    made = street.stairs(road, row, ZERO)
    assert set(made) == {"v_drystone"}
    assert set(street.stairs(road, row | {"style": "concrete/blocks"}, ZERO)) == {"concrete", "blocks"}
    p = made["v_drystone"][0]
    assert not inside_road(road, np.c_[p[:, 0], -p[:, 2]]).any()
    i = int(np.argmin(abs(road.s - 64.8)))
    out = (road.left[i] - road.right[i]) / road.width[i]
    along = np.array([-out[1], out[0]])
    rel = np.c_[p[:, 0], -p[:, 2]] - road.left[i]
    level = road.heights[i].mean()
    end = (abs(rel @ along) < 0.4) & (p[:, 1] > level + 1.0)
    assert end.any() and (rel[end] @ out).min() > 0.3 + street.BATTER * 1.0 - 0.05
    walls = [{"kind": "wall", "start": 64.8, "end": 80.0, "side": "left", "style": "v_drystone", "size": "1.2;0.3;1.2"}, row]
    j = int(np.argmin(abs(road.s - 65.4)))
    behind = road.left[j] + (road.left[j] - road.right[j]) / road.width[j] * 2.6
    cut = street.carve(road, walls, np.array([[*behind, level + 5.0]]))
    assert cut[0, 2] > road.heights[j].mean() + 1.0


def test_ground_in_front_of_a_wall_is_kept_from_being_filled(road):
    i = np.argmin(abs(road.s - 60))
    row = {"kind": "wall", "start": 40, "end": 80, "side": "left", "style": "blocks", "size": "3"}
    way = (road.left[i] - road.right[i]) / road.width[i]
    spots = road.left[i] + way * np.array([0.5, 2.0, 6.0])[:, None]
    keep = street.wall_fronts(road, [row])
    assert keep(spots).tolist() == [True, True, False]
    assert not keep(road.right[i] - way * np.array([0.5, 2.0])[:, None]).any()


def test_a_pull_off_is_levelled_also_where_the_road_narrows_beside_it():
    from wadatouge.road import Road

    x = np.arange(0, 60.25, 0.5)
    half = np.interp(x, [0, 28, 34, 60], [3.5, 3.5, 2.0, 2.0])
    centre = np.c_[x, 0 * x]
    road = Road(centre, centre + np.c_[0 * x, half], centre - np.c_[0 * x, half], np.full((len(x), 17), 10.0) - 0.1 * x[:, None], np.zeros(len(x), bool), along=x)
    rows = [{"kind": "pulloff", "start": 10.0, "end": 50.0, "side": "left", "style": "dirt", "size": "2.5"}]
    spots = np.array([[20.0, 4.5, 15.0], [32.3, 3.0, 15.0], [33.0, 3.2, 15.0], [20.0, -4.5, 15.0], [20.0, 9.0, 15.0], [20.0, 1.0, 15.0]])
    made = street.level_off(road, rows, spots)
    level = 10.0 - 0.1 * spots[:, 0]
    assert np.all(made[:3, 2] < level[:3]) and np.all(made[:3, 2] > level[:3] - 0.15)
    assert np.array_equal(made[3:], spots[3:])
