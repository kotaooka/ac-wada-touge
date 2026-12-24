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
    level = road.heights[i, -1]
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
    level = road.heights[i, -1]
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


def test_the_ground_stays_up_behind_the_taller_of_two_stepped_walls(road):
    low = {"kind": "wall", "side": "left", "start": 40.0, "end": 80.0, "style": "concrete", "size": "1.5;0.3;1.5"}
    high = {**low, "size": "2.5;0.8;2.5"}
    i = int(np.argmin(abs(road.s - 60.0)))
    level = road.heights[i, -1]
    out = (road.left[i] - road.right[i]) / road.width[i]
    behind = road.left[i] + out * (0.8 + street.BATTER * 2.5 + street.CAP + 0.2)
    spot = np.array([[*behind, level + 5.0]])
    alone = street.carve(road, [high], spot)[0, 2]
    assert abs(alone - (level + 2.45)) < 0.05
    for rows in ([low, high], [high, low]):
        assert street.carve(road, rows, spot)[0, 2] == alone


def test_a_plate_goes_on_the_front_one_of_two_stepped_walls():
    low = {"kind": "wall", "side": "left", "start": 40.0, "end": 80.0, "style": "concrete", "size": "1.5;0.3;1.5"}
    high = {**low, "size": "2.5;0.8;2.5"}
    alone = street.wall_face([low], 60.0, "left", 1.3)
    assert street.wall_face([low, high], 60.0, "left", 1.3) == alone
    assert street.wall_face([high, low], 60.0, "left", 1.3) == alone


def test_a_front_step_and_the_wall_behind_it_each_come_down_at_their_own_ends():
    low = {"kind": "wall", "side": "left", "start": 40.0, "end": 80.0, "style": "concrete", "size": "1.5;0.3;1.5"}
    high = {**low, "start": 38.0, "size": "2.5;0.85;2.5"}
    rows = [low, high]
    assert street.crest(low, rows, 40.0) < 0.5 and street.crest(low, rows, 80.0) < 0.5
    assert street.crest(high, rows, 80.0) < 0.7
    beside = {**high, "start": 80.0, "end": 90.0}
    assert abs(street.crest(high, [*rows, beside], 80.0) - 2.5) < 1e-6


def test_the_ground_above_a_stepped_wall_rises_as_a_bank_and_not_as_a_cliff(road):
    low = {"kind": "wall", "side": "left", "start": 40.0, "end": 80.0, "style": "concrete", "size": "1.5;0.3;1.5"}
    high = {**low, "size": "2.5;0.8;2.5"}
    i = int(np.argmin(abs(road.s - 60.0)))
    level = road.heights[i, -1]
    out = (road.left[i] - road.right[i]) / road.width[i]
    away = 0.8 + street.BATTER * 2.5 + street.CAP + np.arange(0.1, 3.0, 0.1)
    spots = np.c_[road.left[i] + out * away[:, None], np.full(len(away), level + 5.0)]
    made = street.carve(road, [low, high], spots)[:, 2]
    assert abs(made[0] - (level + 2.45)) < 0.05
    assert np.diff(made).max() < 0.25 and made[-1] > level + 4.9


def test_the_ground_beside_the_end_of_a_wall_rises_from_it_without_a_step(road):
    wall = {"kind": "wall", "side": "left", "start": 40.0, "end": 60.0, "style": "concrete", "size": "1.5"}
    edge, away, z = street.outward(road, "left")
    k = np.flatnonzero((road.s > 60.1) & (road.s < 66.0))
    for beyond in (1.4, 3.0):
        made = street.carve(road, [wall], np.c_[edge[k] + away[k] * beyond, z[k] + 6.0])[:, 2] - z[k]
        assert made[0] < 3.5 and made[-1] > 5.9
        assert np.diff(made[road.s[k] < 64.5]).max() < 1.2


def test_a_hollow_between_a_wall_and_the_bank_is_filled_and_a_valley_is_not(road):
    wall = {"kind": "wall", "side": "left", "start": 40.0, "end": 80.0, "style": "concrete", "size": "1.5"}
    edge, away, z = street.outward(road, "left")
    k = np.flatnonzero((road.s > 50.0) & (road.s < 70.0))
    beyond = np.arange(1.3, 6.0, 0.4)
    spots = (edge[k][:, None] + away[k][:, None] * beyond[None, :, None]).reshape(-1, 2)
    for far, floor in ((4.0, 1.25), (0.0, None)):
        ground = np.tile(np.where(beyond > 4.0, far, 0.2), len(k)) + np.repeat(z[k], len(beyond))
        made = (street.carve(road, [wall], np.c_[spots, ground])[:, 2] - np.repeat(z[k], len(beyond))).reshape(len(k), -1)
        assert made[10:-10].min() > floor if floor else np.allclose(made, np.minimum(np.where(beyond > 4.0, far, 0.2), 9), atol=0.01)


def test_an_upright_pipe_is_round():
    points, *_ = street.pipe([[0.0, 0.0, 0.0], [0.0, 0.8, 0.0]], 0.02, 8)
    assert np.ptp(points, axis=0) == pytest.approx([0.04, 0.8, 0.04], abs=1e-6)


def test_a_wall_with_no_run_keeps_its_full_height_to_a_square_end(road):
    row = {"kind": "wall", "start": 40.0, "end": 80.0, "side": "left", "style": "v_boulder", "size": "1.2;0.1;1.2;0;0.8"}
    assert street.crest(row, [row], 40.0) == pytest.approx(1.2)
    assert street.crest(row, [row], 80.0) < 0.4
    p, uv, _, _ = street.wall_parts(road, row, [row])["v_boulder"]
    for corners, marks in ((p[-16:-12], uv[-16:-12]), (p[-8:-4], uv[-8:-4])):
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2)):
            assert np.linalg.norm(marks[i] - marks[j]) * street.TILE == pytest.approx(np.linalg.norm(corners[i] - corners[j]), rel=0.02)


def test_a_pulloff_can_follow_a_list_of_depths_and_ends_in_a_point(road):
    row = {"kind": "pulloff", "start": 10.0, "end": 50.0, "side": "left", "style": "dirt", "size": "2.5;10;0;30;4;50;1"}
    np.testing.assert_allclose(street.reach(row, np.array([10.0, 20.0, 30.0, 40.0, 50.0])), [0.0, 2.0, 4.0, 2.5, 1.0])
