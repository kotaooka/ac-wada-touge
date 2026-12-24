import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from wadatouge import corner, facades, landmarks, sideroad, towndetail, village
from wadatouge.mesh import dense_edge, inside_polygon
from wadatouge.road import between, redraw_end


class Level:
    origin = (0.0, 0.0)

    def put(self, points, lift=0.0):
        p = np.asarray(points, float)
        return np.stack([p[..., 0], np.full(p.shape[:-1], lift), -p[..., 1]], -1)

    def level(self, points):
        return np.zeros(np.asarray(points).shape[:-1])


def road_shape():
    line, left, right = between(*village.edges())
    return line, left, right, np.vstack([left, right[::-1]])


def test_the_village_road_is_as_wide_as_measured():
    _, left, right, _ = road_shape()
    width = np.hypot(*(left - right).T)
    assert 2.7 < width.min() and width.max() < 5.6


def test_buildings_and_signs_stand_beside_the_road():
    shape = road_shape()[3]
    g = np.linspace(0.03, 0.97, 30)[:, None]
    for name, house in village.HOUSES.items():
        o = village.outline(house)
        middle = o.mean(0)
        walls = middle + (np.vstack([o[i] * (1 - g) + o[(i + 1) % 4] * g for i in range(4)]) - middle) * 0.94
        assert not inside_polygon(village.world(walls), shape).any(), name
    spots = [b[1:3] for b in village.BOARDS] + [p[:2] for p in village.POLES.values()]
    assert not inside_polygon(village.world(spots), shape).any()


def test_main_buildings_do_not_run_into_each_other():
    tall = {n: village.outline(h) for n, h in village.HOUSES.items() if n in ("shop", "garage", "red", "south", "blue", "white", "farm", "corner", "store", "inn", "toilet", "ports", "long wall")}
    for (a, p), (b, q) in combinations(tall.items(), 2):
        assert not inside_polygon(p, q).any() and not inside_polygon(q, p).any(), (a, b)


@pytest.mark.parametrize("name", village.HOUSES)
def test_a_building_reaches_its_measured_height(name):
    house = village.HOUSES[name]
    parts = village.building(Level(), house)
    p = np.concatenate([q[0] for group in parts.values() for q in group])
    assert np.isfinite(p).all()
    assert p[:, 1].max() == pytest.approx(max(house["high"]), abs=0.15)


def test_joining_the_drawn_end_leaves_no_kink():
    line, _left, _right, _ = road_shape()
    way = (line[1] - line[0]) / np.hypot(*(line[1] - line[0]))
    before = line[0] - way * np.arange(60, 0, -1)[:, None] * 0.5
    side = np.array([-way[1], way[0]]) * 1.8
    made = redraw_end(before, before + side, before - side, village.edges())
    for path in made:
        d = np.diff(path, axis=0)
        turn = np.degrees(abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))))
        assert turn.max() < 9


@pytest.mark.skipif(not Path(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "meiryob.ttc").exists(), reason="needs the Windows font")
def test_every_surface_in_the_village_has_a_picture():
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "meiryob.ttc"
    made = facades.pictures(font) | towndetail.pictures(font)
    used = {h[k] for h in village.HOUSES.values() for k in ("walls", "roof") if h[k]} | {o[5] for h in village.HOUSES.values() for o in h.get("holes", ())}
    used |= {look for look, _ in village.YARDS} | {n for n, *_ in village.STONES}
    assert not {n for n in used if n.startswith("v_")} - set(made)
    assert all(n & (n - 1) == 0 for image in made.values() for n in image.size)


@pytest.mark.parametrize("module", [corner, towndetail])
def test_the_village_furniture_is_sound(monkeypatch, module):
    monkeypatch.setattr(corner, "Ground", lambda *_: Level())
    for material, parts in module.gather(None, None, (0.0, 0.0)).items():
        for p, uv, n, t in parts:
            assert len(p) == len(uv) == len(n) and t.max() < len(p), material
            assert np.isfinite(p).all() and np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.05), material


def test_uphill_cars_wait_apart_in_the_bus_plaza_and_face_the_road():
    spots = village.plaza_spots(4, (0.0, 0.0))
    yards = [village.world(p) for _, p in village.YARDS[:2]]
    shape = road_shape()[3]
    cars = []
    for p, way in spots:
        ahead = np.array([way[0], -way[2]]) / np.hypot(way[0], way[2])
        aside = np.array([-ahead[1], ahead[0]])
        u, v = np.meshgrid(np.linspace(-2.4, 2.4, 13), np.linspace(-1.0, 1.0, 7))
        car = np.array([p[0], -p[2]]) + u.reshape(-1, 1) * ahead + v.reshape(-1, 1) * aside
        assert (inside_polygon(car, yards[0]) | inside_polygon(car, yards[1])).all()
        assert not inside_polygon(car, shape).any()
        for name, house in village.HOUSES.items():
            assert not inside_polygon(car, village.world(village.outline(house))).any(), name
        assert ahead @ [-0.825, -0.566] > 0.8
        cars.append(car)
    for a, b in combinations(cars, 2):
        assert np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min() > 0.8
    assert inside_polygon(village.world(np.array([village.PLAZA_EXIT])), shape).all()


class Valley:
    origin = (0.0, 0.0)

    def __init__(self):
        self.line = cKDTree(dense_edge(np.array(village.BROOK, float), 0.1))
        self.dem = self

    def sample(self, east, north):
        p = np.c_[east, north] - village.CORNER
        return 330.0 - 0.05 * p[:, 0] + np.minimum(self.line.query(p)[0], 4.0) * 0.8

    def put(self, points, lift=0.0):
        p = village.world(points)
        return np.stack([p[..., 0], self.sample(p[..., 0], p[..., 1]) + lift, -p[..., 1]], -1)


def test_the_garage_is_an_open_bay_with_room_inside():
    house = village.HOUSES["garage"]
    parts = village.building(Level(), house)
    assert "v_hole" not in parts
    a, b = np.array(house["a"]), np.array(house["b"])
    along = (b - a) / np.hypot(*(b - a))
    inside = np.concatenate([q[0] for q in parts["v_darkwood"]])
    run = np.c_[inside[:, 0], -inside[:, 2]] @ along
    assert np.ptp(run) == pytest.approx(house["bay"], abs=0.01)
    floor = np.concatenate([q[0] for q in parts["v_slab"]])
    assert np.ptp(np.c_[floor[:, 0], -floor[:, 2]] @ along) > 4.0 and inside[:, 1].max() - floor[:, 1].max() > 2.0


def test_nothing_stands_across_the_garage_opening_but_an_unseen_wall():
    house = village.HOUSES["garage"]
    parts = village.building(Level(), house)
    shape = village.outline(house)
    back = (shape[3] - shape[0]) / house["deep"]
    start, wide = next(h[1:3] for h in house["holes"] if h[5] == village.BAY)
    low, high = house["out"] + start, house["out"] + start + wide
    for name in ("v_base", "v_bunder"):
        for piece in parts[name]:
            p = piece[0]
            run = (np.c_[p[:, 0], -p[:, 2]] - shape[0]) @ back
            front = abs((np.c_[p[:, 0], -p[:, 2]] - shape[0]) @ (shape[1] - shape[0])) / np.hypot(*(shape[1] - shape[0])) < house.get("over", 0.35) + 0.1
            if front.all():
                assert run.min() > high - 0.01 or run.max() < low + 0.01, name
    wall = np.concatenate([q[0] for q in parts[village.UNSEEN]])
    run = (np.c_[wall[:, 0], -wall[:, 2]] - shape[0]) @ back
    assert run.min() < low and run.max() > high and np.ptp(wall[:, 1]) > 2.5


def test_lower_roofs_do_not_cut_through_their_neighbours():
    north, west = (village.outline(village.HOUSES[name]) for name in ("white north", "white west"))
    g = np.linspace(0, 1, 9)
    inner = np.array([west[0] + (west[1] - west[0]) * u + (west[3] - west[0]) * v for u in g for v in g])
    under = inner[inside_polygon(inner, north)]
    heights = []
    for name, shape in (("white north", north), ("white west", west)):
        house = village.HOUSES[name]
        heights.append(village.roof_height(house, (under - shape[0]) @ (shape[3] - shape[0]) / house["deep"]))
    assert len(under) < 12 and (heights[1] < heights[0] - village.THICK - 0.05).all()
    low, lean = village.HOUSES["inn low"], village.HOUSES["inn lean-to"]
    ground = Level()
    assert village.floor(ground, lean) == village.floor(ground, low)
    shape, roof = village.outline(low), village.outline(lean)
    over = low.get("over", 0.35)
    along = (shape[3] - shape[0]) / low["deep"]
    out = np.array([-along[1], along[0]])
    off = (roof - shape[0]) @ out
    assert off.max() == pytest.approx(0.8, abs=0.02) and off.min() == pytest.approx(-over, abs=0.04)
    assert max(lean["high"]) + 0.05 < low["high"][0] - village.THICK


def test_the_brook_lies_in_the_lowest_ground_and_falls_downstream():
    ground = Valley()
    made = village.brook(ground)
    water = made["streamwater"][0].reshape(-1, 3, 3)
    middle = np.c_[water[:, 1, 0], -water[:, 1, 2]]
    assert ground.line.query(middle - village.CORNER)[0].max() < 0.5
    assert np.hypot(*np.diff(middle, axis=0).T).max() < 0.8
    level = water[:, 0, 1]
    assert (np.diff(level) < 0).all() and level[0] - level[-1] > 5.0
    assert np.ptp(water[:, :, 1], axis=1).max() == 0
    assert np.allclose(np.linalg.norm(water[:, 2] - water[:, 0], axis=1), 2.6, atol=0.01)
    assert np.allclose(level, ground.sample(*middle.T) + village.DEPTH, atol=0.1)
    bed = made["streambed"][0][:, 1].reshape(len(level), -1)
    assert (bed[:, [1, -2]] > level[:, None] + 0.1).all() and (bed[:, 3:-3] < level[:, None]).all() and (bed[:, [0, -1]] < level[:, None]).all()


def test_the_ground_is_cut_so_the_brook_is_never_buried():
    ground = Valley()
    found = village.stream(ground)
    middle = village.world(found["middle"])[4:-4]
    way = found["across"][4:-4]
    spots = np.concatenate([middle + way * d for d in (-7.0, -1.2, -0.5, 0.0, 0.5, 1.2, 7.0)])
    before = np.c_[spots, ground.sample(*spots.T)]
    after = village.channelled(ground, before)
    assert (after[:, 2] <= before[:, 2]).all()
    rows = after[:, 2].reshape(7, -1)
    assert np.array_equal(rows[[0, -1]], before[:, 2].reshape(7, -1)[[0, -1]])
    assert (rows[1:-1] < found["bed"][4:-4] - 0.3).all()
    s = np.arange(len(middle), dtype=float)
    road = type("Road", (), {"s": s, "centre": middle + way * 3.0, "right": middle + way * 4.5, "heights": np.full((len(s), 2), 400.0), "width": np.full(len(s), 3.0)})()
    kept = village.channelled(ground, before, road)[:, 2].reshape(7, -1)
    assert np.array_equal(kept[5], before[:, 2].reshape(7, -1)[5]) and np.array_equal(kept[1:4], rows[1:4])


def test_the_plaza_side_of_the_brook_is_a_stone_bank_up_to_the_ground():
    ground = Valley()
    found = village.stream(ground)
    made = village.brook(ground)
    face = made["v_kenchi_moss"][0]
    assert (face[:, 0] - village.CORNER[0]).min() > village.LINED - 3
    rows = face[:, 1].reshape(-1, 5)
    lined = found["lined"]
    assert np.allclose(rows[:, 0], found["bed"][lined] + 0.2) and (rows[:, -1] - rows[:, 0] > 1.5).all()
    top = np.c_[face[:, 0], -face[:, 2]].reshape(-1, 5, 2)[:, -1]
    assert np.allclose(ground.sample(*top.T), rows[:, -1], atol=0.45)
    kerb = made["concrete"][0]
    behind = np.c_[kerb[:, 0], -kerb[:, 2]]
    assert np.ptp(kerb[:, 1] - ground.sample(*behind.T)) > 1.2 and (kerb[:, 1] - ground.sample(*behind.T)).min() < -0.25
    slab = made[village.APRON][0]
    spots = np.c_[slab[:, 0], -slab[:, 2]]
    assert (slab[:, 1] >= ground.sample(*spots.T) - 1e-6).all() and (slab[:, 1] - ground.sample(*spots.T)).reshape(-1, 4)[:, 1:].max() < 0.05
    yard = village.world(np.array(village.YARDS[1][1]))
    water = made["streamwater"][0]
    assert not inside_polygon(np.c_[water[:, 0], -water[:, 2]], yard).any()


def test_forest_trees_stay_out_of_the_garden_and_the_brook():
    spots = village.world(np.array([(93.1, 50.3), (87.3, 47.3), (110.0, 87.6), (60.0, 100.0)]))
    assert village.occupied(spots, 0.8).tolist() == [True, True, True, False]


def test_the_fraud_notice_hangs_on_a_shelter_post():
    house = village.HOUSES["shelter"]
    a, b = np.array(house["a"]), np.array(house["b"])
    way = (b - a) / np.hypot(*(b - a))
    post = b + np.array([-way[1], way[0]]) * 0.3 - way * 0.2
    sign = corner.shelter_inside(Level())["v_phone"][0]
    middle = np.r_[sign[:, 0].mean(), -sign[:, 2].mean()]
    assert np.hypot(*(middle - post)) < 0.14


def test_one_burglar_notice_stands_at_the_corner():
    made = towndetail.warnings(Level())
    assert sum("v_thief_red" in group for group in made) == 1 and not any("v_thief" in group for group in made)


def test_the_lane_to_the_new_trail_is_closed_out_of_sight():
    rows = sideroad.load(Path(__file__).parents[1] / "data" / "sideroads.csv")
    lane = next(row for row in rows if row["name"].startswith("3528"))
    line = sideroad.middle(lane) - village.CORNER
    spot, turn, wide = next(row[1:] for row in corner.LANE_ENDS if row[0] == "3528")
    spot = np.array(spot)
    gap, k = cKDTree(line).query(spot)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    assert gap < 0.5 and run[k] > 45 and run[-1] - run[k] > 20
    made = corner.lane_end(Level(), spot, turn, wide)
    wall = made[corner.UNSEEN][0]
    assert np.ptp(wall[:, [0, 2]], axis=0).max() > 12 and np.ptp(wall[:, 1]) > 2
    middle = np.r_[wall[:, 0].mean(), -wall[:, 2].mean()]
    assert np.hypot(*(middle - spot)) < 1.0
    signs = made["sign_closed_small"][0]
    assert len(signs) == 8 and np.ptp(signs[:, [0, 2]], axis=0).max() > 1.2


def test_the_lane_into_the_hamlet_is_closed_behind_the_houses():
    rows = sideroad.load(Path(__file__).parents[1] / "data" / "sideroads.csv")
    lane = next(row for row in rows if row["name"].startswith("3486"))
    line = sideroad.middle(lane) - village.CORNER
    spot, turn, wide = next(row[1:] for row in corner.LANE_ENDS if row[0] == "3486")
    gap, k = cKDTree(line).query(np.array(spot))
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    assert gap < 0.6 and run[k] > 40 and run[-1] - run[k] > 12
    made = corner.lane_end(Level(), spot, turn, wide)
    wall = made[corner.UNSEEN][0]
    assert np.ptp(wall[:, [0, 2]], axis=0).max() > 8 and np.ptp(wall[:, 1]) > 2
    for name, house in village.HOUSES.items():
        assert not inside_polygon(np.c_[wall[:, 0], -wall[:, 2]], village.outline(house)).any(), name


def test_the_road_end_is_closed_by_an_unseen_wall_and_no_blocks():
    rows = landmarks.load(Path(__file__).parents[1] / "data" / "landmarks.csv")
    assert not [row for row in rows if row["kind"] == "barrier" and row["start"] > 3000]
    assert sum(row["kind"] == "trailside" and "sign_closed" in row["style"] and row["start"] > 3590 for row in rows) == 2

    s = np.arange(3500.0, 3603.0, 1.0)
    centre = np.c_[s - 3500.0, np.zeros(len(s))] + village.CORNER
    road = type("Road", (), {"s": s, "centre": centre, "left": centre + [0.0, 2.0], "right": centre - [0.0, 2.0]})()
    wall = corner.road_end(Level(), road)[corner.UNSEEN][0]
    assert wall[:, 0].mean() == pytest.approx(corner.ROAD_END[0] - 3500.0, abs=0.6)
    assert np.ptp(wall[:, 2]) > 20 and np.ptp(wall[:, 0]) < 0.5 and np.ptp(wall[:, 1]) > 3



def test_the_waypost_boards_sit_on_two_faces_of_the_post_at_a_right_angle():
    from wadatouge import corner

    class Flat:
        def put(self, points):
            return [np.array([x, 0.0, -y]) for x, y in points]

    p, _, n, _ = corner.waypost(Flat(), 0.0, 0.0, 0.0)["v_way"]
    way, right = corner.look(0.0), np.cross([0.0, 1.0, 0.0], corner.look(0.0))
    high = p[:, 1] > 1.0
    front, side = high & (abs(n @ way) > 0.9), high & (abs(n @ right) > 0.9)
    assert front.sum() == 4 and side.sum() == 4
    assert np.ptp(p[front] @ way) < 0.01 and np.ptp(p[front] @ right) == pytest.approx(0.6)
    assert np.ptp(p[side] @ right) < 0.01 and np.ptp(p[side] @ way) == pytest.approx(0.6)
    assert abs(p[side] @ right).min() >= 0.075 and (p[side] @ way).max() <= 0.1
    uv = corner.waypost(Flat(), 0.0, 0.0, 0.0)["v_way"][1]
    strip = ~high
    wide, tall = np.ptp(p[strip] @ right), np.ptp(p[strip, 1])
    assert np.ptp(uv[strip, 0]) * 256 / (np.ptp(uv[strip, 1]) * 448) == pytest.approx(wide / tall, rel=0.05)
    wood = corner.waypost(Flat(), 0.0, 0.0, 0.0)["v_eaves"][0]
    for seen, face in ((front, way), (side, right)):
        assert (p[seen] @ face).min() - (wood @ face).max() >= 0.005


def test_the_street_name_sign_at_the_fork_stands_along_the_road():
    import pickle
    from pathlib import Path

    from wadatouge import corner, village

    source = Path("cache/road.pkl")
    if not source.exists():
        pytest.skip("needs the built road")
    road = pickle.loads(source.read_bytes())
    x, y, degrees = corner.STREET_SIGN
    spot = np.array([x, y]) + village.CORNER
    i = int(np.hypot(*(road.centre - spot).T).argmin())
    along = road.centre[i + 3] - road.centre[i - 3]
    along /= np.hypot(*along)
    face = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])
    assert abs(face @ along) < 0.1 and face @ (road.centre[i] - spot) > 0


def test_the_ramp_beside_the_shelter_climbs_evenly_between_its_walls():
    at = village.ramp_line(step=0.1)[1]
    grid = [village.ramp_line(aside, step=0.1)[0] for aside in np.arange(-0.75, 0.8, 0.25)]
    rough = np.random.default_rng(3).uniform(328.0, 330.5, (len(grid), len(at)))
    made = village.sloped(np.c_[village.world(np.concatenate(grid)), rough.ravel()])[:, 2].reshape(rough.shape)
    kept = at < 9.0
    assert np.ptp(made[:, kept], axis=0).max() < 0.05
    rise = np.diff(made[:, kept].mean(0)) / 0.1
    assert rise.min() > -0.02 and rise.max() < 0.4
    assert made[:, kept].mean(0)[[0, -1]] == pytest.approx([327.94, 329.6], abs=0.05)


def test_the_ramp_is_paved_and_clear_of_the_pole_and_the_houses():
    paved = [np.array(shape) for look, shape in village.YARDS[-3:]]
    line, _ = village.ramp_line(start=0.2, end=10.5)
    assert np.any([village.inside_polygon(line, shape) for shape in paved], axis=0).all()
    edges = np.concatenate([village.ramp_line(aside)[0] for aside in (-0.8, 0.0, 0.8)])
    assert np.hypot(*(edges - np.array(village.POLES["inn"][:2])).T).min() > 0.17
    for name in ("south", "south wing", "inn", "shed"):
        assert not village.inside_polygon(edges, village.outline(village.HOUSES[name])).any(), name


def test_only_one_short_rail_stands_over_the_stream():
    rails = [r for r in landmarks.load("data/landmarks.csv") if r["style"] == "shortrail" and r["side"] == "left" and 1070 < r["start"] < 1100]
    assert [(r["start"], r["end"]) for r in rails] == [(1085.0, 1090.0)]


def test_the_coping_lies_on_the_stone_wall_and_the_fence_on_the_coping():
    from wadatouge import townwalls
    from wadatouge.grid import ORIGIN

    class Bank:
        def sample(self, x, y):
            line = village.world(dense_edge(np.array(village.COBBLE), 0.05))
            q = np.c_[np.ravel(x), np.ravel(y)]
            i = cKDTree(line).query(q)[1]
            way = np.gradient(line, axis=0)[i]
            right = way[:, 1] * (q - line[i])[:, 0] - way[:, 0] * (q - line[i])[:, 1] > 0
            return np.where(right, 330.0, 328.8)

    lines = {name: village.world([(0.0, y), (1.0, y), (2.0, y)]) for name, y in (("centre", 300.0), ("left", 301.0), ("right", 299.0))}
    road = type("Road", (), {**lines, "heights": np.full((3, 3), 300.0)})()
    _, top = townwalls.retaining(village.Ground(road, Bank(), ORIGIN), village.COBBLE, "stone", least=0.8, thick=0.5, batter=0.08, rough=0.012, seed=3)
    coping = townwalls.band(top)["v_wcoping"][0]
    crest = top["line"][:, 1]
    assert coping[:, 1].reshape(-1).min() <= crest.max() and abs(coping[:, 1].min() - (crest.min() - 0.01)) < 1e-6
    fence = townwalls.board_fence(townwalls.raised(top, 0.08)["line"], -top["back"][-1], "wood", 0.92)["wood"][0]
    assert fence[:, 1].min() < coping[:, 1].max()


def test_the_bank_does_not_poke_through_the_front_of_the_stone_wall():
    ground = type("Flat", (), {"sample": lambda self, x, y: np.full(np.shape(x), 328.8)})()
    line = village.world(dense_edge(np.array(village.COBBLE), 0.1))[20:-20]
    way = np.gradient(line, axis=0)
    way /= np.hypot(*way.T)[:, None]
    back = np.c_[way[:, 1], -way[:, 0]]
    road = type("Road", (), {"centre": village.world([(0.0, 300.0)]), "width": np.array([4.0])})()
    for beyond, high in ((-0.4, 328.85), (0.6, 328.85), (0.98, 331.0)):
        made = village.cleared(np.c_[line + back * beyond, np.full(len(line), 331.0)], village.COBBLE, ground, road)
        assert np.median(made[:, 2]) == pytest.approx(high)


@pytest.mark.parametrize("name", village.STAIRS)
def test_the_stone_steps_climb_evenly_and_stay_clear_of_the_houses(name):
    spec = village.STAIRS[name]
    steps = village.stair_steps(spec)
    assert steps[0][2] == pytest.approx(spec["low"]) and steps[-1][3] == pytest.approx(spec["high"])
    assert all(0.1 < high - low < 0.25 for _, _, low, high in steps)
    assert all(0.15 < np.hypot(*(far.mean(0) - near.mean(0))) < 0.6 for near, far, _, _ in steps)
    corners = np.concatenate([np.array(spec["left"]), np.array(spec["right"])])
    for house, shape in village.HOUSES.items():
        assert not village.inside_polygon(corners, village.outline(shape)).any(), house
    assert min(np.hypot(*(corners - np.array(p[:2])).T).min() for p in village.POLES.values()) > 0.5


@pytest.mark.parametrize("name", village.STAIRS)
def test_the_ground_stays_under_the_stone_steps(name):
    steps = village.stair_steps(village.STAIRS[name])
    middle = village.world(np.array([(near + far).mean(0) / 2 for near, far, _, _ in steps]))
    made = village.stepped(np.c_[middle, np.full(len(middle), 400.0)])
    assert (made[:, 2] < np.array([high for *_, high in steps]) - 0.1).all()
    away = np.array([[*village.world([(60.0, 60.0)])[0], 400.0]])
    assert village.stepped(away)[0, 2] == 400.0


def test_the_fence_leaves_the_steps_open_and_carries_a_tiled_roof():
    from wadatouge import townwalls
    lane, road = townwalls.lane_part(), townwalls.road_part()
    gate = np.array([village.STAIRS["house"][side][0] for side in ("left", "right")])
    spots = gate[0] + (gate[1] - gate[0]) * np.linspace(0.2, 0.8, 7)[:, None]
    for line in (lane, road):
        q = dense_edge(line, 0.1)
        assert cKDTree(q).query(spots)[0].min() > 0.4
    path = np.c_[np.arange(0, 6.1, 0.5), np.zeros(13), np.zeros(13)]
    made = townwalls.board_fence(path, np.array([0.0, 0.0, 1.0]), "wood", 0.92, roof=(0.72, 0.17), cap="tile", gap=0.2)
    assert made["tile"][0][:, 1].max() == pytest.approx(1.29, abs=0.01)
    assert made["tile"][0][:, 1].min() > made["wood"][0][:, 1].max() - 0.16


def test_the_side_lane_is_paved_clear_of_the_walls_and_houses():
    lane = np.array(village.alley_strip())
    q = dense_edge(np.array([*lane, lane[0]]), 0.2)
    for name, house in village.HOUSES.items():
        assert not village.inside_polygon(q, village.outline(house)).any(), name
    assert not village.inside_polygon(dense_edge(np.array(village.ALLEY_WALL), 0.2), lane).any()


def test_the_bank_wall_turns_the_corner_without_entering_the_ramp():
    from wadatouge import townwalls
    x = np.arange(60.0, 140.0, 0.5)
    right = village.world(np.c_[x, 55.7 + (x - 100.35) * 0.58])
    lines = {"right": right, "left": right + [-2.0, 3.5]}
    road = type("Road", (), {**lines, "s": np.full(len(x), 3550.0)})()
    q = dense_edge(townwalls.bank_line(road), 0.1)
    assert not village.inside_polygon(q, np.array(village.ramp_strip(-village.RAMP_HALF, village.RAMP_HALF))).any()
    assert np.hypot(*np.diff(q, axis=0).T).max() < 0.2
    assert cKDTree(q).query(village.ramp_line(*townwalls.RAMP_WALL)[0])[0].max() < 0.1


def test_the_fence_roof_is_mitred_at_a_corner():
    from wadatouge import townwalls
    path = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [2.0, 0, 1.0], [2.0, 0, 2.0]])
    made = townwalls.board_fence(path, np.array([0.0, 0.0, -1.0]), "wood", 0.92, roof=(0.72, 0.17), cap="tile", gap=0.2, bends=(2,))
    tile = made["tile"][0]
    ridge = tile[tile[:, 1] > tile[:, 1].max() - 1e-6]
    assert np.abs(ridge - [2.012, tile[:, 1].max(), -0.012]).max(1).min() < 0.01
    assert tile[:, 0].max() == pytest.approx(2.372, abs=0.01) and tile[:, 2].min() == pytest.approx(-0.372, abs=0.01)


def test_the_side_lane_is_smooth_across_and_climbs_steadily():
    a, b = np.array(village.ALLEY)
    long = np.hypot(*(b - a))
    way = (b - a) / long
    side = np.array([way[1], -way[0]])

    class Hill:
        def sample(self, x, y):
            gap = np.c_[x, y] - village.world(a)
            return 320 + 0.12 * (gap @ way) + np.where(gap @ side < 0.2, 1.2, 0.0)

    ahead, aside = (g.ravel() for g in np.meshgrid(np.arange(1.0, long - 0.5, 0.5), (-0.5, 0.5, 1.6)))
    spots = village.world(a + ahead[:, None] * way + aside[:, None] * side)
    made = village.smoothed(np.c_[spots, Hill().sample(*spots.T)], Hill())
    assert made[:, 2] == pytest.approx(320 + 0.12 * ahead, abs=0.05)
    away = np.array([[*village.world([(60.0, 60.0)])[0], 400.0]])
    assert village.smoothed(away, Hill())[0, 2] == 400.0


def test_the_side_lane_is_paved_up_to_the_stone_wall():
    a, b = np.array(village.ALLEY)
    way = (b - a) / np.hypot(*(b - a))
    side = np.array([way[1], -way[0]])
    beside_wall = np.array([a + way * at + side * aside for at, aside in ((2.5, -1.1), (5.0, -1.2), (8.5, -1.35))])
    assert village.inside_polygon(beside_wall, np.array(village.alley_strip())).all()


def test_smoothing_the_side_lane_never_moves_the_ground_at_the_road_edge():
    a, b = np.array(village.ALLEY)
    way = (b - a) / np.hypot(*(b - a))
    side = np.array([way[1], -way[0]])
    along = np.linspace(-6.0, 6.0, 25)[:, None]
    edge = village.world(a + way * 0.3) + side * along
    road = type("Road", (), {"s": along[:, 0] + 6.0, "right": edge, "left": edge - way * 4.0})()

    class Hill:
        def sample(self, x, y):
            return np.full(np.shape(x), 320.0)

    spots = np.vstack([edge, edge + way * 1.5])
    made = village.smoothed(np.c_[spots, np.full(len(spots), 321.0)], Hill(), road)[:, 2].reshape(2, -1)
    assert np.allclose(made[0], 321.0)
    assert made[1].min() == pytest.approx(320.0, abs=0.01)
