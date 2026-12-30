from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_road import synthetic

from wadatouge import lettering, passhouse, summit, walls
from wadatouge.mesh import dense_edge, inside_polygon, inside_road
from wadatouge.road import extract_road
from wadatouge.track import LAYOUTS, layout_nodes

ZERO = (0.0, 0.0)


@pytest.fixture(scope="module")
def roads():
    dem, line, *_ = synthetic(5.0, 0.0)
    short = extract_road(dem, line)
    return short, summit.extend(short)


def test_the_road_goes_on_past_the_pass_without_moving_the_course(roads):
    short, long = roads
    assert long.s[0] < -45 and long.s[-1] == pytest.approx(short.s[-1], abs=0.6)
    tail = long.centre[-len(short.centre) :]
    far = short.s > summit.EASE
    assert np.allclose(tail[far], short.centre[far])
    assert np.hypot(*(tail - short.centre).T).max() < 1.6
    assert np.abs(np.diff(long.heights, axis=0)).max() < 0.12
    assert np.hypot(*np.diff(long.centre, axis=0).T).max() < 0.7


def test_going_past_the_pass_keeps_both_edges_where_they_were_measured(roads):
    short = roads[0]
    lop = replace(short, left=short.left + (short.left - short.right) * 0.2)
    long = summit.extend(lop)
    n, far = len(short.centre), short.s > summit.EASE
    middle = (lop.left + lop.right) / 2
    fixed = summit.extend(replace(lop, centre=middle))
    assert np.allclose(fixed.left[-n:][far], lop.left[far]) and np.allclose(fixed.right[-n:][far], lop.right[far])
    assert np.allclose(long.s[-n:][far], short.s[far])


def test_buildings_and_stones_leave_the_road_free(roads):
    road = roads[1]
    for make in (passhouse.teahouse, passhouse.monument, summit.kerbs, passhouse.toilet, passhouse.trail):
        p = np.concatenate([q[0] for q in make(road, ZERO).values()])
        assert not inside_road(road, np.c_[p[:, 0], -p[:, 2]]).any(), make.__name__


def test_the_closed_gate_spans_the_road(roads):
    road = roads[1]
    p = np.concatenate([q[0] for q in summit.pass_gate(road, ZERO).values()])
    i = np.argmin(abs(road.s + summit.GATE_AT))
    way = road.centre[i] - road.centre[i + 2]
    across = np.array([-way[1], way[0]]) / np.hypot(*way)
    reach = (np.c_[p[:, 0], -p[:, 2]] - road.centre[i]) @ across
    assert reach.min() < -road.width[i] / 2 and reach.max() > road.width[i] / 2
    assert 4.8 < p[:, 1].max() - road.heights[i].mean() < 5.2


def test_downhill_cars_wait_in_the_car_park_with_a_free_way_out(roads):
    road = roads[1]
    nodes = {n.name: n.matrix for n in layout_nodes(road, LAYOUTS["downhill"] | {"start": 40, "finish": 230}, ZERO)}
    lot = next(p for p in summit.pads(road) if p["name"] == "lot")
    solid = np.concatenate([q[0] for f in (passhouse.teahouse, summit.kerbs) for q in f(road, ZERO).values()])
    solid = np.c_[solid[:, 0], -solid[:, 2]]
    cars = []
    for i in range(4):
        m = nodes[f"AC_PIT_{i}"]
        at, way = np.array([m[3, 0], -m[3, 2]]), np.array([m[2, 0], -m[2, 2]])
        assert summit.covered(at[None], [lot]).all()
        assert 0.2 < m[3, 1] - lot["z"] < 1.0
        u, v = np.meshgrid(np.linspace(-2.45, 2.45, 21), np.linspace(-1.0, 1.0, 9))
        cars.append(at + (u.reshape(-1, 1) * way + v.reshape(-1, 1) * [-way[1], way[0]]) / np.hypot(*way))
        assert summit.covered(cars[-1], [lot]).all()
        trip = at + way * np.arange(0, 12, 0.25)[:, None]
        gap = np.hypot(*(trip[:, None] - solid[None]).transpose(2, 0, 1)).min()
        assert gap > 1.2
        assert inside_road(road, at[None] + way * np.arange(5, 30, 0.5)[:, None]).any()
    for a, b in combinations(cars, 2):
        assert np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min() > 0.8


def test_every_picture_can_become_a_texture(monkeypatch):
    plain = lettering.ImageFont.load_default(10)
    monkeypatch.setattr(lettering.ImageFont, "truetype", lambda *_, **__: plain)
    made = walls.summit_pictures("any")
    for name, p in made.items():
        assert all(n & (n - 1) == 0 for n in p.size), name


def test_the_teahouse_opens_towards_the_road(roads):
    road = roads[1]
    made = passhouse.teahouse(road, ZERO)
    near = {}
    assert "nobori" not in made
    for name in ("teasign", "bluewall"):
        p = made[name][0]
        near[name] = np.hypot(road.centre[:, None, 0] - p[:, 0], road.centre[:, None, 1] + p[:, 2]).min(0).mean()
    assert near["teasign"] < near["bluewall"] - 2


def test_the_monument_faces_the_teahouse_across_the_road(roads):
    road = roads[1]
    p, _, n, t = passhouse.monument(road, ZERO)["stele"]
    house = summit.world(road, np.mean(summit.HOUSE, axis=0))
    to_house = house - np.array([p[:, 0].mean(), -p[:, 2].mean()])
    facing = np.array([n[0, 0], -n[0, 2]])
    assert facing @ to_house / np.hypot(*to_house) > 0.8
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (face @ n[0] > 0).all()
    assert np.ptp(p[:, 1]) == pytest.approx(1.87, abs=0.05)


def test_the_manhole_lies_on_the_road(roads):
    road = roads[1]
    p, _, _, t = summit.manhole(road, ZERO)["manhole"]
    assert inside_road(road, np.c_[p[1:, 0], -p[1:, 2]]).all()
    assert (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] > 0).all()


def test_gravel_edges_cut_the_ground_cleanly(roads):
    road = roads[1]
    low, high = np.min([g.min(0) for g in summit.gravel(road)], axis=0) - 3, np.max([g.max(0) for g in summit.gravel(road)], axis=0) + 3
    x, y = np.meshgrid(np.arange(low[0], high[0], 0.7), np.arange(low[1], high[1], 0.7))
    points = np.c_[x.ravel(), y.ravel(), 0.01 * x.ravel()]
    i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    tris = np.r_[np.c_[a, b, c], np.c_[a, c, d]]

    def area(p, t):
        e, f = p[t[:, 1], :2] - p[t[:, 0], :2], p[t[:, 2], :2] - p[t[:, 0], :2]
        return e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]

    cut, parts = summit.trimmed(road, points, tris)
    assert len(parts) > len(tris) and (area(cut, parts) > 0).all()
    assert area(cut, parts).sum() == pytest.approx(area(points, tris).sum())
    assert np.allclose(cut[:, 2], 0.01 * cut[:, 0])
    for shape in summit.gravel(road):
        inside = inside_polygon(cut[:, :2][parts].mean(1), shape)
        edge = cKDTree(dense_edge(np.vstack([shape, shape[:1]]), 0.05)).query(cut[:, :2])[0]
        away = np.where(inside_polygon(cut[:, :2], shape), -edge, edge)[parts]
        assert (away[inside].max(1) > 0.1).mean() < 0.03 and (away[~inside].min(1) < -0.1).mean() < 0.03


def test_the_low_wall_has_an_opening_and_the_forest_way_runs_out_of_sight(roads):
    road = roads[1]
    start, middle, end = summit.beside(road, *summit.WALL_GAP, 0.45)
    blocks = summit.kerbs(road, ZERO)["concrete"][0]
    local = (np.c_[blocks[:, 0], -blocks[:, 2]] - summit.frame(road)[0]) @ np.array(summit.frame(road)[1:3]).T
    reach = [np.hypot(*(local - at).T).min() for at in (start, middle, end)]
    assert reach[0] < 0.4 and reach[2] < 0.4 and reach[1] > 1.5
    flat, _, rise, _, (gate, last, *_) = summit.lane()
    assert last == len(flat) - 1 and np.hypot(*np.diff(flat, axis=0).T).sum() > 55
    way = np.diff(flat, axis=0)
    assert np.degrees(np.arccos(way[gate] @ way[-1] / np.hypot(*way[gate]) / np.hypot(*way[-1]))) > 60
    assert (np.diff(rise[gate:]) > -1e-3).all()
    names = [pad["name"] for pad in summit.benches(road)]
    assert "gate board" in names and any(n.startswith("forest hollow") for n in names)


def test_the_small_stone_is_three_quarters_of_the_big_one_with_its_rope_on_the_face(roads):
    road = roads[1]
    made = passhouse.small_stone(road, ZERO)
    p, _, n, t = made["sutra"]
    assert np.ptp(p[:, 1]) == pytest.approx(1.42, abs=0.06)
    big = passhouse.monument(road, ZERO)["stele"][0]
    assert 0.7 < np.ptp(p[:, 1]) / np.ptp(big[:, 1]) < 0.82
    a, b, c = (p[t[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    assert ((face * n[t].mean(1)).sum(1) > 0).all()
    volume = (a * np.cross(b, c)).sum() / 6
    assert 0.1 < volume < 0.3
    rope = np.concatenate([q[0] for q in made["rope"]])
    level = rope[:, 1] - p[:, 1].min()
    assert 0.75 < level.min() and level.max() < 1.15
    for q in rope[::40]:
        assert np.linalg.norm(p - q, axis=1).min() < 0.25


def test_the_small_stone_base_is_not_undercut_at_the_ground(roads):
    road = roads[1]
    p = passhouse.small_stone(road, ZERO)["cobble"][0][0]
    level = p[:, 1] - summit.frame(road)[3]
    out = np.hypot(*(p[:, [0, 2]] - p[:, [0, 2]].mean(0)).T)
    assert out[level < 0.16].max() > 0.93 * out.max()
    assert level.min() < 0.05
