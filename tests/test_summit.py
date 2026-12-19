from dataclasses import replace

import numpy as np
import pytest
from test_road import synthetic

from wadatouge import lettering, passhouse, summit, walls
from wadatouge.mesh import inside_road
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


def test_downhill_cars_start_in_the_car_park_with_a_free_way_out(roads):
    road = roads[1]
    nodes = {n.name: n.matrix for n in layout_nodes(road, LAYOUTS["downhill"] | {"start": 40, "finish": 230}, ZERO)}
    lot = next(p for p in summit.pads(road) if p["name"] == "lot")
    solid = np.concatenate([q[0] for f in (passhouse.teahouse, summit.kerbs) for q in f(road, ZERO).values()])
    solid = np.c_[solid[:, 0], -solid[:, 2]]
    places = []
    for i in range(4):
        m = nodes[f"AC_START_{i}"]
        at, way = np.array([m[3, 0], -m[3, 2]]), np.array([m[2, 0], -m[2, 2]])
        places.append(at)
        assert summit.covered(at[None], [lot]).all()
        assert 0.2 < m[3, 1] - lot["z"] < 1.0
        trip = at + way * np.arange(0, 12, 0.25)[:, None]
        gap = np.hypot(*(trip[:, None] - solid[None]).transpose(2, 0, 1)).min()
        assert gap > 1.2
        assert inside_road(road, at[None] + way * np.arange(5, 30, 0.5)[:, None]).any()
    apart = [np.hypot(*(a - b)) for k, a in enumerate(places) for b in places[:k]]
    assert min(apart) > 2.8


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
    for name in ("nobori", "teasign", "bluewall"):
        p = made[name][0]
        near[name] = np.hypot(road.centre[:, None, 0] - p[:, 0], road.centre[:, None, 1] + p[:, 2]).min(0).mean()
    assert max(near["nobori"], near["teasign"]) < near["bluewall"] - 2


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
