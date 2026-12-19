import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from wadatouge import corner, facades, towndetail, village
from wadatouge.mesh import inside_polygon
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
