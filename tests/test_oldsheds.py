from types import SimpleNamespace

import numpy as np
import pytest

from wadatouge import build, oldsheds
from wadatouge.road import Road
from wadatouge.track import SURFACES

ZERO = np.zeros(2)


@pytest.fixture(scope="module")
def road():
    x = np.arange(0, 3400.0, 0.5)
    centre = np.c_[x, 0 * x]
    return Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.tile(400 - 0.09 * x[:, None], (1, 17)), np.zeros(len(x), bool), along=x)


def test_the_sheds_are_sound_and_stand_where_the_survey_has_them(road):
    made = [*oldsheds.gather(road, ZERO).items(), *oldsheds.eaves(road, ZERO).items()]
    points = np.concatenate([part[0] for _, part in made])
    for name, (p, uv, n, t) in made:
        assert len(p) == len(uv) == len(n) and t.max() < len(p) and np.isfinite(p).all() and np.isfinite(uv).all(), name
    assert 3287.5 < points[:, 0].min() and points[:, 0].max() < 3301.0


def test_only_the_eaves_reach_over_the_road(road):
    for name, (p, *_) in oldsheds.eaves(road, ZERO).items():
        height = p[:, 1] - np.interp(p[:, 0], road.s, road.heights[:, 0])
        over = -p[:, 2] > -2.0 + 0.02
        assert over.any() and height[over].min() > 1.6, name
    for name, (p, *_) in oldsheds.gather(road, ZERO).items():
        assert (-p[:, 2]).max() < -2.0 + 0.02, name


def test_a_tall_car_does_not_run_into_the_eaves(road, monkeypatch):
    parts = [("works/v_oldwood#0", "v_oldwood", oldsheds.gather(road, ZERO)["v_oldwood"])]
    parts += [(f"eaves/{name}#0", name, part) for name, part in oldsheds.eaves(road, ZERO).items()]
    monkeypatch.setattr(build, "sources", lambda *args: parts)
    made = [m for m in build.objects(road, [])[1] if m.name[0] == "1"]
    assert any(m.material == "v_oldwood" for m in made)
    assert max((-np.asarray(m.points)[:, 2]).max() for m in made) < -2.0 + 0.02


def test_the_gravel_floor_is_gravel_and_no_name_can_be_read_as_two_surfaces(road, monkeypatch):
    parts = [(f"works/{name}#0", name, part) for name, part in oldsheds.gather(road, ZERO).items()]
    monkeypatch.setattr(build, "sources", lambda *args: parts)
    made = [m for m in build.objects(road, [])[1] if m.name[0] == "1"]
    keys = [row[0] for row in SURFACES] + ["WALL"]
    for m in made:
        assert len([key for key in keys if key in m.name.upper()]) == 1, m.name
    floor = [m for m in made if m.material == "v_gravel"]
    assert floor and all(m.name.startswith("1GRAVEL") and m.normals()[:, 1].min() > 0.9 for m in floor)


def test_the_gravel_floor_lies_just_above_bumpy_ground(road):
    def bumpy(east, north):
        return 400 - 0.09 * np.asarray(east) + 0.1 * np.sin(2 * np.asarray(east)) * np.cos(2 * np.asarray(north))

    ground = SimpleNamespace(dem=SimpleNamespace(sample=bumpy), origin=ZERO)
    p, _, n, t = oldsheds.gather(road, ZERO, ground)["v_gravel"]
    middle = p[t].mean(1)
    above = np.concatenate([p, middle])
    gap = above[:, 1] - bumpy(above[:, 0], -above[:, 2])
    assert 0.01 < gap.min() and gap.max() < 0.03
    assert n[:, 1].min() > 0.9
    flat = oldsheds.gather(road, ZERO)["v_gravel"][0]
    assert np.allclose([p[:, 0].min(), p[:, 0].max(), p[:, 2].min(), p[:, 2].max()], [flat[:, 0].min(), flat[:, 0].max(), flat[:, 2].min(), flat[:, 2].max()])


def test_the_roofs_follow_the_measured_heights():
    assert oldsheds.lean_roof(4.0, -0.75) == pytest.approx(2.2, abs=0.06)
    assert oldsheds.lean_roof(4.0, 1.75) == pytest.approx(1.77, abs=0.06)
    assert oldsheds.gable_roof(7.2, -1.0) == pytest.approx(1.89, abs=0.06)
    assert oldsheds.gable_roof(7.2, 2.0) == pytest.approx(1.99, abs=0.06)
    assert oldsheds.gable_roof(10.0, 0.75) == pytest.approx(2.27, abs=0.06)
