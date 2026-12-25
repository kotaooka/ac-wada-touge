import numpy as np
import pytest
from test_road import synthetic
from test_village import Level

from wadatouge import roadworks, signs, summit, towndetail, village
from wadatouge.road import extract_road

ZERO = (0.0, 0.0)


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(5.0, 0.0)
    return extract_road(dem, line)


def made(road, name, monkeypatch):
    if name == "overhead":
        return signs.overhead(road, 60, "left", origin=ZERO)["steel"]
    if name == "camera":
        monkeypatch.setattr(roadworks, "CAMERA", (60.0, roadworks.CAMERA[1]))
        return roadworks.camera_post(road, ZERO)["steel"]
    if name == "awning":
        return towndetail.valance(Level())["v_oldwood_up"]
    return summit.pass_gate(road, ZERO)["steel"]


@pytest.mark.parametrize("name", ["overhead", "camera", "awning", "gate"])
def test_level_and_falling_bars_are_round_and_face_outwards(monkeypatch, road, name):
    p, _, n, t = made(road, name, monkeypatch)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    area = np.linalg.norm(face, axis=1)
    out = (face * n[t].mean(1)).sum(1) / np.maximum(area, 1e-12)
    assert (out[area > 1e-8] > 0.5).all()


def test_the_arms_of_the_awning_end_on_the_wall_below_it():
    ground = Level()
    house = village.HOUSES["inn"]
    a, b, _, d = ground.put(village.outline(house))[:, [0, 2]]
    along, back = (b - a) / np.linalg.norm(b - a), (d - a) / np.linalg.norm(d - a)
    p = towndetail.valance(ground)["v_oldwood_up"][0]
    low = p[p[:, 1] < p[:, 1].min() + 0.05][:, [0, 2]] - a
    across, deep = low @ along, low @ back
    assert across.min() > 0.35 and across.max() < np.linalg.norm(b - a) - 0.35
    assert np.ptp(across) > 4
    assert abs(deep - house["out"]).max() < 0.06
