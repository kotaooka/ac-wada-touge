from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from wadatouge import hardware, roadend, sideroad, village
from wadatouge.mesh import dense_edge

SIDES = sideroad.load(Path(__file__).parents[1] / "data" / "sideroads.csv")


class Level:
    origin = (0.0, 0.0)

    def put(self, points, lift=0.0):
        p = np.asarray(points, float)
        return np.stack([p[..., 0], np.full(p.shape[:-1], lift), -p[..., 1]], -1)


class Valley(Level):
    def __init__(self):
        self.line = cKDTree(dense_edge(np.array(village.BROOK, float), 0.1))
        self.dem = type("Surface", (), {"raw": self})()

    def sample(self, east, north):
        p = np.c_[east, north] - village.CORNER
        return 330.0 - 0.05 * p[:, 0] + np.minimum(self.line.query(p)[0], 4.0) * 0.8


def plan(part):
    return np.c_[part[0][:, 0], -part[0][:, 2]]


def test_the_road_past_the_end_is_red_with_a_line_on_each_edge():
    lane = roadend.path(SIDES)
    made = roadend.paving(Level(), lane)
    red = plan(made["v_redpave"][0])
    gap = cKDTree(red).query(lane["line"])[0]
    assert gap.max() < 0.6 and lane["run"][-1] > 40
    wide = np.linalg.norm(red.reshape(len(lane["line"]), -1, 2)[:, 0] - red.reshape(len(lane["line"]), -1, 2)[:, -1], axis=1)
    assert np.allclose(wide, lane["half"] * 2 - 0.3, atol=0.01)
    assert len(made["mark_line"]) == 2
    for line, side in zip(made["mark_line"], (-1, 1), strict=True):
        clear = lane["run"] >= roadend.LINE_FROM
        off = ((plan(line).reshape(-1, 2, 2).mean(1) - lane["line"][clear]) * lane["left"][clear]).sum(1)
        assert np.allclose(off, side * (lane["half"] - 0.3), atol=0.02)


def test_a_green_rail_follows_the_outside_of_the_bend():
    lane = roadend.path(SIDES)
    first, then = lane["line"][20] - lane["line"][0], lane["line"][-1] - lane["line"][20]
    assert first[0] * then[1] - first[1] * then[0] < 0
    made = roadend.green_rail(Level(), lane)
    assert len(made[roadend.LIME]) == 6 and len(made["paint_white"]) > 15
    long = [beam for beam in made[roadend.LIME] if len(beam[0]) > 400]
    assert len(long) == 2
    tops = []
    for beam in long:
        spots = plan(beam)
        k = cKDTree(lane["line"]).query(spots)[1]
        off = ((spots - lane["line"][k]) * lane["left"][k]).sum(1)
        assert off.min() > lane["half"] + 0.3 and off.max() < lane["half"] + 0.6
        assert lane["run"][k].min() < roadend.RAIL_FROM + 1 and lane["run"][k].max() > roadend.RAIL_TO - 1
        assert np.ptp(beam[0][:, 1]) < hardware.BEAM_HIGH + 0.01
        tops.append(beam[0][:, 1].max())
    assert abs(tops[0] - tops[1]) > hardware.BEAM_HIGH and min(tops) - hardware.BEAM_HIGH > 0.25
    caps = np.array([post[0][:, 1].max() for post in made["paint_white"]])
    assert (caps > max(tops) + 0.1).all()


def test_the_paving_rides_evenly_over_a_rough_road():
    lane = roadend.path(SIDES)

    class Rough(Level):
        def put(self, points, lift=0.0):
            p = super().put(points, lift)
            p[..., 1] += 0.04 * np.sin(p[..., 0] * 3.1) * np.cos(p[..., 2] * 2.3)
            return p

    ground = Rough()
    offsets, heights = roadend.surface(ground, lane)
    raw = ground.put(roadend.across(lane, offsets))[..., 1]
    assert (heights >= raw - 0.01).all() and (heights - raw).max() < 0.12
    assert abs(np.diff(heights, 2, axis=0)).max() < abs(np.diff(raw, 2, axis=0)).max() / 4


def test_the_speed_sign_faces_the_cars_coming_down():
    lane = roadend.path(SIDES)
    made = roadend.limit(Level(), lane)
    face = made["round_30"][0]
    k = int(np.searchsorted(lane["run"], roadend.SIGN_30[0]))
    back = lane["line"][0] - lane["line"][k]
    normal = face[2][0]
    assert np.array([normal[0], -normal[2]]) @ back / np.hypot(*back) > 0.9
    assert 2.0 < face[0][:, 1].min() and ((plan(face).mean(0) - lane["line"][k]) @ lane["left"][k]) > lane["half"] + 1


def test_the_parking_has_bays_and_two_white_rails_behind_them():
    ground = Valley()
    lane = roadend.path(SIDES)
    s = np.arange(3500.0, 3603.0)
    road = type("Road", (), {"s": s, "left": np.c_[s - 3400.0, np.full(len(s), 40.0)] + village.CORNER})()
    made = roadend.bays(ground, lane, road)
    found = village.stream(ground)
    rail = np.concatenate([plan(p) for p in made["rail"]])
    d, k = cKDTree(found["middle"]).query(rail)
    assert (d > found["sides"][-1]["top"][k] + 0.2).all() and d.max() < found["sides"][-1]["top"][k].max() + 1.2
    assert rail[:, 0].min() < roadend.WHITE_RAILS[0][0] + 1 and rail[:, 0].max() > roadend.WHITE_RAILS[1][1] - 1
    hole = (roadend.WHITE_RAILS[0][1] + roadend.WHITE_RAILS[1][0]) / 2
    assert abs(rail[:, 0] - hole).min() > 0.2
    assert len(made["mark_line"]) >= roadend.BAYS[2]
    kerb = cKDTree(lane["line"] + lane["left"] * lane["half"])
    for line in made["mark_line"]:
        ends = plan(line).reshape(-1, 2, 2).mean(1)
        assert kerb.query(ends)[0].min() > 0.7
        assert np.hypot(*(ends[-1] - ends[0])) > 2.0
