from types import SimpleNamespace

import numpy as np

from wadatouge import pads, seat, surface
from wadatouge.scenery import spar


class Tilted:
    def sample(self, east, north):
        return np.asarray(east, float) * 0.2


def far_road():
    x = np.arange(500.0, 541.0, 10.0)
    return SimpleNamespace(centre=np.c_[x, x * 0 + 500], width=x * 0 + 4, left=np.c_[x, x * 0 + 502], right=np.c_[x, x * 0 + 498])


def test_a_pad_is_cut_where_the_ground_is_high_and_filled_where_it_is_low():
    x, y = np.meshgrid(np.arange(-10.0, 10.5, 0.5), np.arange(-10.0, 10.5, 0.5))
    points = np.c_[x.ravel(), y.ravel(), x.ravel() * 0.5]
    shape = np.array([(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)])
    made = surface.lowered(far_road(), points, [{"polygon": shape, "z": 0.0, "fill": 1.0}])
    inside = (abs(points[:, 0]) <= 2) & (abs(points[:, 1]) <= 2)
    assert np.allclose(made[inside, 2], -0.04)
    far = abs(points[:, 0]) > 9
    assert np.allclose(made[far, 2], points[far, 2])
    cut_only = surface.lowered(far_road(), points, [{"polygon": shape, "z": 0.0}])
    low = inside & (points[:, 0] < -0.5)
    assert np.allclose(cut_only[low, 2], points[low, 2])


def test_spots_in_or_beside_a_footprint_are_found():
    shape = np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)])
    spots = np.array([(2.0, 1.0), (4.6, 1.0), (5.5, 1.0), (-0.5, -0.5), (2.0, 4.2)])
    assert pads.beside(spots, [shape], 1.0).tolist() == [True, True, False, True, False]


def test_a_gate_steps_down_a_slope_with_level_rails():
    def leaf(x0, x1):
        return np.array([(x0, -0.3, 0.0), (x1, -0.3, 0.0), (x0, 0.1, 0.0), (x1, 0.1, 0.0), (x0, 1.8, 0.0), (x1, 1.8, 0.0)])

    made = {"paint_green": (np.vstack([leaf(-1.8, -0.04), leaf(0.04, 1.8)]), None, None, None)}
    p = seat.settled(made, Tilted(), "greengate", origin=(0.0, 0.0))["paint_green"][0]
    for part in (p[:6], p[6:]):
        assert np.ptp(part[2:4, 1]) < 1e-9 and np.ptp(part[4:, 1]) < 1e-9
        ground = part[:, 0] * 0.2
        assert (part[2:, 1] >= ground[2:] - 1e-9).all() and (part[:2, 1] <= ground[:2] - 0.29).all()
    assert p[6:, 1].max() > p[:6, 1].max()


def test_a_level_spar_is_round_in_height():
    points = spar([[0.0, 1.0, 0.0], [2.0, 1.0, 0.0]], 0.1, 8)[0]
    assert np.isclose(np.ptp(points[:, 1]), 0.2) and np.isclose(np.ptp(points[:, 2]), 0.2)


def test_a_pad_does_not_fill_ground_it_is_told_to_keep():
    x, y = np.meshgrid(np.arange(-10.0, 10.5, 0.5), np.arange(-10.0, 10.5, 0.5))
    points = np.c_[x.ravel(), y.ravel(), np.full(x.size, -3.0)]
    shape = np.array([(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)])
    pad = {"polygon": shape, "z": 0.0, "fill": 3.0, "keep": lambda spots: spots[:, 0] > 2.6}
    made = surface.lowered(far_road(), points, [pad])
    kept = points[:, 0] > 2.6
    assert np.allclose(made[kept, 2], -3.0)
    banked = (points[:, 0] < -2.6) & (points[:, 0] > -3.6) & (abs(points[:, 1]) < 2)
    assert (made[banked, 2] > -2.0).all()


def test_a_house_floor_is_not_raised_through_the_front_of_a_wall():
    x, y = np.meshgrid(np.arange(-6.0, 6.5, 0.5), np.arange(-6.0, 6.5, 0.5))
    low = np.c_[x.ravel(), y.ravel(), np.full(x.size, -3.0)]
    shape = np.array([(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)])
    pad = {"polygon": shape, "z": 0.0, "fill": 3.0, "keep": lambda spots: spots[:, 0] > 1.2}
    made = surface.lowered(far_road(), low, [pad])
    front = low[:, 0] > 1.2
    assert np.allclose(made[front, 2], -3.0)
    assert np.allclose(made[(abs(low[:, 0]) <= 1.0) & (abs(low[:, 1]) <= 2), 2], -0.04)
    high = np.c_[low[:, :2], np.full(len(low), 2.0)]
    cut = surface.lowered(far_road(), high, [pad])
    assert np.allclose(cut[front & (low[:, 0] <= 2) & (abs(low[:, 1]) <= 2), 2], -0.04)
