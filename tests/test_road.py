import numpy as np
import pytest

from wadatouge.grid import Raster
from wadatouge.road import (
    Road,
    bridge_edge,
    calm_surface,
    ease_jolts,
    extract_road,
    flipped,
    unfolded,
)

CELL = 0.25


def synthetic(width, offset, crossfall=0.03, grade=0.10, noise=0.015):
    rng = np.random.default_rng(1)
    east = np.arange(0, 320, CELL) + CELL / 2
    north = np.arange(120, 0, -CELL) - CELL / 2
    e, n = np.meshgrid(east, north)
    centre = 60 + 12 * np.sin(e / 30)
    slope = 12 / 30 * np.cos(e / 30)
    t = (n - centre) / np.sqrt(1 + slope**2)
    half = width / 2
    along = grade * e
    z = along + crossfall * t
    z = np.where(t > half, along + crossfall * half + (t - half) * 1.2, z)
    z = np.where(t < -half, along - crossfall * half + (t + half) * 0.9, z)
    z = z + rng.normal(0, noise, z.shape)
    x = np.arange(20, 300, 10.0)
    line = np.c_[x, 60 + 12 * np.sin(x / 30) + offset]
    return Raster(z.astype(np.float32), 0.0, 120.0, CELL), line, crossfall, grade


@pytest.mark.parametrize("width", [3.0, 4.5, 6.0])
def test_width_is_recovered_within_a_quarter_metre(width):
    dem, line, *_ = synthetic(width, offset=1.5)
    road = extract_road(dem, line)
    inner = slice(40, -40)
    assert abs(np.median(road.width[inner]) - width) < 0.25
    assert np.percentile(np.abs(road.width[inner] - width), 90) < 0.5


def test_centre_moves_from_a_wrong_start_line_onto_the_road():
    dem, line, *_ = synthetic(4.0, offset=2.5)
    road = extract_road(dem, line)
    mid = road.centre[40:-40]
    assert np.percentile(np.abs(mid[:, 1] - (60 + 12 * np.sin(mid[:, 0] / 30))), 95) < 0.4


def test_surface_height_matches_the_true_plane():
    dem, line, _crossfall, grade = synthetic(4.0, offset=1.0)
    road = extract_road(dem, line)
    z = road.surface(np.array([0.5]))[40:-40, 0]
    true = grade * road.centre[40:-40, 0]
    assert np.percentile(np.abs(z - true), 95) < 0.05


def test_left_and_right_follow_the_direction_of_travel():
    dem, line, *_ = synthetic(4.0, offset=0.0)
    road = extract_road(dem, line)
    assert (road.left[40:-40, 1] > road.right[40:-40, 1]).all()


def test_gap_in_the_elevation_data_is_bridged_and_listed():
    dem, line, *_ = synthetic(4.0, offset=0.0)
    dem.array[:, 600:632] = np.nan
    road = extract_road(dem, line)
    assert np.isfinite(road.surface(np.linspace(0, 1, 5))).all()
    assert road.filled.any() and not road.filled.all()


def test_start_line_nine_metres_off_is_still_recovered():
    dem, line, *_ = synthetic(4.0, offset=0.0)
    far = line.copy()
    far[12:16, 1] += 8.5
    road = extract_road(dem, far)
    mid = road.centre[40:-40]
    assert np.abs(mid[:, 1] - (60 + 12 * np.sin(mid[:, 0] / 30))).max() < 0.6


def shake(heights, step, speed=50 / 3.6):
    bend = np.gradient(np.gradient(heights, step, axis=0), step, axis=0)[20:-20]
    return np.std(bend * speed**2 / 9.81, axis=0).max()


def test_short_bumps_are_calmed_but_hills_and_crossfall_stay():
    rng = np.random.default_rng(5)
    s = np.arange(0, 400, 0.5)
    f = np.linspace(0, 1, 17)
    true = 3 * np.sin(s / 30)[:, None] + 0.25 * np.sin(s / 25)[:, None] * (f - 0.5)
    rough = true + rng.normal(0, 0.012, true.shape)
    calm = calm_surface(rough, 0.5)
    assert shake(rough - true, 0.5) > 0.5
    assert shake(calm - true, 0.5) < 0.06
    assert np.abs(calm - true)[20:-20].max() < 0.03


def test_bank_caught_at_the_edge_does_not_lift_the_road():
    z = np.zeros((300, 17))
    z[140:150, 14:] = 1.4
    assert np.abs(calm_surface(z, 0.5)).max() < 0.13


def test_a_lone_hump_is_eased_and_the_rest_is_left_alone():
    s = np.arange(0, 300, 0.5)
    slope = np.repeat((-0.1 * s)[:, None], 17, axis=1)
    hump = 0.09 * np.exp(-(((s - 150) / 2.5) ** 2))[:, None]
    z = slope + hump
    eased = ease_jolts(z, 0.5)
    jolt = np.abs(np.gradient(np.gradient(eased, 0.5, axis=0), 0.5, axis=0)) * (50 / 3.6) ** 2 / 9.81
    assert jolt.max() < 0.2
    assert np.array_equal(eased[s < 120], z[s < 120]) and np.array_equal(eased[s > 180], z[s > 180])
    assert np.abs(eased - slope).max() < 0.09


def test_a_yard_beside_the_road_is_cut_off_where_told():
    dem, line, *_ = synthetic(5.0, 0.0)
    plain = extract_road(dem, line)
    i, j = 80, 120
    swollen = plain.left.copy()
    way = (plain.left - plain.right) / plain.width[:, None]
    swollen[i:j] += way[i:j] * 3 * np.sin(np.linspace(0, np.pi, j - i))[:, None]
    mended = bridge_edge(plain.centre, swollen, plain.s[i] - 2, plain.s[j] + 2)
    assert np.hypot(*(mended - plain.left).T).max() < 0.3
    assert np.hypot(*(swollen - plain.left).T).max() > 2.5
    flat = bridge_edge(plain.centre, swollen, plain.s[i], plain.s[j], straight=True)[i : j + 1]
    assert np.allclose(np.diff(flat, n=2, axis=0), 0, atol=1e-9)


def test_a_folded_edge_is_straightened_and_the_rest_of_the_road_is_untouched():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    assert not flipped(road)["any"].any()
    i = len(road.s) // 2
    bent = road.right.copy()
    bent[i : i + 6] = bent[i : i + 6][::-1]
    folded = Road((road.left + bent) / 2, road.left, bent, road.heights, road.filled, road.start, road.top, road.along)
    assert flipped(folded)["right"].any()
    made = unfolded(folded)
    assert not flipped(made)["any"].any()
    changed = np.flatnonzero((made.right != folded.right).any(1))
    assert i - 12 < changed.min() and changed.max() < i + 18
    assert np.array_equal(made.left, folded.left) and np.array_equal(made.heights, folded.heights) and np.array_equal(made.s, folded.s)
    assert np.array_equal(made.centre, (made.left + made.right) / 2)
    same = unfolded(road)
    assert np.array_equal(same.right, road.right) and np.array_equal(same.left, road.left)
