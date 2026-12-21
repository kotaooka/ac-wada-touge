import numpy as np
import pytest
from test_road import synthetic

from wadatouge.road import extract_road
from wadatouge.roadside import (
    RAIL_TOP,
    guardrail,
    kept,
    kerb,
    left_open,
    seen_rails,
    spans,
    valley_side,
)


@pytest.fixture(scope="module")
def flat_road():
    dem, line, *_ = synthetic(4.0, 0.0)
    return extract_road(dem, line), dem


def test_valley_side_is_where_the_ground_falls_away(flat_road):
    road, dem = flat_road
    drop = valley_side(road, dem)
    inner = slice(40, -40)
    assert drop["right"][inner].mean() > 0.95
    assert drop["left"][inner].mean() < 0.05


def test_spans_drop_short_pieces_and_join_small_gaps():
    s = np.arange(0, 100, 0.5)
    flag = np.zeros(len(s), bool)
    flag[20:80] = True
    flag[50:54] = False
    flag[150:153] = True
    assert spans(s, flag, shortest=8, gap=5) == [(10.0, 39.5)]


def test_guardrail_stays_beside_the_road_at_the_right_height(flat_road):
    road, dem = flat_road
    parts = guardrail(road, dem, "left", 30, 130, origin=(0.0, 0.0))
    beam = parts["rail"][0]
    assert RAIL_TOP == pytest.approx(0.78, abs=0.08)
    i = np.argmin(np.hypot(road.centre[:, 0][None] - beam[:, :1], road.centre[:, 1][None] + beam[:, 2:]), axis=1)
    height = beam[:, 1] - road.heights[i, -1]
    assert height.max() == pytest.approx(RAIL_TOP, abs=0.12)
    away = np.hypot(road.centre[i, 0] - beam[:, 0], road.centre[i, 1] + beam[:, 2]) - road.width[i] / 2
    assert away.min() > 0.05 and away.max() < 1.0


def test_kerb_is_low_and_stays_off_the_road(flat_road):
    road, _ = flat_road
    p = kerb(road, "right", 60, 100, origin=(0.0, 0.0))[0]
    gap = np.hypot(road.centre[:, None, 0] - p[:, 0], road.centre[:, None, 1] + p[:, 2])
    i = gap.argmin(0)
    assert (gap.min(0) > road.width[i] / 2 - 0.02).all()
    assert 0.1 < (p[:, 1] - road.heights[i, 0]).max() < 0.3


def test_seen_rails_override_the_guess_from_the_ground():
    s = np.arange(0, 100, 1.0)
    guess = {"left": np.zeros(100, bool), "right": np.ones(100, bool)}
    rows = [
        {"kind": "rail", "start": 10, "end": 20, "side": "left"},
        {"kind": "norail", "start": 40, "end": 60, "side": "right"},
    ]
    out = seen_rails(s, guess, rows)
    assert np.flatnonzero(out["left"]).tolist() == list(range(10, 21))
    assert np.flatnonzero(~out["right"]).tolist() == list(range(40, 61))
    assert guess["right"].all()


def test_rail_posts_stand_in_the_kerb_where_there_is_one(flat_road):
    from wadatouge import hardware
    from wadatouge.roadside import KERB, KERB_OUT, rail_line

    road, _ = flat_road
    rows = [{"kind": "kerb", "side": "left", "start": 60, "end": 100}]
    path, _, base = rail_line(road, "left", 30, 130, (0.0, 0.0), rows)
    i = np.argmin(np.hypot(road.centre[:, 0][None] - path[:, :1], road.centre[:, 1][None] + path[:, 2:]), axis=1)
    away = np.hypot(road.centre[i, 0] - path[:, 0], road.centre[i, 1] + path[:, 2]) - road.width[i] / 2
    inside = (road.s[i] > 62) & (road.s[i] < 98)
    post = away[inside] + hardware.POST_BACK
    assert (post - hardware.POST_RADIUS > KERB_OUT - KERB[2, 0]).all() and (post + hardware.POST_RADIUS < KERB_OUT - KERB[3, 0]).all()
    assert (away[inside] - hardware.BEAM_DEEP > KERB_OUT).all()
    assert base[inside].min() == pytest.approx(KERB[2, 1]) and base[road.s[i] < 55].max() == 0
    assert abs(np.diff(away)).max() < 0.1


def test_kerb_ends_are_closed(flat_road):
    road, _ = flat_road
    points, _, _, tris = kerb(road, "right", 60, 100, origin=(0.0, 0.0))
    for section in (points[:6], points[-6:]):
        at_end = (np.linalg.norm(points[:, None] - section[None], axis=2) < 1e-6).any(1)
        flat = at_end[tris].all(1)
        assert flat.sum() >= 8
        assert np.ptp(points[tris[flat]].reshape(-1, 3)[:, 1]) > 0.5


def test_a_short_rail_that_is_written_down_is_kept():
    s = np.arange(0, 100, 0.5)
    flag = np.zeros(len(s), bool)
    flag[20:80] = True
    rows = [
        {"kind": "norail", "side": "right", "start": 30.0, "end": 34.0, "style": ""},
        {"kind": "rail", "side": "right", "start": 34.5, "end": 39.5, "style": "short"},
    ]
    gap = left_open(s, "right", rows)
    assert spans(s, flag, shortest=8, gap=5, open_at=gap) == [(10.0, 29.5)]
    assert spans(s, flag, shortest=8, gap=5, open_at=gap, keep=kept(s, "right", rows)) == [(10.0, 29.5), (34.5, 39.5)]
    assert not kept(s, "left", rows).any()


def test_a_kink_row_bends_the_rail_at_one_sharp_corner(flat_road):
    from wadatouge.roadside import rail_line

    road, _ = flat_road
    plain, _, _ = rail_line(road, "left", 30, 130, (0.0, 0.0), ())
    rows = [{"kind": "rail", "start": 60, "end": 80, "side": "left", "style": "kink", "size": "70;2"}]
    bent, facing, _ = rail_line(road, "left", 30, 130, (0.0, 0.0), rows)
    moved = np.linalg.norm(bent - plain, axis=1)
    assert moved.max() == pytest.approx(2.0, abs=0.1)
    assert moved[:25].max() < 1e-9 and moved[-40:].max() < 1e-9
    turn = np.linalg.norm(np.diff(bent, 2, axis=0), axis=1)[np.flatnonzero(moved > 1e-9)[1:-1] - 1]
    assert turn.max() > 0.3 and (turn > 0.01).sum() == 1
    assert np.allclose(np.linalg.norm(facing, axis=1), 1)
