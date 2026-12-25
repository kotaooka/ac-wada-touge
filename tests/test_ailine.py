import configparser
import os
import pickle
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_road import synthetic
from test_track import SHORT

from wadatouge import ailine
from wadatouge.aispline import (
    EXTRA,
    POINT,
    Spline,
    nearest_grid,
    parse,
    read_ai,
    serialise,
)
from wadatouge.grid import ORIGIN
from wadatouge.mesh import dense_edge, inside_road, road_meshes
from wadatouge.road import extract_road
from wadatouge.track import LAYOUTS, spawn_spots, write_track

TRACKS = Path(os.environ.get("AC_GAME", "missing")) / "content" / "tracks"
SHIPPED = [
    "magione/ai/fast_lane.ai",
    "magione/ai/pit_lane.ai",
    "imola/ai/fast_lane.ai",
    "ks_drag/drag400/ai/fast_lane.ai",
    "trento-bondone/ai/fast_lane.ai",
]
COURSE = Path("cache/road.pkl")


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(4.0, 0.0)
    return extract_road(dem, line)


@pytest.fixture(scope="module", params=["downhill", "uphill"])
def lane(road, request):
    layout = SHORT[request.param]
    return layout, ailine.fast_lane(road, layout, spawn_spots(road, layout, (0.0, 0.0))[0], (0.0, 0.0))


def plane(position, origin=(0.0, 0.0)):
    return np.c_[position[:, 0] + origin[0], origin[1] - position[:, 2]]


def test_record_sizes_match_the_file_format():
    assert POINT.itemsize == 20
    assert EXTRA.itemsize == 72
    assert EXTRA.names.index("radius") == 4 and EXTRA.fields["normal"][1] == 36 and EXTRA.fields["grade"][1] == 68


@pytest.mark.parametrize("kind", ["grid", "flag only", "no flag"])
def test_a_written_spline_reads_back_the_same(tmp_path, kind):
    rng = np.random.default_rng(4)
    points = np.zeros(40, POINT)
    points["position"] = rng.normal(0, 30, (40, 3))
    points["length"], points["id"] = np.arange(40) * 1.5, np.arange(40)
    extra = np.frombuffer(rng.normal(0, 1, (40, 18)).astype("<f4").tobytes(), EXTRA).copy()
    made = Spline(points, extra, nearest_grid(points["position"]) if kind == "grid" else None, kind != "no flag")
    data = serialise(made)
    assert len(data) >= 16 + 40 * 92 + 4 + (0 if kind == "no flag" else 4)
    back = parse(data)
    assert serialise(back) == data
    assert np.array_equal(back.points, points) and np.array_equal(back.extra, extra)
    assert (back.grid is not None) == (kind == "grid") and back.flagged == (kind != "no flag")
    for cut in (10, 16 + 40 * 20 + 2, len(data) - 3):
        with pytest.raises(ValueError):
            parse(data[:cut])
    with pytest.raises(ValueError):
        parse(b"\x03" + data[1:])


def test_grid_cells_list_the_nearest_points_first():
    points = np.zeros((300, 3), np.float32)
    points[:, 0] = np.arange(300) * 1.5
    grid = nearest_grid(points)
    assert grid.highest[0] == pytest.approx(448.5 + 350) and grid.lowest[2] == -350 and grid.highest[1] == 0
    assert len(grid.cells) == 114 and len(grid.cells[0]) == 70
    column = int((150 + 350) / 10)
    cell = grid.cells[column][35]
    assert len(cell) == 10 and abs(points[cell[0], 0] - 155) <= 0.75
    assert set(cell) == set(range(cell.min(), cell.min() + 10))


@pytest.mark.skipif(not TRACKS.is_dir(), reason="needs AC_GAME to point at Assetto Corsa")
@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_splines_survive_a_round_trip_byte_for_byte(name):
    if not (TRACKS / name).exists():
        pytest.skip("this track is not installed")
    data = (TRACKS / name).read_bytes()
    made = parse(data)
    assert serialise(made) == data
    assert len(made.points) == len(made.extra) > 100
    assert np.array_equal(made.points["id"], np.arange(len(made.points)))
    assert (np.diff(made.points["length"]) > 0).all()
    inner = made.extra[1:-1]
    assert np.abs(np.linalg.norm(inner["forward"], axis=1) - 1).max() < 1e-3 or not inner["forward"].any()


@pytest.mark.skipif(not (TRACKS / "magione/ai/fast_lane.ai").exists(), reason="needs AC_GAME to point at Assetto Corsa")
def test_meaning_of_the_fields_matches_a_shipped_spline():
    made = read_ai(TRACKS / "magione/ai/fast_lane.ai")
    position = made.points["position"].astype(float)
    grid = nearest_grid(made.points["position"])
    assert np.array_equal(grid.highest, made.grid.highest) and np.array_equal(grid.lowest, made.grid.lowest)
    same = [np.array_equal(a, b) for mine, theirs in zip(grid.cells, made.grid.cells, strict=True) for a, b in zip(mine, theirs, strict=True)]
    assert np.mean(same) > 0.99
    back = position - np.roll(position, 1, 0)
    gap = np.linalg.norm(back, axis=1)
    assert np.median(np.abs(made.extra["length"] - gap)) < 1e-4
    assert np.median(np.linalg.norm(made.extra["forward"] - back / gap[:, None], axis=1)) < 1e-4
    assert np.abs(made.extra["grade"] - made.extra["forward"][:, 1]).max() < 1e-3
    radius, direction = ailine.turning(np.concatenate([position[-1:], position, position[:1]]))
    ratio = made.extra["radius"] / radius[1:-1]
    assert np.percentile(ratio, 5) > 0.99 and np.percentile(ratio, 95) < 1.01
    assert np.mean(direction[1:-1] == made.extra["direction"]) > 0.99
    side = np.cross(made.extra["forward"], made.extra["normal"])[:, 1] * made.extra["direction"]
    assert np.corrcoef(side, made.extra["camber"])[0, 1] > 0.95
    tight = np.argmin(made.extra["radius"])
    assert (made.extra["side_right"][tight] < made.extra["side_left"][tight]) == (made.extra["direction"][tight] < 0)


def bending(right, left, g):
    p = right + g[:, None] * (left - right)
    before, after = ailine.bend(p)
    k = 2 * ((p[2:] - p[1:-1]) / after[:, None] - (p[1:-1] - p[:-2]) / before[:, None]) / (before + after)[:, None]
    return (np.hypot(*k.T) ** 2 * (before + after) / 2).sum()


def test_racing_line_uses_the_width_and_keeps_its_margin(road):
    for sign in (1, -1):
        _, right, left, _ = ailine.travel(road, sign)
        width = np.hypot(*(left - right).T)
        low, high = ailine.corridor(width)
        f = ailine.racing_line(road, sign)
        assert (f >= low - 1e-9).all() and (f <= high + 1e-9).all()
        assert (f * width >= np.minimum(ailine.MARGIN, width / 2) - 1e-6).all()
        assert ((1 - f) * width >= np.minimum(ailine.MARGIN, width / 2) - 1e-6).all()
        assert f.max() - f.min() > 0.15

        assert bending(right, left, f) < 0.9 * bending(right, left, np.full(len(f), 0.5))


def test_narrow_road_keeps_the_line_in_the_middle():
    low, high = ailine.corridor(np.array([2.0, 2.6, 4.0, 10.0]))
    assert low[0] == high[0] == 0.5
    assert low[1] == high[1] == 0.5 and low[2] == pytest.approx(0.4) and high[3] == pytest.approx(0.84)
    low, high = ailine.corridor(np.array([3.0, 6.0]), np.array([1.9, 1.9]), np.array([1.6, 1.6]))
    assert low[0] == high[0] == pytest.approx(1.9 / 3.5) and low[1] == pytest.approx(1.9 / 6) and high[1] == pytest.approx(1 - 1.6 / 6)


def surface_height(course, origin, position):
    corners = np.concatenate([m.points[m.triangles] for m in road_meshes(course, origin)])
    found = cKDTree(corners.mean(1)[:, [0, 2]]).query(position[:, [0, 2]], k=80)[1]
    out = np.full(len(position), np.nan)
    for k in range(found.shape[1]):
        a, b, c = (corners[found[:, k], j] for j in range(3))
        u, v, w = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]], position[:, [0, 2]] - a[:, [0, 2]]
        area = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
        area = np.where(np.abs(area) < 1e-12, 1e-12, area)
        s = (w[:, 0] * v[:, 1] - v[:, 0] * w[:, 1]) / area
        t = (u[:, 0] * w[:, 1] - w[:, 0] * u[:, 1]) / area
        hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6) & np.isnan(out)
        out[hit] = (a[:, 1] + s * (b - a)[:, 1] + t * (c - a)[:, 1])[hit]
    return out


def test_every_point_lies_on_the_driven_surface(road, lane):
    _, made = lane
    position = made.points["position"].astype(float)
    height = surface_height(road, (0.0, 0.0), position)
    assert np.isfinite(height).all()
    assert np.abs(position[:, 1] - height).max() < 0.03
    assert np.abs(np.linalg.norm(np.diff(position, axis=0), axis=1) - ailine.STEP).max() < 0.1


def test_line_keeps_further_from_a_wall(road):
    span = [("left", float(road.s[150]), float(road.s[450]))]
    assert ailine.hard_sides([{"kind": "wall", "side": "left", "start": 1.0, "end": 2.0}, {"kind": "mirror", "side": "left", "start": 1.0, "end": 2.0}], [("right", 3, 4, "x")]) == [("left", 1.0, 2.0), ("right", 3, 4)]
    for sign in (1, -1):
        _, right, left, _ = ailine.travel(road, sign)
        width = np.hypot(*(left - right).T)
        free, walled = ailine.racing_line(road, sign), ailine.racing_line(road, sign, hard=span)
        to_wall = (1 - walled if sign > 0 else walled) * width
        inner = slice(180, 420) if sign > 0 else slice(len(width) - 420, len(width) - 180)
        assert (to_wall[inner] >= np.minimum(ailine.MARGIN + ailine.HARD, width[inner] / 2) - 0.02).all()
        assert np.abs(walled - free)[inner].max() > 0.02
    layout = SHORT["downhill"]
    spot = spawn_spots(road, layout, (0.0, 0.0))[0]
    plain = ailine.fast_lane(road, layout, spot, (0.0, 0.0)).extra
    tight = ailine.fast_lane(road, layout, spot, (0.0, 0.0), hard=[("left", -1e9, 1e9), ("right", -1e9, 1e9)]).extra
    assert np.median((plain["side_left"] + plain["side_right"]) - (tight["side_left"] + tight["side_right"])) == pytest.approx(0, abs=0.05)


def test_line_keeps_as_far_as_asked_from_one_side(road):
    span = [("left", float(road.s[150]), float(road.s[450]), 0.9)]
    for sign in (1, -1):
        _, right, left, _ = ailine.travel(road, sign)
        width = np.hypot(*(left - right).T)
        f = ailine.racing_line(road, sign, hard=span)
        to_left = (1 - f if sign > 0 else f) * width
        inner = slice(180, 420) if sign > 0 else slice(len(width) - 420, len(width) - 180)
        assert (to_left[inner] >= np.minimum(ailine.MARGIN + 0.9 - ailine.RELAX, width[inner] / 2) - 0.02).all()
    doubled = ailine.margins(road, 1, [*span, ("left", float(road.s[150]), float(road.s[450]))])
    assert np.allclose(doubled, ailine.margins(road, 1, span))


@pytest.mark.skipif(not COURSE.exists(), reason="実測の道が無い")
def test_line_leaves_room_for_the_sign_outside_the_hairpin():
    course = pickle.loads(COURSE.read_bytes())
    near = (course.s > 1623) & (course.s < 1630)
    for sign in (1, -1):
        f = ailine.racing_line(course, sign, hard=ailine.AWAY)
        to_left = (1 - f if sign > 0 else f[::-1]) * course.width
        assert to_left[near].min() > 2.6


def test_ideal_line_is_a_closed_loop_that_returns_under_the_road(road, lane):
    layout, made = lane
    tail = ailine.beyond(road, layout, made, (0.0, 0.0))
    shown = ailine.ideal_line(made, tail)
    n = len(made.points)
    there = made.points["position"].astype(float)
    position = shown.points["position"].astype(float)
    assert len(position) == 2 * n + 4 * ailine.RAMP - 2
    assert np.abs(position[:n, [0, 2]] - there[:, [0, 2]]).max() < 1e-4
    lift = position[:n, 1] - there[:, 1]
    assert lift.min() >= ailine.SHOWN - 1e-4 and lift.max() < 0.4
    gap = np.linalg.norm(np.diff(np.concatenate([position, position[:1]]), axis=0), axis=1)
    assert gap.min() > 1.0 and gap.max() < 1.8
    back = position[n + 2 * ailine.RAMP - 1 : 2 * n + 2 * ailine.RAMP - 1]
    assert np.abs(back[::-1] - there + [0, ailine.UNDER, 0]).max() < 1e-3
    assert (position[2 * n + 2 * ailine.RAMP - 1 :, 1] < there[0, 1] - 0.05).all()
    near = np.argmin(np.hypot(*(road.centre - plane(there[-1:])).T))
    if 40 < near < len(road.centre) - 40:
        assert inside_road(road, plane(tail), near=80).all()
        ramp = position[n : n + 2 * ailine.RAMP - 1]
        assert (ramp[:, 1] < surface_height(road, (0.0, 0.0), ramp) - 0.05).all()
    assert np.array_equal(shown.extra[1 : n - 1][["speed", "gas", "brake", "side_left", "side_right"]], made.extra[1 : n - 1][["speed", "gas", "brake", "side_left", "side_right"]])
    assert (np.diff(shown.points["length"]) > 0).all() and np.array_equal(shown.points["id"], np.arange(len(position)))
    assert max(cell.max() for column in shown.grid.cells for cell in column) < n
    assert np.abs(np.linalg.norm(shown.extra["forward"], axis=1) - 1).max() < 1e-4
    assert (shown.extra["radius"] >= 1).all() and np.abs(shown.extra["length"][1:] - gap[:-1]).max() < 1e-3
    assert serialise(parse(serialise(shown))) == serialise(shown)


def test_shown_line_is_lifted_over_a_crest():
    x = np.arange(0, 150, 1.5)
    hill = np.c_[x, 5 - 0.002 * (x - 75) ** 2 * (np.abs(x - 75) < 20) - 0.8 * (np.abs(x - 75) >= 20), 0 * x]
    up = ailine.raised(hill)[:, 1] - hill[:, 1]
    assert up[5] == pytest.approx(ailine.SHOWN, abs=0.01) and up[50] > ailine.SHOWN + 0.04
    chord = (hill[47, 1] + hill[54, 1]) / 2 + (up[47] + up[54]) / 2
    assert chord > hill[50, 1]


def test_hints_lower_the_grip_everywhere_and_more_before_sharp_bends(lane):
    _, made = lane
    read = configparser.ConfigParser()
    read.read_string(ailine.hints(made))
    assert read["DANGER_0"]["LEFT"] == "1.0" and read["DANGER_0"]["RIGHT"] == "1.0" and read["DANGER_0"]["END"] == "1"
    assert [name for name in read.sections() if name.startswith(("HINT", "BRAKEHINT"))] == ["HINT_0", "BRAKEHINT_0"]
    assert float(read["HINT_0"]["VALUE"]) == 0.85 and float(read["BRAKEHINT_0"]["VALUE"]) == 0.8
    assert float(read["HINT_0"]["START"]) == 0 and float(read["HINT_0"]["END"]) == 1
    sharp = made.extra.copy()
    sharp["radius"][60:70] = 6.0
    sharp["speed"][60:70] = 7.0
    read = configparser.ConfigParser()
    read.read_string(ailine.hints(Spline(made.points, sharp)))
    total = made.points["length"][-1]
    names = [name for name in read.sections() if name.startswith("HINT_")]
    assert names == [f"HINT_{k}" for k in range(len(names))] and len(names) == 3
    assert float(read["HINT_1"]["VALUE"]) == 0.7 and float(read["BRAKEHINT_1"]["VALUE"]) == 0.65
    assert float(read["HINT_0"]["VALUE"]) == float(read["HINT_2"]["VALUE"]) == 0.85
    assert float(read["HINT_1"]["START"]) == pytest.approx((made.points["length"][60] - 50) / total, abs=1e-3)
    assert float(read["HINT_1"]["END"]) == pytest.approx(made.points["length"][69] / total, abs=1e-3)
    assert float(read["HINT_0"]["END"]) == float(read["HINT_1"]["START"]) and float(read["HINT_2"]["START"]) == float(read["HINT_1"]["END"])
    caps = [read[name] for name in read.sections() if name.startswith("MAXSPEED_")]
    assert 1 <= len(caps) <= 2
    for cap in caps:
        assert float(cap["START"]) * total <= made.points["length"][69] and float(cap["END"]) * total >= made.points["length"][60]
        assert 20 <= float(cap["VALUE"]) <= ailine.TOP * 3.6


def test_slow_stretch_caps_the_line_and_the_hints_and_brakes_before_it(road, lane):
    layout = {**lane[0], "slow": ()}
    spot = spawn_spots(road, layout, (0.0, 0.0))[0]
    made = ailine.fast_lane(road, layout, spot, (0.0, 0.0))
    middle = sorted((layout["start"], layout["finish"]))
    low, high = middle[0] + 0.5 * (middle[1] - middle[0]), middle[0] + 0.6 * (middle[1] - middle[0])
    calm = {**layout, "slow": ((low, high, 22.0),)}
    slow = ailine.fast_lane(road, calm, spot, (0.0, 0.0))
    assert np.allclose(slow.points["position"], made.points["position"])
    cap = ailine.slowed(road, calm, slow.points["position"], (0.0, 0.0))
    inside = np.isfinite(cap)
    assert 0.6 * (high - low) < inside.sum() * ailine.STEP < 1.6 * (high - low)
    speed, before = slow.extra["speed"] * 3.6, made.extra["speed"] * 3.6
    assert before[inside].max() > 23 and speed[inside].max() < 22.01
    first = int(np.flatnonzero(inside)[0])
    drop = np.diff((speed[: first + 1].astype(float) / 3.6) ** 2) / 2 / ailine.STEP
    assert drop.min() > -ailine.BRAKE - ailine.GRAVITY * 0.2
    assert (speed <= before + 0.01).all()
    read = configparser.ConfigParser()
    read.read_string(ailine.hints(slow, cap))
    length = slow.points["length"].astype(float)
    spans = sorted((float(read[n]["START"]), float(read[n]["END"]), float(read[n]["VALUE"])) for n in read.sections() if n.startswith("MAXSPEED_"))
    assert all(a[1] <= b[0] + 1e-5 for a, b in pairwise(spans))
    for k in np.flatnonzero(inside)[1:-1]:
        assert next(v for a, b, v in spans if a <= length[k] / length[-1] <= b) == 22
    for kind, low in (("HINT_", 0.5), ("BRAKEHINT_", 0.45)):
        names = [n for n in read.sections() if n.startswith(kind)]
        parts = [(float(read[n]["START"]), float(read[n]["END"]), float(read[n]["VALUE"])) for n in names]
        assert names == [f"{kind}{k}" for k in range(len(names))]
        assert parts[0][0] == 0 and parts[-1][1] == 1 and all(a[1] == b[0] and a[2] != b[2] for a, b in pairwise(parts))
        held = [(a, b) for a, b, v in parts if v == low]
        begin, end = np.flatnonzero(inside)[[0, -1]]
        assert held == [(pytest.approx(max(length[begin] - 50, 0) / length[-1], abs=1e-4), pytest.approx(length[end] / length[-1], abs=1e-4))]
    assert ailine.hints(made) == ailine.hints(made, ailine.slowed(road, layout, made.points["position"], (0.0, 0.0)))


def test_shipped_slow_stretches_lie_inside_the_timed_run():
    for touched in (853, 1350, 1624, 2424):
        assert any(start < touched - 8 and touched < end for start, end, _ in LAYOUTS["downhill"]["slow"])
    for layout in LAYOUTS.values():
        ends = sorted((layout["start"], layout["finish"]))
        for start, end, kmh in layout.get("slow", ()):
            assert ends[0] <= start < end <= ends[1] and 20 <= kmh <= 45


def test_speed_drops_over_a_crest():
    grade = np.r_[np.full(40, 0.1), np.linspace(0.1, -0.1, 14), np.full(40, -0.1)]
    cap = ailine.heave(grade, np.full(len(grade), 1.5))
    assert cap[47] < 19 and cap[5] > 100 and cap[-5] > 100
    dip = ailine.heave(-grade, np.full(len(grade), 1.5))
    assert dip[47] > cap[47]


def test_points_run_forward_along_the_road_inside_its_edges(road, lane):
    layout, made = lane
    points, extra = made.points, made.extra
    assert points["length"][0] == 0 and (np.diff(points["length"]) > 1.0).all() and (np.diff(points["length"]) < 1.6).all()
    assert np.array_equal(points["id"], np.arange(len(points)))
    assert len(extra) == len(points)
    flat = plane(points["position"])
    assert inside_road(road, flat, near=80).all()
    assert layout["sign"] * np.diff(flat[:, 0]).min() > 0
    spot = spawn_spots(road, layout, (0.0, 0.0))[0][0]
    assert np.hypot(*(points["position"][0, [0, 2]] - spot[[0, 2]])) < 0.01
    past = layout["finish"] + layout["sign"] * 20
    near = np.argmin(np.hypot(*(road.centre - flat[-1]).T))
    assert layout["sign"] * (road.s[near] - past) > 0


def test_sides_are_positive_and_add_up_to_the_road_width(road, lane):
    _, made = lane
    extra = made.extra
    assert (extra["side_left"] > 0.9).all() and (extra["side_right"] > 0.9).all()
    flat = plane(made.points["position"])
    near = np.array([np.argmin(np.hypot(*(road.centre - p).T)) for p in flat[12:-2]])
    total = (extra["side_left"] + extra["side_right"])[12:-2]
    assert np.abs(total - road.width[near]).max() < 0.3
    for name, edge in (("side_left", road.left), ("side_right", road.right)):
        if lane[0]["sign"] < 0:
            edge = road.right if name == "side_left" else road.left
        reach = np.hypot(*(edge[near] - flat[12:-2]).T)
        assert np.abs(reach - extra[name][12:-2]).max() < 0.3


def test_speed_respects_grip_and_braking(lane):
    _, made = lane
    extra, step = made.extra, np.diff(made.points["length"])
    v = extra["speed"].astype(float)
    assert v[0] < 0.01 and v[-1] <= ailine.CREEP + 1e-6 and v.max() <= ailine.TOP + 1e-6 and v.max() > 10
    inner = slice(1, -1)
    assert (v[inner] ** 2 / extra["radius"][inner] <= ailine.GRIP * ailine.GRAVITY * 1.001).all()
    assert np.abs(extra["lateral_g"]).max() <= ailine.GRIP * 1.001
    change = np.diff(v**2) / (2 * step)
    slope = ailine.GRAVITY * 0.2
    assert change.max() <= ailine.ACCEL + slope and change.min() >= -ailine.BRAKE - slope
    assert ((extra["gas"] >= 0) & (extra["gas"] <= 1) & (extra["brake"] >= 0) & (extra["brake"] <= 1)).all()
    assert not ((extra["gas"] > 0) & (extra["brake"] > 0)).any()
    climb = made.points["position"][-1, 1] - made.points["position"][0, 1]
    assert abs(climb) > 5 and np.sign(np.median(extra["grade"][5:-5])) == np.sign(climb)


def test_vectors_and_open_ends_follow_the_recorded_files(lane):
    _, made = lane
    extra = made.extra
    assert np.abs(np.linalg.norm(extra["normal"], axis=1) - 1).max() < 1e-5
    assert np.abs(np.linalg.norm(extra["forward"], axis=1) - 1).max() < 1e-5
    assert (extra["normal"][:, 1] > 0.9).all()
    assert set(np.unique(extra["direction"])) <= {-1.0, 1.0}
    assert not extra["tag"].any()
    assert extra["radius"][0] == 9000 and extra["radius"][-1] == 0 and (extra["radius"][1:-1] > 2).all()
    assert extra["length"][0] == 0 and extra["length"][-1] == 0 and extra["grade"][0] == 0 and extra["grade"][-1] == 0
    assert np.abs(extra["length"][1:-1] - np.diff(made.points["length"])[:-1]).max() < 1e-3
    assert made.grid is not None and made.flagged
    assert serialise(parse(serialise(made))) == serialise(made)


def test_slow_corner_brakes_before_the_bend():
    radius = np.r_[np.full(60, 1e6), np.full(10, 8.0), np.full(60, 1e6)]
    step = np.full(130, 1.5)
    v = ailine.speeds(radius, step, np.zeros(130), first=30.0, last=30.0)
    corner = np.sqrt(ailine.GRIP * ailine.GRAVITY * 8.0)
    assert v[60:70].max() <= corner + 1e-9
    assert 0 < v[40] - v[59] and v[59] <= np.sqrt(corner**2 + 2 * ailine.BRAKE * 1.5) + 1e-9
    assert v[75] > v[70] and v[129] <= 30.0
    down = ailine.speeds(radius, step, np.full(130, -0.15), first=30.0, last=30.0)
    assert down[50] < v[50]


def test_every_layout_gets_a_fast_lane_file(road, tmp_path):
    out = write_track(tmp_path, road, [], [], {}, layouts=SHORT, origin=(0.0, 0.0))
    for name in SHORT:
        made = read_ai(out / name / "ai" / "fast_lane.ai")
        assert len(made.points) > 100 and made.grid is not None
        assert len(read_ai(out / name / "data" / "ideal_line.ai").points) == 2 * len(made.points) + 4 * ailine.RAMP - 2
        assert "[DANGER_0]" in (out / name / "data" / "ai_hints.ini").read_text()


@pytest.mark.skipif(not COURSE.exists(), reason="needs the built course data")
@pytest.mark.parametrize("name", list(LAYOUTS))
def test_course_line_starts_at_the_spawn_and_stays_on_the_road(name):
    with COURSE.open("rb") as file:
        course = pickle.load(file)
    layout = LAYOUTS[name]
    spot = spawn_spots(course, layout)[0]
    made = ailine.fast_lane(course, layout, spot)
    points, extra = made.points, made.extra
    assert np.hypot(*(points["position"][0, [0, 2]] - spot[0][[0, 2]])) < 0.01
    assert (np.diff(points["length"]) > 1.0).all() and points["length"][-1] > 3400
    flat = plane(points["position"], ORIGIN)
    inside = inside_road(course, flat, near=80)
    assert inside[20:].all()
    assert (extra["side_left"] > 0.8).all() and (extra["side_right"] > 0.8).all()
    assert layout["via"]
    for mark in ailine.via_points(course, layout["via"], ORIGIN):
        assert np.hypot(*(points["position"][:60, [0, 2]] - mark[[0, 2]]).T).min() < 0.8
    assert extra["speed"][1:-1].min() > 1.5 and extra["speed"].max() < ailine.TOP + 1e-6
    turn = np.abs(np.diff(np.unwrap(np.arctan2(extra["forward"][:, 0], extra["forward"][:, 2]))))
    assert turn.max() < np.radians(20)
    assert extra["radius"][1:-1].min() > 4.5
    position = points["position"].astype(float)
    height = surface_height(course, ORIGIN, position)
    assert np.isfinite(height[20:]).all() and np.nanmax(np.abs(position[:, 1] - height)) < 0.03
    assert np.abs(np.linalg.norm(np.diff(position, axis=0), axis=1) - ailine.STEP).max() < 0.1
    slow = extra["radius"][1:-1] < 8
    assert (extra["speed"][1:-1][slow] * 3.6 < 35).all()
    near = np.array([np.argmin(np.hypot(*(course.centre - q).T)) for q in flat])
    bend = (course.s[near] > 190) & (course.s[near] < 230)
    island = course.right[(course.s > 185) & (course.s < 235)]
    assert cKDTree(dense_edge(island, 0.1)).query(flat[bend])[0].min() > 2.3
    tail = ailine.beyond(course, layout, made)
    assert inside_road(course, plane(tail, ORIGIN), near=80).all()
    shown = ailine.ideal_line(made, tail)
    ramp = shown.points["position"][len(points) : len(points) + 2 * ailine.RAMP - 1].astype(float)
    assert (ramp[:, 1] < surface_height(course, ORIGIN, ramp) - 0.05).all()
    under = shown.points["position"][len(points) + 2 * ailine.RAMP - 1 : 2 * len(points) + 2 * ailine.RAMP - 1].astype(float)
    assert np.abs(under[::-1] - position + [0, ailine.UNDER, 0]).max() < 1e-3
    gap = np.linalg.norm(np.diff(shown.points["position"].astype(float), axis=0), axis=1)
    assert gap.max() < 1.8 and np.linalg.norm(shown.points["position"][0] - shown.points["position"][-1]) < 1.8
    assert "[MAXSPEED_0]" in ailine.hints(made) and ailine.hints(made).count("[MAXSPEED_") < 40
    for gate in ("start", "finish"):
        near = np.argmin(np.abs(course.s - layout[gate]))
        assert np.hypot(*(flat - course.centre[near]).T).min() < course.width[near] / 2
