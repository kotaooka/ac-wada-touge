import numpy as np
import pytest
from test_road import synthetic

from wadatouge import build, hit, sideroad
from wadatouge.kn5 import Mesh
from wadatouge.landmarks import box
from wadatouge.road import extract_road
from wadatouge.scenery import tube
from wadatouge.track import GATE_OUT, LAYOUTS, SURFACES, layout_nodes, surfaces_text


def span(part):
    return part[0].min(0), part[0].max(0)


def test_a_thin_post_gets_simple_boxes_as_thick_as_a_car_can_feel():
    post = tube([[3.0, 0.0, 5.0], [3.0, 3.0, 5.0]], [0.03, 0.03], 8)
    made = hit.boxes([post])
    assert len(made) == 3 and all(len(part[3]) == 12 for part in made)
    for part in made:
        low, high = span(part)
        assert (high - low)[[0, 2]].min() >= hit.SLIM - 1e-9 and (high - low)[[0, 2]].max() < 0.25
        assert abs((low + high)[[0, 2]] / 2 - [3.0, 5.0]).max() < 0.03
    assert min(span(part)[0][1] for part in made) == pytest.approx(-hit.SINK)
    assert max(span(part)[1][1] for part in made) == pytest.approx(3.0, abs=0.02)


def test_an_arm_overhead_does_not_widen_the_box_at_car_height():
    post = tube([[0.0, 0.0, 0.0], [0.0, 2.6, 0.0]], [0.04, 0.04], 8)
    arm = box([0.4, 2.0, 0.0], [1.0, 0.0, 0.0], (0.8, 0.1, 0.1))
    made = hit.boxes([post, arm])
    for part in made:
        if span(part)[0][1] < 1.9:
            assert np.ptp(part[0][:, 0]) < 0.2
    assert max(span(part)[1][0] for part in made) > 0.75


def test_a_long_fence_is_boxed_a_metre_at_a_time_along_its_own_line():
    rail = box([0.0, 0.4, 0.0], [1.0, 0.0, 1.0], (12.0, 0.3, 0.04))
    made = hit.boxes([rail])
    assert 12 <= len(made) <= 30
    for part in made:
        low, high = span(part)
        assert np.linalg.norm((high - low)[[0, 2]]) < 2.0
    spots = np.concatenate([part[0] for part in made])
    assert abs(spots[:, 0] - spots[:, 2]).max() < 0.25


def test_what_lies_flat_on_the_ground_stays_open_and_a_raised_plank_is_solid():
    def level(x, z):
        return np.zeros(len(x))

    plate = box([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (0.8, 0.02, 0.8))
    plank = box([5.0, 0.4, 0.0], [1.0, 0.0, 0.0], (0.8, 0.04, 0.3))
    assert hit.boxes([plate], level) == []
    made = hit.boxes([plank], level)
    assert len(made) == 1 and span(made[0])[1][1] == pytest.approx(0.44, abs=0.01)


def test_a_post_sunk_into_a_bank_is_boxed_from_the_ground_up():
    post = tube([[0.0, -3.0, 0.0], [0.0, 2.5, 0.0]], [0.04, 0.04], 8)
    made = hit.boxes([post], lambda x, z: np.zeros(len(x)))
    assert min(span(part)[0][1] for part in made) == pytest.approx(-hit.SINK, abs=0.02)
    assert max(span(part)[1][1] for part in made) == pytest.approx(2.5, abs=0.02)


def test_triangles_without_area_are_dropped():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert hit.whole(points, [[0, 1, 2], [0, 1, 3]]).tolist() == [[0, 1, 3]]


def test_the_world_is_walled_just_inside_its_rim_and_holes_get_a_floor():
    x, z = np.meshgrid(np.arange(0.0, 20.5, 0.5), np.arange(0.0, 20.5, 0.5), indexing="ij")
    points = np.c_[x.ravel(), np.full(x.size, 7.0), z.ravel()]
    i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    tris = np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])
    mid = points[tris].mean(1)
    pit = (abs(mid[:, 0] - 10.0) < 1.0) & (abs(mid[:, 2] - 10.0) < 1.0)
    walls, floors = hit.sealed([Mesh("1GROUND_x", points, points[:, [0, 2]], tris[~pit], "x")])
    spots = np.concatenate([part[0] for part in walls])
    assert spots[:, [0, 2]].min() >= 0.4 and spots[:, [0, 2]].max() <= 20.0 + 1e-9
    assert spots[:, 1].min() < 7.0 - 2.0 and spots[:, 1].max() > 7.0 + 10.0
    for p, _, n, t in walls:
        face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        inward = np.array([10.0, 0.0, 10.0]) - p[t[:, 0]] * [1, 0, 1]
        assert ((face * inward).sum(1) > 0).all() and ((n[t[:, 0]] * inward).sum(1) > 0).all()
    ring = np.unique(np.round(spots[:, [0, 2]] * 2) / 2, axis=0)
    assert len(ring) > 130
    bed = np.concatenate([part[0] for part in floors])
    assert bed[:, 1].max() < 7.0 and abs(bed[:, [0, 2]] - 10.0).max() <= 1.5
    assert (np.cross(floors[0][0][floors[0][3][:, 1]] - floors[0][0][floors[0][3][:, 0]], floors[0][0][floors[0][3][:, 2]] - floors[0][0][floors[0][3][:, 0]])[:, 1] > 0).all()


def test_an_unseen_slab_stands_across_its_line():
    p = hit.slab([1.0, 5.0, 2.0], [0.0, 0.0, 1.0], 30.0, 12.0, 20.0)[0]
    assert np.ptp(p[:, 2]) == pytest.approx(30.0) and np.ptp(p[:, 0]) == pytest.approx(0.3)
    assert p[:, 1].min() == pytest.approx(-15.0) and p[:, 1].max() == pytest.approx(17.0)


def test_kerbs_grip_like_the_road_and_gratings_are_slippery():
    grip = {row[0]: row[1] for row in SURFACES}
    assert grip["KERB"] == pytest.approx(0.9) and 0.65 <= grip["GRATE"] <= 0.75 < grip["ROAD"]
    assert grip["GRATE"] < grip["KERB"] < grip["ROAD"]
    text = surfaces_text()
    block = text[text.index("KEY=KERB") :].split("[SURFACE_")[0]
    assert "IS_VALID_TRACK=1" in block and "FRICTION=0.9" in block


def test_a_grating_is_a_step_that_rattles_and_shakes_the_wheel():
    assert build.GRATE_PROUD == pytest.approx(0.02)
    text = surfaces_text()
    block = text[text.index("KEY=GRATE") :].split("[SURFACE_")[0]
    assert "WAV=kerb.wav" in block and "WAV_PITCH=1.3" in block and "FF_EFFECT=1" in block
    assert float(block.split("VIBRATION_GAIN=")[1].split()[0]) >= 2.0


def test_kerbs_are_named_for_the_kerb_surface_and_fiddly_things_lose_their_own_collision():
    names = {"concrete": "1KERB_CONC", "kerb": "1KERB_EDGE"}
    assert build.named(names, "kerb").startswith("1KERB") and build.named(names, "concrete").startswith("1KERB")
    for material in ("steel", "rail", "orange", "v_bpicket", "drum_a", "way_wood", "v_flag", "v_nobori"):
        assert build.named(names, material) == f"OBJ_{material}"
    assert build.named(names, "v_kenchi") == "1WALL_v_kenchi"
    assert build.named(build.STREWN, "v_blitter").startswith("1LEAF_") and "KEY=LEAF" in surfaces_text()
    assert not set(build.BOXED) & set(build.LOOSE) and not set(build.BOXED) & set(build.HOLLOW)


def test_the_timing_gates_reach_past_both_edges_of_the_road():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    layout = dict(LAYOUTS["downhill"], start=40, finish=230, pit=30, spacing=6, spawn="road")
    nodes = {n.name: n.matrix for n in layout_nodes(road, layout, (0.0, 0.0))}
    for kind in ("START", "FINISH"):
        a, b = nodes[f"AC_AB_{kind}_L"][3, [0, 2]], nodes[f"AC_AB_{kind}_R"][3, [0, 2]]
        k = int(np.argmin(np.hypot(road.centre[:, 0] - (a[0] + b[0]) / 2, road.centre[:, 1] + (a[1] + b[1]) / 2)))
        assert np.hypot(*(a - b)) == pytest.approx(road.width[k] + 2 * GATE_OUT, abs=0.3)


def test_a_side_road_is_not_a_second_floor_inside_the_carriageway():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    i = len(road.s) // 2
    way = (road.left[i] - road.right[i]) / road.width[i]
    knots = np.array([road.centre[i] + way * r for r in (1.0, 6.0, 12.0)])
    row = {"name": "x", "style": "asphalt", "width": 3.0, "points": knots}
    made = sideroad.meshes(road, dem, [row], (0.0, 0.0))
    assert made[0].name.startswith("1ROAD_SIDE") and all(not m.name[0].isdigit() for m in made[1:])
    p, t = made[0].points, made[0].triangles
    mid = p[t].mean(1)
    d, k = __import__("scipy.spatial").spatial.cKDTree(road.centre).query(np.c_[mid[:, 0], -mid[:, 2]])
    assert (d > road.width[k] / 2 - 0.35).all()
    assert len(made) == 2 and len(made[1].triangles) > 0


def test_loose_ground_raises_dust_under_the_tyres():
    dirt = {row[0]: row[3] for row in SURFACES}
    assert dirt["GRAVEL"] >= 0.5 and dirt["SHOULDER"] >= 0.8 and dirt["GROUND"] == 1
    assert dirt["ROAD"] == dirt["KERB"] == dirt["GRATE"] == 0


def test_a_slit_between_two_walls_is_closed_and_a_wide_opening_is_left():
    from test_slopes import straight_road

    from wadatouge.surface import Soup

    def pane(x0, x1, z):
        p = np.array([[x0, 9.0, z], [x1, 9.0, z], [x1, 13.0, z], [x0, 13.0, z]])
        return p, np.zeros((4, 2)), np.tile([0.0, 0.0, 1.0], (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])

    road = straight_road()
    panes = [pane(5.0, 20.0, -2.6), pane(20.4, 35.0, -2.7), pane(39.0, 55.0, -2.6)]
    plugs = hit.plugs(road, panes, [("left", 20.0), ("left", 35.0), ("left", 39.0)], origin=(0.0, 0.0))
    points, tris = plugs[0][0], plugs[0][3]
    assert len(plugs) == 1 and points[:, 0].min() > 19.5 and points[:, 0].max() < 20.9
    face = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    assert (face[:, 2] > 0).all()
    gap = Soup(points, tris).reached([[20.23, 10.53, 0.0]], [[20.23, 10.53, -6.0]]) * 6.0
    assert 2.55 < gap[0] < 2.8


def test_the_two_sheets_of_a_rail_face_the_road_and_the_valley():
    from wadatouge import build

    path = np.c_[np.arange(5.0), np.zeros(5), np.zeros(5)]
    for facing in ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]):
        made = build.guards(path, np.tile(facing, (5, 1)), np.zeros(5), ends=(False, False))
        for (p, _, _, t), way in zip(made, (-1.0, 1.0), strict=True):
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert (face @ np.array(facing) * way > 0).all()


def test_a_short_rail_is_felt_where_it_is_seen():
    from test_slopes import straight_road

    from wadatouge import trailside
    from wadatouge.grid import ORIGIN

    road = straight_road()
    row = {"kind": "trailside", "style": "shortrail", "side": "left", "start": 20.0, "end": 26.0, "size": "1"}
    felt = np.concatenate([p for p, *_ in build.short_guards(road, [row])])
    seen = trailside.short_rail(road, "left", 20.0, 26.0, 1.0)["rail"][0]
    front = (ORIGIN[1] - felt[:, 2]).min(), (ORIGIN[1] - seen[:, 2]).min()
    assert abs(front[0] - front[1]) < 0.08 and front[0] > 2.0


def test_the_curled_tip_of_a_rail_is_felt_from_every_side():
    from wadatouge import build, hardware
    from wadatouge.surface import Soup

    path = np.c_[np.arange(0.0, 9.0), np.zeros(9), np.zeros(9)]
    facing = np.tile([0.0, 0.0, 1.0], (9, 1))
    seen = np.concatenate([part[0] for part in hardware.rail(path, facing)["rail"]])
    made = build.guards(path, facing, np.zeros(9))
    felt = np.concatenate([p for p, *_ in made])
    for reach in (seen[:, 0].min() - felt[:, 0].min(), felt[:, 0].max() - seen[:, 0].max()):
        assert 0 <= reach < 0.03
    corners = np.concatenate([p[t] for p, _, _, t in made])
    soup = Soup(corners.reshape(-1, 3), np.arange(len(corners) * 3).reshape(-1, 3))
    for x in (-0.15, 0.27, 4.37, 8.15):
        assert np.isfinite(soup.reached([[x, 0.53, 2.0]], [[x, 0.53, -2.0]]))[0]
        assert np.isfinite(soup.reached([[x, 0.53, -2.0]], [[x, 0.53, 2.0]]))[0]
    for a, b in (([-2.0, 0.53, -0.17], [2.0, 0.53, -0.17]), ([10.0, 0.53, -0.17], [6.0, 0.53, -0.17])):
        assert soup.reached([a], [b])[0] * 4 < 1.85
    for (p, _, _, t), x in zip(made[:4], (0.0, 0.0, 8.0, 8.0), strict=True):
        face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        assert ((face * (p[t].mean(1) - [x, 0.0, -0.16])).sum(1) > 0).all()


def test_walls_are_not_listed_as_a_surface_to_drive_on():
    assert not [key for key, *_ in SURFACES if "WALL" in key]
    assert not [line for line in surfaces_text().splitlines() if line.startswith("KEY=") and "WALL" in line]


def test_a_floor_to_drive_on_is_a_surface_and_not_a_wall(monkeypatch):
    square = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, -2.0], [0.0, 0.0, -2.0]])
    up, side, t = np.tile([0.0, 1.0, 0.0], (4, 1)), np.tile([0.0, 0.0, 1.0], (4, 1)), np.array([[0, 1, 2], [0, 2, 3]])
    wall = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
    parts = [("a/v_slab#0", "v_slab", (square, square[:, [0, 2]], up, t)), ("a/v_slab#1", "v_slab", (wall, wall[:, :2], side, t)), ("a/v_gravel#0", "v_gravel", (square, square[:, [0, 2]], up, t))]
    monkeypatch.setattr(build, "sources", lambda *args: parts)
    dem, line, *_ = synthetic(4.0, 0.0)
    made = {m.name: m for m in build.objects(extract_road(dem, line), [])[1] if m.name[0] == "1" and m.renderable}
    keys = [key for key, *_ in SURFACES]
    floors = [m for name, m in made.items() if any(name[1:].startswith(key) for key in keys)]
    assert sorted(m.material for m in floors) == ["v_gravel", "v_slab"]
    assert all(np.ptp(np.asarray(m.points)[:, 1]) == 0 for m in floors)
    assert [m.material for name, m in made.items() if name.startswith("1WALL")] == ["v_slab"]
