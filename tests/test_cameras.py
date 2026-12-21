import configparser
import pickle
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from test_road import synthetic
from test_track import SHORT

from wadatouge import ailine, cameras
from wadatouge.grid import ORIGIN
from wadatouge.kn5 import Mesh
from wadatouge.mesh import inside_road, road_meshes
from wadatouge.road import extract_road
from wadatouge.track import LAYOUTS, spawn_spots, write_track

COURSE = Path("cache/road.pkl")
KEYS = ["NAME", "POSITION", "FORWARD", "UP", "MIN_FOV", "MAX_FOV", "IN_POINT", "OUT_POINT", "SHADOW_SPLIT0", "SHADOW_SPLIT1", "SHADOW_SPLIT2", "NEAR_PLANE", "FAR_PLANE", "MIN_EXPOSURE", "MAX_EXPOSURE", "DOF_FACTOR", "DOF_RANGE", "DOF_FOCUS", "DOF_MANUAL", "SPLINE", "SPLINE_ROTATION", "FOV_GAMMA", "SPLINE_ANIMATION_LENGTH", "IS_FIXED"]
WALL = (150, 230, 2.0, 6.0)


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(4.0, 0.0)
    return extract_road(dem, line)


def strip(name, low, high):
    n = len(low)
    i = np.arange(n - 1)
    triangles = np.concatenate([np.c_[i, i + n, i + 1], np.c_[i + 1, i + n, i + n + 1]])
    return Mesh(name, np.concatenate([low, high]), np.zeros((2 * n, 2)), triangles, "x")


def verges(road, origin):
    meshes = list(road_meshes(road, origin))
    edges = {}
    for side, column in (("left", -1), ("right", 0)):
        edge = getattr(road, side)
        out = edge - road.centre
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        height = road.heights[:, column]
        near = cameras.to_track(np.c_[edge, height], origin)
        far = cameras.to_track(np.c_[edge + out * 14.0, height], origin)
        meshes.append(strip(f"1GROUND_{side}", near, far))
        edges[side] = (edge, out, height)
    return meshes, edges


@pytest.fixture(scope="module")
def world(road):
    meshes, edges = verges(road, (0.0, 0.0))
    a, b, away, tall = WALL
    edge, out, height = (x[a:b] for x in edges["left"])
    foot = cameras.to_track(np.c_[edge + out * away, height], (0.0, 0.0))
    meshes.append(strip("WALL_TEST", foot, foot + np.array([0.0, tall, 0.0])))
    return meshes


@pytest.fixture(scope="module")
def scene(road, world):
    return cameras.scene_of(road, world, (0.0, 0.0))


@pytest.fixture(scope="module", params=["downhill", "uphill"])
def lane(road, request):
    layout = SHORT[request.param]
    return ailine.fast_lane(road, layout, spawn_spots(road, layout, (0.0, 0.0))[0], (0.0, 0.0))


def crossed(meshes, eye, targets):
    hit = np.zeros(len(targets), bool)
    for m in meshes:
        p = np.asarray(m.points, float)[np.asarray(m.triangles, int)]
        a, e1, e2 = p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        for k, target in enumerate(targets):
            ray = target - eye
            h = np.cross(ray, e2)
            det = (e1 * h).sum(1)
            ok = np.abs(det) > 1e-12
            f = 1 / np.where(ok, det, 1.0)
            s = eye - a
            u = f * (s * h).sum(1)
            q = np.cross(s, e1)
            v = f * (q @ ray)
            t = f * (e2 * q).sum(1)
            hit[k] |= (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t < 1 - 1e-4)).any()
    return hit


def read(path):
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(path, encoding="ascii")
    return parser


def tiled(rows):
    edges = [(row["IN_POINT"], row["OUT_POINT"]) for row in rows]
    assert float(edges[0][0]) == 0.0 and float(edges[-1][1]) == 1.0
    assert all(before[1] == after[0] for before, after in pairwise(edges))
    assert all(float(a) < float(b) for a, b in edges)


def test_scatter_leaves_no_gap_wider_than_asked():
    points = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    made = np.concatenate(list(cameras.scatter(points, np.array([[0, 1, 2]]), 0.25)))
    rng = np.random.default_rng(2)
    w = rng.dirichlet((1, 1, 1), 400)
    inside = w @ points
    gap = np.linalg.norm(inside[:, None] - made[None], axis=2).min(1)
    assert gap.max() < 0.25


def test_a_wall_blocks_the_view_and_open_ground_does_not():
    wall = Mesh("WALL", np.array([[0.0, 0, -5], [0, 0, 5], [0, 4, 5], [0, 4, -5]]), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]), "x")
    floor = Mesh("1GROUND", np.array([[-9.0, 0, -9], [9, 0, -9], [9, 0, 9], [-9, 0, 9]]), np.zeros((4, 2)), np.array([[0, 2, 1], [0, 3, 2]]), "x")
    scene = cameras.Scene([wall, floor])
    eye = np.array([[-6.0, 1.7, 0.0]])
    targets = np.array([[6.0, 0.9, 0.0], [-2.0, 0.9, 3.0], [6.0, 0.9, 14.0], [6.0, 5.5, 0.0]])
    assert scene.sees(eye, targets).tolist() == [[False, True, True, False]]
    assert scene.sees(np.array([[-6.0, 9.0, 0.0]]), targets[:1]).tolist() == [[True]]
    assert np.allclose(scene.ground(np.array([[3.0, 7.0, 3.0]])), 0.0)
    assert np.isnan(scene.ground(np.array([[30.0, 0.0, 3.0]]))).all()
    assert scene.free(np.array([[-6.0, 1.7, 0.0], [0.1, 1.7, 0.0]])).tolist() == [True, False]


def test_grass_wires_and_unseen_walls_do_not_hide_the_car():
    points = np.array([[0.0, 0, -5], [0, 0, 5], [0, 4, 5], [0, 4, -5]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    made = [
        Mesh("PLANT_fern_1", points, np.zeros((4, 2)), triangles, "fern"),
        Mesh("OBJ_wire_1", points, np.zeros((4, 2)), triangles, "wire"),
        Mesh("1WALL_UNSEEN", points, np.zeros((4, 2)), triangles, "x", renderable=False),
    ]
    assert not len(cameras.Scene(made).solid)


def test_text_has_every_key_and_the_count_in_the_header(lane, scene):
    made = cameras.place(lane, scene)
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read_string(cameras.text(made, "TV 1"))
    assert dict(parser["HEADER"]) == {"VERSION": "3", "CAMERA_COUNT": str(len(made)), "SET_NAME": "TV 1"}
    assert parser.sections()[1:] == [f"CAMERA_{i}" for i in range(len(made))]
    for i in range(len(made)):
        row = parser[f"CAMERA_{i}"]
        assert list(row) == KEYS
        assert 5 <= float(row["MIN_FOV"]) < float(row["MAX_FOV"]) <= 60
        forward = np.array([float(x) for x in row["FORWARD"].split(",")])
        assert abs(np.linalg.norm(forward) - 1) < 1e-3
    tiled([parser[f"CAMERA_{i}"] for i in range(len(made))])


@pytest.mark.parametrize("look", [cameras.TV, cameras.CLOSE])
def test_every_camera_stands_clear_and_sees_the_car(road, world, scene, lane, look):
    made = cameras.place(lane, scene, look=look)
    position = lane.points["position"].astype(float)
    length = lane.points["length"].astype(float)
    assert made[0]["start"] == 0 and made[-1]["end"] == len(position) - 1
    assert all(before["end"] == after["start"] for before, after in pairwise(made))
    span = np.array([length[c["end"]] - length[c["start"]] for c in made])
    assert span.min() >= 12 and span.max() <= look.long + look.least + 3
    eyes = np.array([c["position"] for c in made])
    plane = np.c_[eyes[:, 0], -eyes[:, 2]]
    assert not inside_road(road, plane, near=80).any()
    ground = scene.ground(eyes)
    assert np.isfinite(ground).all()
    assert (eyes[:, 1] - ground > 1.2).all() and (eyes[:, 1] - ground < 7.0).all()
    assert not scene.blocked(eyes).any()
    for c in made:
        targets = position[c["start"] : c["end"] + 1 : 2] + np.array([0.0, cameras.SUBJECT, 0.0])
        assert 1 - crossed(world, c["position"], targets).mean() >= 0.8
        assert np.linalg.norm(targets - c["position"], axis=1).max() <= look.far + 1


def test_no_camera_stands_behind_or_in_the_wall(road, scene, lane):
    a, b, away, _ = WALL
    edge = road.left[a:b]
    out = edge - road.centre[a:b]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    middle = (b - a) // 2
    height = road.heights[a + middle, -1] + 1.7
    behind = cameras.to_track(np.r_[edge[middle] + out[middle] * (away + 2.0), height], (0.0, 0.0))
    front = cameras.to_track(np.r_[edge[middle] + out[middle] * (away - 1.0), height], (0.0, 0.0))
    centre = cameras.to_track(np.c_[road.centre[a:b], road.heights[a:b, 8] + cameras.SUBJECT], (0.0, 0.0))[5:-5:4]
    assert not scene.sees(behind[None], centre).any()
    assert scene.sees(front[None], centre).mean() > 0.9
    eyes = np.array([c["position"] for c in cameras.place(lane, scene)])
    gap = np.linalg.norm(np.c_[eyes[:, 0], -eyes[:, 2]][:, None] - (edge + out * away)[None], axis=2).min(1)
    assert gap.min() > 0.35


def test_sights_follow_the_road(road):
    made = cameras.sights(road, (0.0, 0.0), where=(road.s[10], road.s[-10], road.s[-1] + 500.0))
    middle = cameras.to_track(np.c_[road.centre, road.heights[:, road.heights.shape[1] // 2]], (0.0, 0.0))
    assert len(made) >= 2
    assert np.allclose(made[0], middle[10], atol=1e-6)


def test_the_track_folder_gets_two_camera_sets_for_each_layout(road, tmp_path):
    out = write_track(tmp_path, road, [], [], {}, layouts=SHORT, origin=(0.0, 0.0))
    for name in SHORT:
        for file, title in (("cameras.ini", "TV 1"), ("cameras_1.ini", "TV 2")):
            parser = read(out / name / "data" / file)
            count = int(parser["HEADER"]["CAMERA_COUNT"])
            assert parser["HEADER"]["SET_NAME"] == title
            assert count >= 2 and len(parser.sections()) == count + 1
            tiled([parser[f"CAMERA_{i}"] for i in range(count)])


@pytest.mark.skipif(not COURSE.exists(), reason="needs the built course data")
@pytest.mark.parametrize("name", list(LAYOUTS))
def test_the_real_course_is_covered_from_the_parking_spot_to_the_stop(name):
    with COURSE.open("rb") as file:
        course = pickle.load(file)
    layout = LAYOUTS[name]
    lane = ailine.fast_lane(course, layout, spawn_spots(course, layout, ORIGIN)[0], ORIGIN)
    scene = cameras.scene_of(course, verges(course, ORIGIN)[0], ORIGIN)
    made = cameras.place(lane, scene, cameras.sights(course, ORIGIN))
    length = lane.points["length"].astype(float)
    assert made[0]["enter"] == 0.0 and made[-1]["leave"] == 1.0
    assert all(before["leave"] == after["enter"] for before, after in pairwise(made))
    assert 40 <= len(made) <= 90
    span = np.array([length[c["end"]] - length[c["start"]] for c in made])
    assert span.max() <= cameras.TV.long + cameras.TV.least + 3
    assert min(c["seen"] for c in made) >= 0.8
    eyes = np.array([c["position"] for c in made])
    assert not scene.on_road(eyes).any()
