import numpy as np
import pytest
from test_road import synthetic

from wadatouge import seat, surface
from wadatouge.road import extract_road
from wadatouge.signs import numbered

UP = np.array([0.0, 1.0, 0.0])


@pytest.fixture(scope="module")
def plate():
    dem, line, *_ = synthetic(5.0, 0.0)
    return numbered(extract_road(dem, line), 80, "left", "38", lean=0.0, origin=(0.0, 0.0))


def frame(made):
    points = np.concatenate([p for name, (p, *_) in made.items() if name.startswith("plate_")])
    normal = np.concatenate([n for name, (_, _, n, *_) in made.items() if name.startswith("plate_")]).mean(0)
    return points, normal / np.linalg.norm(normal)


@pytest.mark.parametrize("lean", [0.0, 0.5])
def test_a_numbered_plate_lies_on_the_wall_face_behind_it(plate, lean):
    points, look = frame(plate)
    centre, right = points.mean(0), np.cross(UP, look)
    foot = centre - look * 0.8 - UP * 1.5
    corners = np.array([foot - right * 9, foot + right * 9, foot - right * 9 + (UP - look * lean) * 4, foot + right * 9 + (UP - look * lean) * 4])
    face = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    face /= np.linalg.norm(face) * np.sign(face @ look)
    made = seat.faced(plate, surface.Soup(corners, np.array([[0, 1, 2], [1, 3, 2]])), None)
    moved, normal = frame(made)
    assert normal @ face > 0.999
    proud = (moved - corners[0]) @ face
    assert 0.0 < proud.min() and proud.max() < 0.06
    every = np.concatenate([p for p, *_ in made.values()])
    assert ((every - corners[0]) @ face).min() > 0.0


def test_a_plate_with_nothing_behind_it_is_not_laid_on_a_face(plate):
    assert seat.faced(plate, None, None) is None


class Flat:
    def __init__(self, level):
        self.level = level

    def sample(self, east, north, order=1):
        return np.full(np.shape(east), self.level)


def test_a_seam_in_the_wall_behind_the_plate_does_not_turn_it(plate):
    points, look = frame(plate)
    centre, right = points.mean(0), np.cross(UP, look)
    foot = centre - look * 0.3 - UP * 1.5
    lean = UP - look * 0.3
    corners = np.array([foot - right * 9, foot, foot + right * 9, foot - right * 9 + lean * 2, foot + lean * 2, foot + right * 9 + lean * 2])
    wall = surface.Soup(corners, np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]]))
    face = np.cross(right, lean)
    face /= np.linalg.norm(face) * np.sign(face @ look)
    made = seat.faced(plate, wall, Flat(corners[:, 1].max() - 0.05), origin=(0.0, 0.0))
    moved, normal = frame(made)
    assert normal @ face > 0.999
    proud = (moved - corners[0]) @ face
    assert 0.0 < proud.min() and proud.max() < 0.03


class Bank:
    def __init__(self, foot, look, steep):
        self.foot, self.look, self.steep = foot, look, steep

    def sample(self, east, north, order=1):
        behind = (self.foot[0] - np.asarray(east)) * self.look[0] + (self.foot[2] + np.asarray(north)) * self.look[2]
        return self.foot[1] + self.steep * behind


def test_a_plate_with_only_a_bank_behind_it_lies_on_the_bank(plate):
    points, look = frame(plate)
    foot = points.mean(0) - look * 0.5 - UP * 1.0
    face = look + UP / 2.0
    face /= np.linalg.norm(face)
    made = seat.faced(plate, None, Bank(foot, look, 2.0), origin=(0.0, 0.0))
    moved, normal = frame(made)
    assert normal @ face > 0.999
    proud = (moved - foot) @ face
    assert 0.0 < proud.min() and proud.max() < 0.03
    assert len(made["steel"][0]) == len(plate["steel"][0])


def test_no_plate_gets_a_stake(plate):
    made = seat.mounted(plate, Flat(-1000.0), origin=(0.0, 0.0))
    assert len(made["steel"][0]) == len(plate["steel"][0])
