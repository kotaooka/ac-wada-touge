import numpy as np

from wadatouge import seat, slopes


class Flat:
    def __init__(self, level):
        self.level = level

    def sample(self, east, north):
        return np.full(np.shape(east), self.level)


def test_extent_finds_a_rising_bank_and_ignores_flat_ground():
    reach = slopes.REACH - slopes.REACH[0]
    bank = np.tile(np.clip(reach - 0.6, 0, 3.0) * 1.5, (30, 1))
    first, last, there = slopes.extent(bank, slopes.LOW)
    assert there[5:-5].min() > 0.9
    assert (last > first).all()
    assert slopes.extent(np.zeros((30, len(reach))), slopes.LOW)[2].max() == 0


def test_grid_mesh_faces_the_asked_side():
    x, y = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    points = np.stack([x, 0 * x, y], -1)
    p, _, n, t = slopes.grid_mesh(points, np.zeros((4, 3, 2)), np.array([0.0, 1.0, 0.0]))
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (n[:, 1] > 0.99).all() and (face[:, 1] > 0).all()


def test_a_floating_post_is_stretched_to_the_ground_and_a_loose_thing_dropped():
    post = np.array([[0, 1.0, 0], [0.1, 1.0, 0], [0, 3.0, 0], [0.1, 3.0, 0]], float)
    made = {"steel": (post, None, None, None)}
    fixed = seat.settled(made, Flat(0.0), "panel", origin=(0.0, 0.0))["steel"][0]
    assert fixed[:, 1].min() < 0 and fixed[:, 1].max() == 3.0
    dropped = seat.settled(made, Flat(0.0), "drums/a", origin=(0.0, 0.0))["steel"][0]
    assert abs(dropped[:, 1].min()) < 1e-9 and abs(dropped[:, 1].max() - 2.0) < 1e-9
    assert seat.settled(made, Flat(0.98), "panel", origin=(0.0, 0.0)) is made
