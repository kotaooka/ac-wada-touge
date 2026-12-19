import numpy as np

from wadatouge import verge
from wadatouge.road import Road


class Flat:
    def sample(self, east, north, order=1):
        return 10.0 + 0 * np.asarray(east, float)


def test_tufts_grow_beside_the_road_and_never_on_it():
    x = np.arange(0, 60.25, 0.5)
    centre = np.c_[x, 0 * x]
    road = Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), along=x)
    made = verge.tufts(road, Flat(), origin=(0.0, 0.0))
    points = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert len(points) > 400
    roots = points.reshape(-1, 4, 3)[:, :2].mean(1)
    assert (np.abs(roots[:, 2]) > 2.04).all()
    assert np.abs(roots[:, 2]).max() < 2.0 + 3.3
    assert points[:, 1].min() > 9.9 and points[:, 1].max() < 10.8


def test_no_tufts_on_a_dirt_pull_off():
    x = np.arange(0, 60.25, 0.5)
    centre = np.c_[x, 0 * x]
    road = Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), along=x)
    rows = [{"kind": "pulloff", "side": "left", "start": 0.0, "end": 60.0, "style": "dirt"}]
    made = verge.tufts(road, Flat(), rows, origin=(0.0, 0.0))
    points = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert (points[:, 2] > 0).all() or (points[:, 2] < 0).all()


def test_the_picture_has_cut_out_blades():
    alpha = np.asarray(verge.picture())[..., 3]
    assert 0.05 < (alpha > 0).mean() < 0.6
