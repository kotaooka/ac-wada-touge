import numpy as np

from wadatouge import thicket
from wadatouge.road import Road


class Flat:
    def sample(self, east, north, order=1):
        return 10.0 + 0 * np.asarray(east, float)


def straight(length=80.0):
    x = np.arange(0, length + 0.25, 0.5)
    centre = np.c_[x, 0 * x]
    return Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), along=x)


def cards(made, kind):
    return np.concatenate([part[0] for (name, _), parts in made.items() if name == kind for part in parts]).reshape(-1, 4, 3)


def test_weeds_stand_beside_the_road_and_lean_no_further_than_allowed():
    made = thicket.overgrowth(straight(), Flat(), origin=(0.0, 0.0))
    band, brush = cards(made, "band"), cards(made, "brush")
    assert len(band) > 200 and len(brush) > 60
    for group in (band, brush):
        roots = group[:, :2].mean(1)
        assert (np.abs(roots[:, 2]) > 2.04).all()
        assert np.abs(group[..., 2]).min() > 2.0 - thicket.OVER - 1e-6
        assert group[..., 1].min() > 9.9 and group[..., 1].max() < 12.2
    assert np.abs(band[:, :2].mean(1)[:, 2]).max() < 2.0 + thicket.STRIP + 0.01


def test_nothing_grows_at_a_mirror_or_on_a_pull_off():
    rows = [
        {"kind": "mirror", "side": "left", "start": 40.0, "end": 40.0, "style": ""},
        {"kind": "pulloff", "side": "right", "start": 0.0, "end": 80.0, "style": "dirt"},
    ]
    made = thicket.overgrowth(straight(), Flat(), rows, origin=(0.0, 0.0))
    roots = np.concatenate([cards(made, "band"), cards(made, "brush")])[:, :2].mean(1)
    assert (roots[:, 2] < 0).all()
    assert not (np.abs(roots[:, 0] - 40.0) < 1.0).any()


def test_stone_walls_grow_more_than_netted_faces():
    road = straight(200.0)
    rows = [
        {"kind": "wall", "side": "left", "start": 0.0, "end": 100.0, "style": "masonry"},
        {"kind": "wall", "side": "left", "start": 100.0, "end": 200.0, "style": "net"},
    ]
    much = thicket.growth(road, rows, "left")
    assert much[road.s < 99].min() > 2 * much[road.s > 101].max()


def test_the_village_is_left_alone():
    x = np.arange(0, 120.25, 0.5)
    centre = np.c_[x, 0 * x]
    road = Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), start=thicket.TOWN[1] - 60.0, along=x)
    made = thicket.overgrowth(road, Flat(), origin=(0.0, 0.0))
    assert all(chunk * thicket.SPAN < thicket.TOWN[1] for _, chunk in made)
    assert all(chunk * thicket.SPAN < thicket.TOWN[0] for chunk in thicket.litter(road, origin=(0.0, 0.0)))


def test_litter_lies_on_the_outer_edge_of_the_asphalt():
    made = thicket.litter(straight(), origin=(0.0, 0.0))
    points = np.concatenate([part[0] for parts in made.values() for part in parts])
    assert np.allclose(points[:, 1], 10.0 + thicket.LIFT)
    assert np.abs(points[:, 2]).max() <= 2.0 + 1e-9
    assert np.abs(points[:, 2]).min() >= 2.0 - thicket.EDGE - 1e-9
    assert all(len(part[0]) < 65535 for parts in made.values() for part in parts)


def test_a_clump_is_a_few_crossed_cards():
    p, uv, _, t = thicket.clump(np.random.default_rng(1), 1.0)
    assert len(p) == 12 and len(t) == 12
    assert 0 <= uv.min() and uv.max() <= 1
    assert p[:, 1].max() < 1.3
