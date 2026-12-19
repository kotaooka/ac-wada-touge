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
    loose = {"steel": (post, np.zeros((4, 2)), np.tile([0.0, 0.0, 1.0], (4, 1)), None)}
    dropped = seat.settled(loose, Flat(0.0), "drums/a", origin=(0.0, 0.0))["steel"][0]
    assert abs(dropped[:, 1].min()) < 0.02 and abs(dropped[:, 1].max() - 2.0) < 0.02
    assert seat.settled(made, Flat(0.98), "panel", origin=(0.0, 0.0)) is made


class Bank:
    def sample(self, east, north, order=1):
        return 10.0 + np.clip((np.asarray(north, float) - 2.5) * 2.0, 0, 6.0) + 0 * np.asarray(east, float)


def straight_road(length=60.0):
    from wadatouge.road import Road

    x = np.arange(0, length + 0.25, 0.5)
    centre = np.c_[x, 0 * x]
    return Road(centre, centre + [0, 2.0], centre - [0, 2.0], np.full((len(x), 17), 10.0), np.zeros(len(x), bool), along=x)


def test_the_ground_is_pushed_behind_a_slope_skin():
    from wadatouge.surface import Soup

    road, dem = straight_road(), Bank()
    row = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "net", "size": ""}
    x, y = np.meshgrid(np.arange(5, 55, 0.5), np.arange(2.2, 9.0, 0.25))
    ground = np.c_[x.ravel(), y.ravel(), dem.sample(x.ravel(), y.ravel())]
    sunk = slopes.sink(road, dem, [row], ground)
    assert (sunk[:, 2] <= ground[:, 2] + 1e-9).all()
    p, _, _, t = slopes.wall(road, dem, row, (0.0, 0.0), tuck=False)["rockface"]
    hit, skin, _ = Soup(p, t).columns(sunk[:, 0], -sunk[:, 1])
    assert len(hit) > 500
    assert (skin - sunk[hit, 2]).min() > 0.1
    outside = (ground[:, 0] < 9) | (ground[:, 0] > 51)
    assert np.allclose(sunk[outside], ground[outside])


def test_a_skin_gets_breaklines_in_front_behind_and_at_the_top():
    road, dem = straight_road(), Bank()
    row = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "mortar", "size": ""}
    lines = slopes.shelf(road, [row], dem)
    assert len(lines) >= 4
    far = max(line[:, 1].max() for line in lines)
    assert 4.0 < far < 8.0
    assert all(np.isfinite(line).all() for line in lines)


def test_a_slope_with_a_foot_wall_does_not_start_over_a_hollow():
    first = np.full(30, 2.0)
    rise = np.tile(np.linspace(0.0, 3.0, len(slopes.REACH)), (30, 1))
    rise[:3] -= 0.9
    rise[-2:] -= 0.6
    assert slopes.grounded(rise, first, 0, 30) == (3, 28)
    assert slopes.grounded(rise, first, 0, 8) == (0, 8)
    low = slopes.bed({"rise": rise, "first": first})
    assert np.allclose(low[5:20], -0.3) and (low[:3] < -1.0).all()


def test_a_sheet_with_a_sharp_shelf_is_turned_one_way_throughout():
    profile = np.array([[0.0, 0.0], [0.05, 0.8], [0.3, 0.8], [0.35, 1.6], [0.6, 2.4]])
    points = np.array([[[x, out, up] for out, up in profile] for x in np.arange(6.0)])[..., [0, 2, 1]]
    p, _, _, t = slopes.grid_mesh(points, np.zeros((6, 5, 2)), np.array([0.0, 0.3, -1.0]))
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (face @ np.array([0.0, 0.3, -1.0]) > 0).all()
