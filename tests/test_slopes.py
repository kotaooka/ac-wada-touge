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
    shown = (sunk[hit, 0] > 13) & (sunk[hit, 0] < 47)
    assert (skin - sunk[hit, 2])[shown].min() > 0.1
    ends = (sunk[hit, 0] < 10.6) | (sunk[hit, 0] > 49.4)
    assert (skin - sunk[hit, 2])[ends].max() < 0.05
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


def test_a_slope_skin_starts_behind_a_pull_off():
    road, dem = straight_road(), Bank()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "net", "size": ""}
    bay = {"kind": "pulloff", "start": 20.0, "end": 40.0, "side": "left", "style": "dirt", "size": "2.0"}
    plain = slopes.cover(road, dem, wall, [wall])
    made = slopes.cover(road, dem, wall, [wall, bay])
    front = slopes.REACH[0] + slopes.STEP * made["first"]
    middle, outside = slice(30, 44), slice(4, 12)
    assert front[middle].min() > 1.9 and front[middle].max() < 2.6
    assert np.allclose(made["first"][outside], plain["first"][outside], atol=0.5)
    other = {**bay, "side": "right"}
    assert np.allclose(slopes.cover(road, dem, wall, [wall, other])["first"], plain["first"])


def test_a_taper_row_brings_the_top_of_a_wall_down_to_nothing_in_a_straight_line():
    road, dem = straight_road(), Bank()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "masonry", "size": ""}
    taper = {"kind": "taper", "start": 10.0, "end": 20.0, "side": "left", "style": "", "size": ""}
    plain = slopes.cover(road, dem, wall, [wall])
    made = slopes.cover(road, dem, wall, [wall, taper])
    assert made["top"][0] < 0.01 and made["runs"][0][0] == 0
    assert np.allclose(np.diff(made["top"][:21]), np.diff(made["top"][:21]).mean(), atol=1e-6)
    assert np.allclose(made["top"][20:], plain["top"][20:])
    assert np.allclose(slopes.cover(road, dem, wall, [wall, {**taper, "side": "right"}])["top"], plain["top"])
    part = slopes.layout(road, dem, wall, [wall, taper])[0]
    assert part["h"][0, -1] < 0.05 and abs(part["h"][20, -1] - plain["top"][20]) < 0.01
    down = slopes.cover(road, dem, wall, [wall, {**taper, "start": 40.0, "end": 50.0, "style": "down"}])
    assert down["top"][-1] < 0.01 and np.allclose(down["top"][:60], plain["top"][:60])


def test_a_taper_row_with_a_slope_lays_the_ground_above_the_low_end_back_as_a_bank():
    road, dem = straight_road(), Bank()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "masonry", "size": ""}
    taper = {"kind": "taper", "start": 10.0, "end": 20.0, "side": "left", "style": "", "size": "1"}
    x, y = np.meshgrid(np.arange(5, 55, 0.5), np.arange(2.2, 9.0, 0.25))
    ground = np.c_[x.ravel(), y.ravel(), dem.sample(x.ravel(), y.ravel())]
    sunk = slopes.sink(road, dem, [wall, taper], ground)
    plain = slopes.sink(road, dem, [wall, {**taper, "size": ""}], ground)
    near = (abs(ground[:, 0] - 12.0) < 1.0) & (ground[:, 1] > 4.0) & (ground[:, 1] < 5.0)
    assert (sunk[near, 2] < plain[near, 2] - 0.3).all()
    assert (np.diff(sunk[near & (ground[:, 0] == 12.0), 2]) > 0.2).all()
    assert np.allclose(sunk[ground[:, 0] > 25], plain[ground[:, 0] > 25])


class Bench:
    def sample(self, east, north, order=1):
        out = np.asarray(north, float) - 2.0
        return 10.0 + np.clip((out - 0.5) * 2.0, 0, 2.0) + np.clip((out - 3.5) * 2.0, 0, 6.0) + 0 * np.asarray(east, float)


def test_a_height_row_sets_how_high_a_wall_goes_even_past_a_bench():
    road = straight_road()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "blocks", "size": ""}
    height = {"kind": "height", "start": 10.0, "end": 50.0, "side": "left", "style": "", "size": "4.0"}
    assert slopes.cover(road, Bank(), wall, [wall])["top"][20:60].max() < 3.5
    for dem in (Bank(), Bench()):
        top = slopes.cover(road, dem, wall, [wall, height])["top"][20:60]
        assert np.allclose(top, 4.0, atol=0.35)
    low = slopes.cover(road, Bank(), {**wall, "style": "net"}, [wall, {**height, "size": "1.5"}])["top"][20:60]
    assert np.allclose(low, 1.5, atol=0.35)
    other = slopes.cover(road, Bank(), wall, [wall, {**height, "side": "right"}])["top"]
    assert np.allclose(other, slopes.cover(road, Bank(), wall, [wall])["top"])


def test_a_height_row_with_two_sizes_runs_in_a_straight_line():
    road, dem = straight_road(), Bank()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "blocks+net", "size": ""}
    height = {"kind": "height", "start": 10.0, "end": 50.0, "side": "left", "style": "", "size": "2.0;4.0"}
    top = slopes.cover(road, dem, wall, [wall, height])["top"]
    assert np.allclose(top[[20, 40, 60]], [2.5, 3.0, 3.5], atol=0.35)


def test_a_low_frame_has_beams_only_near_the_ground():
    road, dem = straight_road(), Bank()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "lowframe+net", "size": ""}
    made = slopes.wall(road, dem, wall, (0.0, 0.0))
    assert made["rockface"][0][:, 1].max() > 14.5 and "chain" in made
    assert 11.4 < made["beam"][0][:, 1].max() < 12.3


def test_a_slope_starts_past_a_small_bump_at_the_road_side():
    reach = slopes.REACH - slopes.REACH[0]
    rise = np.tile(np.interp(reach, [0, 0.2, 0.6, 1.4, 4.0], [0.2, 0.32, 0.36, 0.4, 5.0]), (30, 1))
    first, last, there = slopes.extent(rise, slopes.LOW)
    assert there[5:-5].min() > 0.9
    assert (rise[10][int(last[10])] - rise[10][int(first[10])]) > 3.0


def test_a_height_row_also_holds_at_the_station_just_before_a_joined_wall():
    road = straight_road()
    walls = [{"kind": "wall", "start": a, "end": b, "side": "left", "style": style, "size": ""} for a, b, style in ((10.0, 30.2, "concrete"), (30.2, 50.0, "net"))]
    height = {"kind": "height", "start": 30.2, "end": 50.0, "side": "left", "style": "", "size": "2.0"}
    top = slopes.cover(road, Bank(), walls[1], [*walls, height])["top"]
    assert top[:6].max() < 2.4


def test_a_net_comes_down_to_the_road_side_without_a_foot_wall():
    row = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "net", "size": ""}
    made = slopes.wall(straight_road(), Bank(), row, (0.0, 0.0))
    assert set(made) == {"rockface", "chain", "wire"}
    assert "footwall" in slopes.wall(straight_road(), Bank(), {**row, "style": "footed+net"}, (0.0, 0.0))


def test_a_moss_wall_is_flat_and_has_no_beams():
    road, dem = straight_road(), Bank()
    row = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "mosswall", "size": ""}
    height = {"kind": "height", "start": 10.0, "end": 50.0, "side": "left", "style": "", "size": "3.0"}
    assert set(slopes.wall(road, dem, row, (0.0, 0.0), rows=[row, height])) == {"footwall"}
    assert np.allclose(slopes.cover(road, dem, row, [row, height])["top"][20:60], 3.0, atol=0.35)


def test_a_rough_slope_draws_back_to_meet_a_flat_wall_it_joins():
    road, dem = straight_road(), Bank()
    flat = {"kind": "wall", "start": 5.0, "end": 30.0, "side": "left", "style": "mosswall", "size": ""}
    rough = {**flat, "start": 30.0, "end": 55.0, "style": "mortar+net"}
    height = {**flat, "kind": "height", "style": "", "size": "3.0"}
    rows = [flat, rough, height]
    before = slopes.layout(road, dem, flat, rows)[0]
    part = slopes.layout(road, dem, rough, rows)[0]
    alone = slopes.layout(road, dem, rough, [rough, height])[0]
    behind = part["t"][0] - np.interp(part["h"][0], before["h"][-1], before["t"][-1])
    assert behind.min() > -0.01 and behind[part["h"][0] > 0.8].min() > 0.2
    assert behind[part["h"][0] < 0.1].max(initial=0) < 0.05
    assert (part["t"][0] >= np.interp(part["h"][0], alone["h"][20], alone["t"][20]) - 0.01).all()
    assert np.allclose(part["t"][20], alone["t"][20], atol=0.02)
    netting = {**rough, "style": "net"}
    part = slopes.layout(road, dem, netting, [flat, netting, height])[0]
    alone = slopes.layout(road, dem, netting, [netting, height])[0]
    assert np.allclose(part["t"][:, 0] - part["front"], alone["t"][:, 0] - alone["front"], atol=0.02)


def test_trees_on_a_slope_skin_are_moved_behind_its_top():
    road, dem = straight_road(), Bank()
    row = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "net", "size": ""}
    parts = slopes.covered(road, dem, [row])
    top = 2.0 + parts[0]["t"][40, -1]
    spots = np.array([[30.0, 4.5], [30.0, top - 0.1], [30.0, top + 3.0], [30.0, -4.5], [2.0, 4.5]])
    made = slopes.uprooted(parts, spots)
    assert (made[:2, 1] > top + 0.5).all()
    assert np.allclose(made[2:], spots[2:])


def test_beams_are_covered_by_an_unseen_sheet_a_car_can_lean_on():
    from wadatouge.corner import UNSEEN
    from wadatouge.surface import Soup

    row = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "lattice", "size": ""}
    made = slopes.wall(straight_road(), Bank(), row, (0.0, 0.0))
    x = np.arange(12.03, 48.0, 0.237)
    start, end = np.c_[x, 0 * x + 10.837, 0 * x], np.c_[x, 0 * x + 10.837, 0 * x - 8.0]
    sheet, beam = (Soup(made[k][0], made[k][3]).reached(start, end) * 8.0 for k in (UNSEEN, "beam"))
    met = np.isfinite(beam)
    assert np.isfinite(sheet).all() and met.sum() > 10
    assert (sheet[met] - beam[met]).max() < 0.06 and abs(sheet - beam[met].min()).max() < 0.1
    assert UNSEEN not in slopes.wall(straight_road(), Bank(), {**row, "style": "mosswall"}, (0.0, 0.0))


def test_a_slope_starts_at_the_road_even_where_the_bank_is_already_high():
    rise = np.maximum(2.0, slopes.REACH * 1.5)
    t, h = slopes.profile(rise, 0.0, 30.0, False, 0.0)
    assert h[0] <= slopes.LOW and h[-1] > 6.0 and (np.diff(h) >= 0).all()
    assert abs(np.interp(1.2, t, h) - 2.0) < 0.05


def test_a_slope_beside_a_low_wall_comes_down_to_the_wall():
    road, dem = straight_road(), Bank()
    net = {"kind": "wall", "start": 10.0, "end": 40.0, "side": "left", "style": "footed", "size": ""}
    low = {"kind": "wall", "start": 40.5, "end": 55.0, "side": "left", "style": "concrete", "size": "1.5"}
    part = slopes.layout(road, dem, net, [net, low])[0]
    free = slopes.layout(road, dem, net, [net])[0]
    top, natural = (np.interp(2.6, x["t"][-2], x["h"][-2]) for x in (part, free))
    assert natural > 2.2 and top < natural - 0.3
    assert np.allclose(part["h"][20], free["h"][20])


def test_the_ground_rises_to_a_slope_drawn_back_behind_the_wall_it_joins():
    road, dem = straight_road(), Bank()
    flat = {"kind": "wall", "start": 5.0, "end": 30.0, "side": "left", "style": "mosswall", "size": ""}
    rough = {**flat, "start": 30.0, "end": 55.0, "style": "mortar+net"}
    height = {**flat, "kind": "height", "style": "", "size": "3.0"}
    part = slopes.layout(road, dem, rough, [flat, rough, height])[0]
    part = {**part, "front": np.full(len(part["front"]), 0.6), "joined": (True, False)}
    x, out = np.meshgrid(np.arange(27.0, 45.0, 0.25), np.arange(0.0, 1.5, 0.1))
    ground = np.c_[x.ravel(), 2.0 + out.ravel(), np.full(x.size, 9.8)]
    made = ground.copy()
    slopes.banked_up(made, part)
    rise = (made - ground)[:, 2].reshape(x.shape)
    assert rise.min() == 0.0 and np.abs(rise[:, x[0] < 29.5]).max() == 0.0 and np.abs(rise[:, x[0] > 34.0]).max() == 0.0
    assert np.abs(rise[out[:, 0] < 0.3]).max() == 0.0
    near = (x[0] > 30.5) & (x[0] < 32.0)
    assert made[:, 2].reshape(x.shape)[6][near].min() > 10.0 + slopes.LOW - 0.05
    level = made.copy()
    slopes.banked_up(level, {**part, "joined": (False, False)})
    assert np.array_equal(level, made)


def test_a_flat_wall_beside_a_rough_slope_has_a_closed_upright_end():
    road, dem = straight_road(), Bank()
    flat = {"kind": "wall", "start": 5.0, "end": 30.0, "side": "left", "style": "blocks", "size": ""}
    height = {**flat, "kind": "height", "style": "", "size": "3.0"}
    for style, closed in (("net", True), ("mosswall", False)):
        other = {**flat, "start": 30.0, "end": 55.0, "style": style}
        part = slopes.layout(road, dem, flat, [flat, other, height])[0]
        assert part["joined"][1] and part["hidden"][1] is not closed
        p, _, n, _ = slopes.wall(road, dem, flat, (0.0, 0.0), rows=[flat, other, height])["blocks"]
        face = p[(n[:, 0] > 0.99) & (p[:, 0] > 29.0)]
        deepest = face[face[:, 2] < face[:, 2].min() + 0.1]
        assert (deepest[:, 1].min() < 9.5) == closed


class Step(Bank):
    def sample(self, east, north):
        return 10.0 + np.clip((np.asarray(north, float) - 2.1) * 20, 0, 2.2) + np.clip(np.asarray(north, float) - 2.4, 0, 3.0) * 0.8


def test_a_straight_wall_stands_at_the_road_side_where_the_bank_is_already_as_high():
    road = straight_road()
    wall = {"kind": "wall", "start": 5.0, "end": 55.0, "side": "left", "style": "blocks", "size": ""}
    height = {**wall, "kind": "height", "style": "", "size": "2.0"}
    found = slopes.cover(road, Step(), wall, [wall, height])
    assert found["runs"] and found["runs"][0][0] <= 1 and found["runs"][0][1] >= found["count"] - 1
    assert found["first"].max() < 0.01 and np.allclose(found["top"], 2.0)


def test_the_ground_before_a_wall_stays_where_the_road_side_runs_askew():
    x = np.arange(0, 60.25, 0.5)
    count = 41
    edge = np.c_[x[:count], 2.0 + 0.45 * x[:count]]
    t = np.linspace(0.32, 1.2, 48)[None].repeat(count, 0)
    part = {"edge": edge, "away": np.tile([0.0, 1.0], (count, 1)), "way": np.tile([1.0, 0.0], (count, 1)), "level": np.full(count, 10.0), "t": t, "h": np.linspace(-0.3, 2.0, 48)[None].repeat(count, 0),
            "front": t[:, 0], "joined": (False, False), "bank": np.zeros(count), "bare": False, "buried": np.zeros(count)}
    points = np.r_[np.c_[edge + [0, 0.3], np.full(count, 10.0)], np.c_[edge + [0, 0.7], np.full(count, 11.5)]]
    slopes.lower(points, part)
    assert np.allclose(points[:count, 2], 10.0)
    assert points[count + 2 : -2, 2].max() < 10.7


def test_the_ground_comes_back_to_its_own_height_at_the_open_end_of_a_net():
    count = 41
    x = np.arange(count) * 0.5
    edge = np.c_[x, np.full(count, 2.0)]
    t, h = np.linspace(0.4, 2.0, 24)[None].repeat(count, 0), np.linspace(0.0, 3.0, 24)[None].repeat(count, 0)
    part = {"edge": edge, "away": np.tile([0.0, 1.0], (count, 1)), "way": np.tile([1.0, 0.0], (count, 1)), "level": np.full(count, 10.0), "t": t, "h": h,
            "front": t[:, 0], "joined": (False, False), "bank": np.zeros(count), "bare": True, "buried": np.zeros(count)}
    points = np.c_[edge + [0, 0.8], np.full(count, 11.5)]
    slopes.lower(points, part)
    assert points[0, 2] == 11.5 and points[-1, 2] == 11.5
    assert points[15:-15, 2].max() < 10.8
    assert abs(np.diff(points[:, 2])).max() < 0.5


def test_the_ground_beside_the_open_end_of_a_masonry_wall_does_not_stand_over_it():
    count = 41
    edge = np.c_[np.arange(count) * 0.5, np.full(count, 2.0)]
    t, h = np.linspace(0.3, 1.0, 24)[None].repeat(count, 0), np.linspace(0.0, 2.0, 24)[None].repeat(count, 0)
    part = {"edge": edge, "away": np.tile([0.0, 1.0], (count, 1)), "way": np.tile([1.0, 0.0], (count, 1)), "level": np.full(count, 10.0), "t": t, "h": h,
            "front": t[:, 0], "joined": (False, False), "bank": np.zeros(count), "bare": False, "buried": np.zeros(count)}
    points = np.array([[20.1, 2.4, 11.8], [21.0, 2.4, 11.8], [23.0, 2.4, 11.8]])
    slopes.trimmed(points, part)
    assert points[0, 2] < 10.5 and points[0, 2] < points[1, 2] < 11.8 and points[2, 2] == 11.8


def test_a_toe_row_sets_how_far_the_foot_of_a_wall_stands_from_the_road_right_to_its_end():
    road, dem = straight_road(), Bank()
    wall = {"kind": "wall", "start": 10.0, "end": 50.0, "side": "left", "style": "mossblocks", "size": ""}
    toe = {"kind": "toe", "start": 30.0, "end": 50.0, "side": "left", "style": "", "size": "0.5;3.0"}
    plain, bent = (slopes.layout(road, dem, wall, rows)[-1] for rows in ([wall], [wall, toe]))
    assert abs(bent["t"][:39, 0] - plain["t"][:39, 0]).max() < 1e-9
    np.testing.assert_allclose(bent["t"][-41:, 0], np.linspace(0.5, 3.0, 41), atol=0.01)
    assert (bent["t"][:, -1] > bent["t"][:, 0]).all()


def test_ground_in_front_of_a_wall_is_left_alone_where_the_edge_turns():
    count = 21
    edge = np.c_[np.arange(count) * 0.5, np.zeros(count)]
    turn = np.radians(27.0)
    away = np.tile([-np.sin(turn), np.cos(turn)], (count, 1))
    t, h = np.tile(np.linspace(0.32, 1.2, 48), (count, 1)), np.tile(np.linspace(-0.3, 1.9, 48), (count, 1))
    part = {"edge": edge, "away": away, "way": np.tile([1.0, 0.0], (count, 1)), "level": np.zeros(count), "rise": np.zeros((count, 60)), "t": t, "h": h, "front": np.full(count, 0.32), "joined": (True, True), "bank": np.zeros(count), "bare": False, "buried": np.zeros(count)}
    x = np.arange(2.0, 8.0, 0.1)
    front, behind = (np.c_[x, np.full(len(x), y), np.full(len(x), z)] for y, z in ((0.27, 0.0), (0.7, 1.5)))
    before = front.copy()
    slopes.lower(front, part)
    slopes.lower(behind, part)
    np.testing.assert_array_equal(front, before)
    assert behind[:, 2].max() < 1.0
