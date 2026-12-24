import numpy as np
import pytest
from scipy.spatial import cKDTree
from test_road import synthetic

from wadatouge import landmarks, signs, street, trailside
from wadatouge.mesh import inside_road
from wadatouge.road import Road, extract_road

ZERO = (0.0, 0.0)


@pytest.fixture(scope="module")
def road():
    dem, line, *_ = synthetic(5.0, 0.0)
    return extract_road(dem, line)


def beside(road):
    return {
        "shortrail": trailside.short_rail(road, "left", 40, 46, origin=ZERO),
        "greenfence": trailside.green_fence(road, "right", 40, 60, origin=ZERO),
        "greengate": trailside.green_gate(road, 70, "right", origin=ZERO),
        "lid": trailside.lid(road, 75, "right", origin=ZERO),
        "gauge": trailside.gauge(road, 80, "left", origin=ZERO),
        "waymark": trailside.waymark(road, 84, "left", origin=ZERO),
        "trailmap": trailside.trail_map(road, 90, "right", roof=1.0, origin=ZERO),
        "plates": trailside.plates(road, 95, "left", origin=ZERO),
        "screen": trailside.screen(road, 100, "left", origin=ZERO),
        "stake": trailside.stake(road, 102, "left", origin=ZERO),
        "plank": trailside.plank(road, 104, "left", origin=ZERO),
        "warned": trailside.warned(road, 108, "right", "rocks", origin=ZERO),
    }


def sound(made):
    for material, (p, uv, n, t) in made.items():
        assert len(p) == len(uv) == len(n) and t.max() < len(p), material
        assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5), material
        face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        solid = np.linalg.norm(face, axis=1) > 1e-8
        assert ((face * n[t].mean(1)).sum(1)[solid] > 0).all(), material


def test_parts_stand_beside_the_road(road):
    for name, made in beside(road).items():
        sound(made)
        for p, *_ in made.values():
            flat = np.c_[p[:, 0], -p[:, 2]]
            assert not inside_road(road, flat).any(), name
            level = road.heights[cKDTree(road.centre).query(flat)[1]].mean(1)
            assert (p[:, 1] < level + 6).all(), name


def test_a_skewed_grate_lies_on_the_road_at_an_angle(road):
    made = trailside.skew_grate(road, 60, 1.5, origin=ZERO)
    sound(made)
    p = made["grate"][0]
    flat = np.c_[p[:, 0], -p[:, 2]]
    i = cKDTree(road.centre).query(flat)[1]
    assert np.ptp(road.s[i]) == pytest.approx(3.0, abs=1.0)
    assert abs(p[:, 1] - road.heights[i].mean(1)).max() < 0.2


def test_every_written_part_is_known():
    known = {*trailside.SPANS, *trailside.SPOTS, *signs.SPOTS, "tagwall", "pipefence", "skewgrate", "stake", "warned"}
    rows = [r for r in landmarks.load("data/landmarks.csv") if r["kind"] == "trailside"]
    assert rows and {r["style"].partition("/")[0] for r in rows} <= known
    assert "trailside" in landmarks.KINDS and "trailside" not in street.PARTS


def test_a_grate_can_slant_the_other_way_and_sit_on_the_paving(road):
    made = trailside.skew_grate(road, 60, -1.5, 0.3, 1.0, origin=ZERO)
    sound(made)
    p = made["grate"][0]
    flat = np.c_[p[:, 0], -p[:, 2]]
    i = cKDTree(road.centre).query(flat)[1]
    across = ((flat - road.centre[i]) * (road.left[i] - road.right[i])).sum(1)
    assert road.s[i][across.argmax()] < road.s[i][across.argmin()]
    assert np.allclose(p[:, 1] - trailside.paved_height(road, 60, flat), 0.012, atol=1e-6)
    assert abs(p[:, 1] - road.heights[i].mean(1)).max() < 0.2


def test_a_screen_takes_its_posts_and_bars_and_a_weir_is_overgrown(road):
    plain = trailside.screen(road, 100, "left", origin=ZERO)
    tall = trailside.screen(road, 100, "left", 1.0, 1.6, 2.4, 3, 4, origin=ZERO)
    assert len(plain["steel"][0]) == 9 * 24 and len(tall["steel"][0]) == 7 * 24
    made = trailside.weir(road, 110, "left", origin=ZERO)
    assert {"weirface", "leaf_dark", "oak_bark"} <= set(made)
    leaves = made["leaf_dark"][0]
    assert not inside_road(road, np.c_[leaves[:, 0], -leaves[:, 2]]).any()


def test_the_corners_of_a_slanted_grating_do_not_curl():
    s = np.arange(0.0, 120.5, 0.5)
    turn = np.cumsum(np.where((s > 50) & (s < 70), 0.5 / 8.0, 0.0))
    centre = np.cumsum(np.c_[np.cos(turn), np.sin(turn)] * 0.5, axis=0)
    out = np.c_[-np.sin(turn), np.cos(turn)] * 2.0
    heights = np.tile(np.linspace(9.8, 10.2, 17), (len(s), 1)) - 0.12 * s[:, None]
    tilted = Road(centre, centre + out, centre - out, heights, np.zeros(len(s), bool), along=s)
    made = trailside.skew_grate(tilted, 60, -2.8, 0.38, 1.0, origin=ZERO)["grate"][0]
    for line in np.split(made, 2):
        assert abs(np.diff(line[:, 1], 2)).max() < 0.01
