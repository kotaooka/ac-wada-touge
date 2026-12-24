import struct

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter
from test_road import synthetic

from wadatouge.paint import EXTENT, STRIDE, Field, paint, tile_keys
from wadatouge.road import extract_road
from wadatouge.scenery import broadleaf, cedar, keep_off_road, merge
from wadatouge.texture import dds, read_dds_levels


def test_dds_has_every_mip_level_down_to_one_pixel():
    data = dds(Image.new("RGB", (256, 128), (10, 200, 30)))
    height, width = struct.unpack_from("<II", data, 12)
    assert (width, height) == (256, 128)
    sizes = read_dds_levels(data)
    assert sizes[0] == (256, 128) and sizes[-1] == (1, 1) and len(sizes) == 9
    assert len(data) == 128 + sum(max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8 for w, h in sizes)


def test_leaves_do_not_thin_out_in_smaller_mip_levels():
    rng = np.random.default_rng(1)
    a = np.zeros((256, 256, 4), np.uint8)
    a[..., 1] = 120
    blobs = gaussian_filter(rng.random((256, 256)), 2.5, mode="wrap")
    a[..., 3] = (blobs > np.quantile(blobs, 0.65)) * 255
    data = dds(Image.fromarray(a), cutout=0.5)
    levels = read_dds_levels(data, images=True)
    covered = [(np.asarray(im)[..., 3] > 127).mean() for im in levels[:5]]
    assert min(covered) > 0.28 and max(covered) < 0.42


def test_leaves_stay_solid_in_smaller_mip_levels():
    rng = np.random.default_rng(1)
    a = np.zeros((512, 512, 4), np.uint8)
    a[..., 1] = 120
    blobs = gaussian_filter(rng.random((512, 512)), 2.5, mode="wrap")
    edge = np.quantile(blobs, 0.65)
    a[..., 3] = np.clip((blobs - edge) / blobs.std() * 2 + 0.45, 0, 1) * 255
    for im in read_dds_levels(dds(Image.fromarray(a), cutout=0.45), images=True)[:4]:
        alpha = np.asarray(im)[..., 3] / 255
        half = (alpha > 0.1) & (alpha < 0.9)
        assert half.sum() < 0.35 * (alpha > 0.1).sum()
        assert 0.28 < (alpha > 0.45).mean() < 0.42


@pytest.mark.parametrize("make", [cedar, broadleaf])
def test_tree_stands_on_its_spot_with_the_measured_height(make):
    parts = make(24.0, np.random.default_rng(0))
    p = np.concatenate([m[0] for m in parts.values()])
    assert p[:, 1].max() == pytest.approx(24, abs=1.2)
    assert p[:, 1].min() == pytest.approx(-0.5, abs=0.6)
    for points, _uv, normal, tris in parts.values():
        assert tris.max() < len(points)
        assert np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-3)


def test_trunks_never_stand_on_the_road():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    rng = np.random.default_rng(0)
    k = rng.integers(20, len(road.centre) - 20, 300)
    trees = road.centre[k] + rng.normal(0, 1.5, (300, 2))
    moved = keep_off_road(road, trees, 0.9)
    assert len(moved) == len(trees)
    moved = moved[np.isfinite(moved[:, 0])]
    assert len(moved) > 0.9 * len(trees)
    i = [np.argmin(np.hypot(*(road.centre - t).T)) for t in moved]
    gap = np.hypot(*(road.centre[i] - moved).T) - road.width[i] / 2
    assert gap.min() > 0.8


def test_merge_keeps_every_triangle_and_stays_under_the_vertex_limit():
    one = (np.zeros((30000, 3)), np.zeros((30000, 2)), np.tile([0, 1, 0], (30000, 1)), np.array([[0, 1, 29999]]))
    out = merge("X", "m", [one] * 5)
    assert sum(len(m.triangles) for m in out) == 5
    assert all(len(m.points) <= 65535 for m in out)


def test_mask_weights_survive_shrinking_when_the_fourth_weight_is_zero():
    a = np.zeros((64, 64, 4), np.uint8)
    a[..., 0] = 255
    levels = read_dds_levels(dds(Image.fromarray(a)), images=True)
    assert np.asarray(levels[3])[..., 0].min() > 240


def test_neighbouring_tiles_meet_without_a_seam():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    field = Field(road, dem)
    key = tile_keys(road.centre[200:201])[0]
    a = np.asarray(paint(field, key, pixels=512)["ground"]).astype(float)
    b = np.asarray(paint(field, key + [1, 0], pixels=512)["ground"]).astype(float)
    shared = round((EXTENT - STRIDE) / EXTENT * a.shape[1])
    assert np.abs(a[:, -shared:] - b[:, :shared]).mean() < 4


def test_the_corner_wall_follows_the_lane_and_stays_off_it():
    from wadatouge import sideroad, townwalls
    from wadatouge.village import world

    line = world(np.array(townwalls.LANE_WALL))
    lane = [row for row in sideroad.load("data/sideroads.csv") if row["name"].startswith("3486")]
    assert len(lane) == 1
    spots = townwalls.spaced(line, 0.25)
    assert not sideroad.covered(lane, spots[8:], 0.0).any()
    assert sideroad.covered(lane, spots[8:], 0.6).all()


def test_a_mossy_block_wall_has_no_coping():
    from wadatouge import slopes

    assert slopes.SKINS["mossblocks"]["look"] == slopes.SKINS["blocks"]["look"]
    assert "cap" not in slopes.SKINS["mossblocks"]


def test_the_corner_wall_starts_at_its_full_height():
    from wadatouge import townwalls

    class Step:
        origin = (0.0, 0.0)

        def level(self, points):
            p = np.asarray(points, float)
            return np.where((p[..., 1] < -1.0) & (p[..., 0] > 0.0), 2.0, 0.0)

    line = ((0.0, 0.0), (0.0, -12.0))
    held = townwalls.retaining(Step(), line, "v_boulder", smooth=3, hold=5)[1]["top"]
    plain = townwalls.retaining(Step(), line, "v_boulder", smooth=3)[1]["top"]
    assert held[0] > 1.9 and plain[0] < 1.0 and len(held) > 20 and np.allclose(held[18:], plain[18:])


def test_the_corner_wall_shares_its_edge_with_the_road_wall():
    from wadatouge import street, townwalls
    from wadatouge.grid import ORIGIN

    class Flat:
        origin = ORIGIN

        def level(self, points):
            return np.zeros(np.asarray(points).shape[:-1])

    edge = (np.array([1.0, 0.0, 2.0]), np.array([0.8, 2.0, 2.6]), np.array([0.2, 2.0, 3.1]))
    line = ((0.0, 0.0), (0.0, -6.0))
    points = townwalls.retaining(Flat(), line, "v_boulder", corner=edge)[0]["v_boulder"][0]
    for spot in edge[1:]:
        assert np.linalg.norm(points - spot, axis=1).min() < 1e-9
    assert street.turned({"size": "1.3;0.05;2.05;0.8;0;0.45"}) == 0.45
    assert street.turned({"size": "1.3;0.05;2.05"}) is None


def test_the_corner_wall_does_not_fold_back_past_the_shared_edge():
    from wadatouge import townwalls
    from wadatouge.grid import ORIGIN
    from wadatouge.mesh import to_track
    from wadatouge.village import world

    class Flat:
        origin = ORIGIN

        def level(self, points):
            return np.zeros(np.asarray(points).shape[:-1])

    line = ((0.0, 0.0), (0.0, -6.0))
    a, b, c = to_track(np.c_[world(np.array([(0.0, 0.0), (0.0, -0.6), (-0.5, -1.1)])), [0.0, 2.0, 2.0]], ORIGIN)
    points = townwalls.retaining(Flat(), line, "v_boulder", corner=(a, b, c))[0]["v_boulder"][0]
    beyond = points[(points[:, 2] < b[2]) & (points[:, 1] > 0.0)] if a[2] < b[2] else points[(points[:, 2] > b[2]) & (points[:, 1] > 0.0)]
    gap = beyond - a
    along = (gap @ (b - a)) / ((b - a) @ (b - a))
    assert np.linalg.norm(gap - along[:, None] * (b - a), axis=1).max() < 1e-9


def test_the_buried_part_of_the_corner_stays_under_the_wall_foot():
    from wadatouge import townwalls
    from wadatouge.grid import ORIGIN
    from wadatouge.mesh import to_track
    from wadatouge.village import world

    class Flat:
        origin = ORIGIN

        def level(self, points):
            return np.zeros(np.asarray(points).shape[:-1])

    a, b, c = to_track(np.c_[world(np.array([(0.0, 0.0), (0.0, -0.6), (-0.5, -1.1)])), [0.0, 2.0, 2.0]], ORIGIN)
    points = townwalls.retaining(Flat(), ((0.0, 0.0), (0.0, -6.0)), "v_boulder", corner=(a, b, c))[0]["v_boulder"][0]
    buried = points[points[:, 1] < -0.1]
    assert len(buried) and ((buried - a) @ (b - a) * [1.0] >= ((buried[:, 1] - a[1]) * (b - a)[1]) - 1e-9).all()
