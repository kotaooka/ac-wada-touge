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
