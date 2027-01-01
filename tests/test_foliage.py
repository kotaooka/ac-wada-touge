from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wadatouge import foliage, scenery

ROOT = np.array([40.0, 7.0, -25.0])
PICTURES = Path(__file__).parent.parent / "cache" / "branches"


def leaves(count=64, seed=4):
    return scenery.put(scenery.cedar(26.0, np.random.default_rng(seed), 0.35, count)["cedar_leaf"], ROOT, 0.7)


def area(points, triangles):
    a, b, c = (np.asarray(points)[triangles[:, i]] for i in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 4


@pytest.mark.parametrize("distance", [4.0, 20.0, 60.0])
def test_new_leaves_cost_less_than_one_big_card_per_branch(distance):
    old, new = leaves(), foliage.crown(leaves(), distance)
    assert len(new[3]) < len(old[3]) and len(new[0]) <= len(old[0]) * 1.05
    assert area(new[0], new[3]) < 0.9 * area(old[0], old[3])


@pytest.mark.parametrize("distance", [4.0, 20.0, 60.0])
def test_leaves_stay_around_the_same_tree(distance):
    old, (p, uv, n, t) = leaves(), foliage.crown(leaves(), distance)
    assert p[:, 1].max() <= old[0][:, 1].max() + 1e-6
    assert p[:, 1].min() > old[0][:, 1].min() - 1.0
    reach = [np.hypot(*(q[:, [0, 2]] - ROOT[[0, 2]]).T).max() for q in (old[0], p)]
    assert reach[1] < reach[0] + 0.6
    assert t.max() < len(p) == len(uv) == len(n)
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    assert uv.min() >= 0 and uv.max() <= 1


def test_every_card_is_drawn_from_both_sides():
    t = foliage.crown(leaves(), 4.0)[3].reshape(-1, 4, 3)
    assert (np.sort(t[:, :2], 2) == np.sort(t[:, 2:], 2)).all()


def test_the_same_tree_always_gets_the_same_leaves():
    assert all(np.array_equal(a, b) for a, b in zip(foliage.crown(leaves(), 4.0), foliage.crown(leaves(), 4.0)))


@pytest.mark.skipif(not (PICTURES / "bough_a.png").exists(), reason="no leaf pictures")
def test_the_cut_shape_keeps_all_the_leaves():
    for name, (low, high, l0, r0, l1, r1) in zip(("spray_a", "spray_b", "bough_a", "bough_b"), foliage.SHAPES):
        a = np.asarray(Image.open(PICTURES / f"{name}.png"))[..., 3] > 115
        row, column = np.nonzero(a)
        x, y = (column + 0.5) / a.shape[1], 1 - (row + 0.5) / a.shape[0]
        k = (y - low) / (high - low)
        inside = (k >= 0) & (k <= 1) & (x >= l0 + (l1 - l0) * k) & (x <= r0 + (r1 - r0) * k)
        assert inside.mean() > 0.998
