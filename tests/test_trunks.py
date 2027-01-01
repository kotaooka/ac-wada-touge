import numpy as np
import pytest

from wadatouge import scenery, trunks

ROOT = np.array([40.0, 7.0, -25.0])


def stem(height=26.0, seed=4):
    made = scenery.cedar(height, np.random.default_rng(seed))["cedar_bark"]
    return scenery.put(made, ROOT, 0.7)[0]


@pytest.mark.parametrize("distance", [4.0, 20.0, 60.0])
def test_a_trunk_keeps_its_place_height_and_thickness(distance):
    old = stem()
    made = trunks.dressed(old, distance)
    p = np.concatenate([part[0] for part in made.values()])
    assert p[:, 1].min() == pytest.approx(old[:, 1].min(), abs=0.01)
    assert p[:, 1].max() == pytest.approx(old[:, 1].max(), abs=0.05)
    foot = lambda q: q[(q[:, 1] > ROOT[1] + 0.3) & (q[:, 1] < ROOT[1] + 2.1)]
    if distance < trunks.MIDDLE:
        wide = np.hypot(*(foot(p)[:, [0, 2]] - ROOT[[0, 2]]).T)
        assert wide.max() < np.hypot(*(old[:, [0, 2]] - ROOT[[0, 2]]).T)[old[:, 1] < ROOT[1] + 0.5].max() * 1.2


@pytest.mark.parametrize("distance", [4.0, 20.0, 60.0])
def test_trunk_faces_look_outward_and_stay_in_one_tone(distance):
    for name, (p, uv, n, t) in trunks.dressed(stem(), distance).items():
        assert t.max() < len(p) == len(uv) == len(n)
        assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
        face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        solid = np.linalg.norm(face, axis=1) > 1e-8
        assert ((face * n[t].mean(1)).sum(1) > 0)[solid].mean() > 0.99
        assert uv[:, 0].min() > 0 and uv[:, 0].max() < 1
        assert (np.ptp((uv[t][:, :, 0] * trunks.COLUMNS).astype(int), axis=1) == 0).all()
        if name == "cedar_foot":
            assert uv[:, 1].min() > 0 and uv[:, 1].max() < 1


def test_the_foot_and_the_bole_meet_without_a_gap():
    made = trunks.dressed(stem(), 4.0)
    foot, bole = made["cedar_foot"][0], made["cedar_trunk"][0]
    rim = foot[foot[:, 1] > foot[:, 1].max() - 1e-6]
    gap = np.linalg.norm(rim[:, None] - bole[None], axis=2).min(1)
    assert len(rim) > 8 and gap.max() < 1e-6


def test_dead_branches_are_short_beside_the_road_and_above_a_car():
    for seed in range(20):
        old = stem(seed=seed)
        p = trunks.dressed(old, 2.0)["cedar_trunk"][0]
        low = p[p[:, 1] < ROOT[1] + 9]
        reach = np.hypot(*(low[:, [0, 2]] - ROOT[[0, 2]]).T)
        assert reach[low[:, 1] < ROOT[1] + 2.0].size == 0 or reach[low[:, 1] < ROOT[1] + 2.0].max() < 0.6
        assert reach.max() < 1.2


def test_trees_differ_from_each_other():
    tones = {int(trunks.dressed(stem() + [x, 0, 0], 4.0)["cedar_foot"][1][0, 0] * trunks.COLUMNS) for x in range(30)}
    assert tones == set(range(trunks.COLUMNS))
