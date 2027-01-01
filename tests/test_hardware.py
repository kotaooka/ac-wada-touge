import numpy as np
import pytest
from test_road import synthetic

from wadatouge import hardware, metalpaint, street, texture
from wadatouge.road import extract_road

ZERO = (0.0, 0.0)


@pytest.fixture(scope="module")
def flat():
    dem, line, *_ = synthetic(5.0, 0.0)
    return extract_road(dem, line), dem


def sound(part):
    p, uv, n, t = part
    assert len(p) == len(uv) == len(n) and t.max() < len(p)
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert ((face * n[t].mean(1)).sum(1) > 0).all()


def test_beam_section_is_a_smooth_double_wave():
    shape = hardware.section()
    assert len(shape) >= 16
    assert shape[-1, 0] - shape[0, 0] == pytest.approx(0.35)
    crests = np.flatnonzero(np.isclose(shape[:, 1], hardware.BEAM_DEEP))
    assert shape[crests[0] : crests[-1], 1].min() == pytest.approx(hardware.VALLEY)


def test_rail_has_a_post_every_two_metres_and_curled_ends():
    path = np.c_[np.linspace(0, 20, 21), np.zeros(21), np.zeros(21)]
    facing = np.tile([0.0, 0.0, 1.0], (21, 1))
    made = hardware.rail(path, facing)
    assert len(made["rail_post"]) == 11
    for part in (*made["rail"], *made["rail_post"]):
        sound(part)
    ends = np.concatenate([part[0] for part in made["rail"][-2:]])
    assert ends[:, 0].min() < -0.1 and ends[:, 0].max() > 20.1
    assert ends[:, 2].min() < -0.25
    top = max(part[0][:, 1].max() for part in made["rail"])
    assert top == pytest.approx(hardware.BEAM_TOP, abs=0.01)


def test_curve_mirror_keeps_its_face_on_the_mirror_material():
    made = hardware.curve_mirror(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert {"orange", "mirror", "steel"} <= set(made)
    for part in made.values():
        sound(part)
    face = made["mirror"][0]
    assert np.ptp(face[:, 0]) == pytest.approx(0.8, abs=0.01)


def test_double_mirror_carries_two_heads_on_one_post():
    single = hardware.curve_mirror(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    made = hardware.double_mirror(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert {"orange", "mirror", "steel"} <= set(made)
    for part in made.values():
        sound(part)
    face = made["mirror"][0]
    assert len(face) == 2 * len(single["mirror"][0])
    assert face[:, 0].min() < -0.5 and face[:, 0].max() > 0.5
    assert abs(face[:, 0].mean()) < 0.01
    post = made["orange"][0]
    assert abs(post[post[:, 1] < 1.0][:, [0, 2]]).max() < 0.05


def test_fence_posts_reach_the_ground_they_stand_over(flat):
    road, dem = flat
    for made in (street.fence(road, "right", 40, 80, 1.2, 1.5, 1.0, ZERO, dem), street.rockfall(road, "left", 40, 80, 3.0, 1.5, 1.0, True, ZERO, dem)):
        p = np.concatenate([part[0] for name, part in made.items() if name != "chain"])
        low = p[p[:, 1] < p[:, 1].min() + 0.5]
        ground = dem.sample(low[:, 0], -low[:, 2])
        assert (low[:, 1] < ground - 0.3).all()
        for part in made.values():
            sound(part)


def test_every_metal_picture_is_a_power_of_two():
    pictures = {**metalpaint.pictures(), "chain": metalpaint.chain_link()}
    assert {"rail", "orange", "mirror", "steel_old", "chain"} <= set(pictures)
    assert all(n & (n - 1) == 0 for image in pictures.values() for n in image.size)
    assert pictures["chain"].mode == "RGBA"


def test_wire_mesh_keeps_its_weight_far_away_and_loses_its_grid():
    data = texture.dds(metalpaint.chain_link(), fade=(0.9, 0.45, 0.1))
    alpha = [np.asarray(im)[..., 3] / 255 for im in texture.read_dds_levels(data, images=True)]
    assert all(0.16 < a.mean() < 0.24 for a in alpha)
    spread = [a.std() for a in alpha]
    assert spread[0] > spread[1] > spread[2] > spread[3]
    assert max(spread[4:]) < 0.02
