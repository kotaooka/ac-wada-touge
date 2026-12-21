import numpy as np
from PIL import Image

from wadatouge import assets, cladding


def test_every_photo_is_on_the_download_list():
    assert set(cladding.SOURCES) <= set(assets.TEXTURES)
    assert {look[0] for look in cladding.LOOKS.values()} <= set(cladding.METRES)
    assert set(cladding.BUMPY) <= set(cladding.LOOKS)


def test_a_cut_out_piece_still_tiles():
    y, x = np.mgrid[:72, :72] / 8.0
    a = np.stack([np.sin(x) * 60 + 128, np.cos(y) * 60 + 128, x * 3 + y * 2], -1)
    out = cladding.seamless(a, 64)
    assert out.shape == (64, 64, 3)
    assert np.allclose(out[8:, 0], a[8:64, 64], atol=1e-6)
    assert np.allclose(out[0, 8:], a[64, 8:64], atol=1e-6)
    assert np.allclose(out[8:, 8:], a[8:64, 8:64])


def test_the_picture_takes_the_wanted_colour_and_keeps_the_grain():
    rng = np.random.default_rng(1)
    a = rng.uniform(60, 200, (64, 64, 1)) * np.array([1.0, 0.8, 0.6])
    out = cladding.recoloured(a, (40, 80, 120), 0.5)
    assert np.allclose(out.mean((0, 1)), (40, 80, 120), atol=1.5)
    assert out.std() > 5


def test_the_grating_has_bars_at_the_real_pitch_over_dark_gaps(tmp_path):
    rng = np.random.default_rng(3)
    for name in ("rusty_metal_sheet", "forest_leaves_04"):
        (tmp_path / name).mkdir()
        Image.fromarray(rng.integers(90, 170, (64, 64, 3), dtype=np.uint8)).save(tmp_path / name / "Diffuse.jpg")
    face, relief = cladding.grating(tmp_path)
    assert face.shape == relief.shape == (256, 1024, 3)
    row = face[64].mean(-1)
    bars = row.reshape(-1, cladding.PITCH)[1:-1]
    assert 1024 % cladding.PITCH == 0 and 30 <= 1000 * cladding.PITCH / 1024 <= 33
    assert bars[:, cladding.PITCH // 2].mean() > 3 * bars[:, 2].mean()
    lean = relief / 127.5 - 1
    assert np.allclose(np.linalg.norm(lean, axis=-1), 1, atol=1e-6)
    assert abs(lean[64, :, 0]).max() > 0.7 and lean[..., 2].min() > 0
