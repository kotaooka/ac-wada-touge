import numpy as np

from wadatouge import assets, stonework


def test_level_courses_become_diagonal_and_still_tile():
    rows = np.sin(np.arange(64) / 64 * 2 * np.pi * 4)[:, None, None] * np.ones((64, 64, 3)) * 100 + 128
    out = stonework.turned(rows)
    assert np.allclose(out, np.roll(out, (1, 1), (0, 1)), atol=1e-3)
    assert np.ptp(out[0, :, 0]) > 50 and np.ptp(out[:, 0, 0]) > 50
    assert abs(out[0] - out[-1]).mean() < 25 and abs(out[:, 0] - out[:, -1]).mean() < 25


def test_the_relief_turns_with_the_picture():
    relief = np.tile(np.array([200.0, 127.5, 230.0]), (32, 32, 1))
    out = stonework.turned_relief(relief)
    lean = out[..., :2].mean((0, 1)) - 127.5
    assert np.allclose(lean, 72.5 * 0.7071, atol=0.1)


def test_joints_are_found_from_the_relief():
    y, x = np.mgrid[:128, :128] / 128 * 2 * np.pi
    h = np.cos(4 * x) * np.cos(4 * y)
    normal = np.stack([-np.gradient(h, axis=1) * 3, -np.gradient(h, axis=0) * 3, np.ones_like(h)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    relief = normal * 127.5 + 127.5
    assert np.corrcoef(stonework.height(relief).ravel(), h.ravel())[0, 1] > 0.95
    pit = stonework.hollows(relief, reach=40)
    assert pit[h < -0.8].mean() > 0.8 and pit[h > 0.8].mean() < 0.05


def test_every_photo_is_on_the_download_list():
    assert set(stonework.SOURCES) <= set(assets.TEXTURES)
