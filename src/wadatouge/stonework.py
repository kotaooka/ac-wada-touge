from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

FLAT = np.array([127.5, 127.5, 255.0])
BUMPY = ("rubble", "weirface", "v_kenchi", "v_kenchi_moss", "v_drystone", "v_stone", "v_stone_dark")
SOURCES = ("rock_wall_16", "cobblestone_01", "rock_wall_08", "rock_wall_17", "japanese_stone_wall", "concrete_wall_007", "concrete_moss", "forest_leaves_04")


def photo(folder, name, kind, size, repeat=1):
    image = Image.open(Path(folder) / name / f"{kind}.jpg").convert("RGB").resize((size // repeat, size // repeat), Image.LANCZOS)
    return np.tile(np.asarray(image, np.float32), (repeat, repeat, 1))


def cloud(seed, scale, size):
    k = size / 1024
    sigma = tuple(s * k for s in scale) if isinstance(scale, tuple) else scale * k
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((size, size)), sigma, mode="wrap")
    return f / f.std()


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def turned(a):
    n = len(a)
    y, x = np.mgrid[:n, :n]
    return gaussian_filter(a, (0.5, 0.5, 0), mode="wrap")[(y - x) % n, (x + y) % n]


def turned_relief(relief):
    t = turned(relief)
    x, y = t[..., 0] - 127.5, t[..., 1] - 127.5
    return np.stack([(x - y) * 0.7071 + 127.5, (x + y) * 0.7071 + 127.5, t[..., 2]], -1)


def height(relief):
    n = (relief - 127.5) / 127.5
    up = np.maximum(n[..., 2], 0.2)
    k = np.fft.fftfreq(len(relief)) * 2 * np.pi
    kx, ky = np.meshgrid(k, k)
    d = kx**2 + ky**2
    d[0, 0] = 1
    h = np.real(np.fft.ifft2((1j * kx * np.fft.fft2(n[..., 0] / up) + 1j * ky * np.fft.fft2(n[..., 1] / up)) / d))
    return (h - h.mean()) / h.std()


def hollows(relief, reach=14, low=0.15, high=1.1):
    h = height(relief)
    return ramp(gaussian_filter(h, reach * len(h) / 1024, mode="wrap") - h, low, high)


def evened(a, strength=0.85):
    shade = gaussian_filter(a.mean(-1), len(a) / 7, mode="wrap")
    return a * ((shade.mean() / shade) ** strength)[..., None]


def toned(a, level, keep=1.0, tint=(1.0, 1.0, 1.0)):
    grey = a.mean(-1, keepdims=True)
    return (grey + (a - grey) * keep) / a.mean() * level * np.array(tint)


def spread(seed, size, amount, extra=0.0, edge=(0.25, 1.0)):
    k = cloud(seed, (46, 30), size) * 0.55 + cloud(seed + 1, 9, size) * 0.4 + cloud(seed + 2, 2.2, size) * 0.22 + amount + extra
    return 0.94 * ramp(k, *edge)


def carpet(folder, size, level=46, seed=900):
    moss = toned(photo(folder, "concrete_moss", "Diffuse", size), level, 0.45, (1.0, 1.04, 0.82))
    return moss * (1 + 0.1 * cloud(seed, 1.1, size) + 0.08 * cloud(seed + 1, 5, size))[..., None]


def grown(base, relief, moss, cover, pit=None):
    k = cover[..., None]
    shade = 1.0 if pit is None else (1 - 0.4 * pit)[..., None]
    return base * (1 - k) + moss * shade * k, relief * (1 - 0.6 * k) + FLAT * 0.6 * k


def streaked(base, seed, amount, colour=(34, 34, 30)):
    size = len(base)
    runs = cloud(seed, (120, 5), size) * 0.6 + cloud(seed + 1, (45, 20), size) * 0.55 + cloud(seed + 2, 2, size) * 0.12
    k = (amount * ramp(runs, -0.3, 1.5))[..., None]
    return base * (1 - k) + np.array(colour) * k


def damp(base, rows, low, high, seed, amount=0.45):
    size = len(base)
    above = (rows - np.arange(size)[:, None] / size) * 3.0
    k = (amount * ramp(high - above + 0.06 * cloud(seed, 10, size) + 0.03 * cloud(seed + 1, 2, size), low, high))[..., None]
    return base * (1 - k) + np.array([40, 36, 28]) * k


def picture(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def laid(folder, name, size, level, keep, tint, moss, seed, amount, pull=1.0, diagonal=False, repeat=1, streaks=0.0, foot=False, reach=14, sink=0.35):
    face = evened(photo(folder, name, "Diffuse", size, repeat))
    relief = photo(folder, name, "nor_dx", size, repeat)
    if diagonal:
        face, relief = turned(face), turned_relief(relief)
    pit = hollows(relief, reach)
    face = toned(face, level, keep, tint) * (1 - sink * pit)[..., None]
    if streaks:
        face = streaked(face, seed + 20, streaks)
    if foot:
        face = damp(face, 1.0, 0.0, 0.3, seed + 30)
    return grown(face, relief, moss, spread(seed, size, amount, pull * pit), pit)


def weir(folder, size, moss, seed=960):
    face = evened(photo(folder, "rock_wall_08", "Diffuse", size))
    relief = photo(folder, "rock_wall_08", "nor_dx", size)
    pit = hollows(relief)
    face = toned(face, 46, 0.45, (1.0, 1.0, 0.93)) * (1 - 0.4 * pit)[..., None]
    y, x = np.mgrid[:size, :size] / size
    fall = ramp(0.3 - abs(x - 0.5 + 0.05 * cloud(seed, (80, 12), size)) + 0.05 * cloud(seed + 1, (60, 3), size), 0.0, 0.2)
    face = face * (1 - 0.42 * fall)[..., None] + np.array([70, 76, 74]) * (0.1 * fall * ramp(cloud(seed + 2, (30, 1.5), size), 0.8, 2.0))[..., None]
    rim = 1.2 * ramp(0.22 - y, 0.0, 0.2) + 0.9 * ramp(abs(x - 0.5), 0.3, 0.5) - 1.1 * fall
    return grown(face, relief, moss * 0.85, spread(seed + 5, size, -0.1, rim + 0.8 * pit), pit)


def cast(folder, size, moss, litter):
    plain = evened(photo(folder, "concrete_wall_007", "Diffuse", size), 0.6)
    relief = photo(folder, "concrete_wall_007", "nor_dx", size)
    wall = streaked(toned(plain, 84, 0.5, (1.0, 1.0, 0.95)), 970, 0.6)
    stain = (0.4 * ramp(cloud(973, (30, 60), size) + 0.4 * cloud(974, 4, size), 0.3, 1.8))[..., None]
    wall = wall * (1 - stain) + np.array([58, 52, 40]) * stain
    concrete = grown(wall, relief, moss, spread(975, size, -0.25, edge=(0.3, 0.95)))[0]
    y = np.arange(size)[:, None] / size
    lid, face = ramp(0.19 - y, 0.0, 0.03), ramp(y - 0.17, 0.0, 0.03)
    foot = streaked(toned(plain, 70, 0.5, (1.0, 1.0, 0.94)), 980, 0.7)
    foot = damp(foot, 0.72, 0.0, 0.34, 983, 0.6)
    high = 1.9 * ramp(0.55 - y, 0.0, 0.3) * face + 1.1 * lid + 0.9 * ramp(y - 0.6, 0.0, 0.1)
    foot, bumps = grown(foot, relief, moss, spread(985, size, -0.3, high, (0.3, 0.95)))
    leaves = (0.85 * ramp(0.5 * cloud(987, 14, size) + 0.5 * cloud(988, 3, size) + 0.3 * cloud(989, 1.2, size) + 1.5 * lid + 2.2 * ramp(y - 0.67, 0.0, 0.05) - 1.5, 0.0, 0.6))[..., None]
    return concrete, foot * (1 - leaves) + litter * leaves, bumps * (1 - 0.5 * leaves) + FLAT * 0.5 * leaves


def pictures(folder, size=1024, large=2048):
    moss, thick = carpet(folder, size), carpet(folder, large)
    litter = toned(photo(folder, "forest_leaves_04", "Diffuse", size), 50, 0.45, (1.04, 0.97, 0.84))
    made = {
        "masonry": laid(folder, "rock_wall_16", large, 60, 0.45, (1.0, 0.99, 0.92), thick, 910, 0.7, 1.1, diagonal=True, foot=True, sink=0.65),
        "blocks": laid(folder, "cobblestone_01", large, 74, 0.25, (1.0, 1.0, 0.96), thick, 915, 0.05, 0.9, diagonal=True, streaks=0.3),
        "v_kenchi": laid(folder, "cobblestone_01", size, 98, 0.2, (1.0, 1.0, 0.97), moss, 920, -0.75, 0.5, diagonal=True, streaks=0.3),
        "v_kenchi_moss": laid(folder, "cobblestone_01", size, 66, 0.25, (1.0, 1.0, 0.94), moss, 925, 0.25, 0.9, diagonal=True, streaks=0.35),
        "v_drystone": laid(folder, "rock_wall_08", size, 58, 0.5, (1.0, 1.0, 0.92), moss, 930, 0.3, 1.0),
        "rubble": laid(folder, "rock_wall_17", size, 62, 0.3, (1.0, 1.0, 0.94), moss, 935, 0.15, 1.1, reach=10),
        "v_stone": laid(folder, "japanese_stone_wall", size, 104, 0.55, (1.04, 1.0, 0.9), moss, 940, -0.6, 0.7, repeat=2, streaks=0.25, reach=7),
        "v_stone_dark": laid(folder, "rock_wall_08", size, 62, 0.5, (0.98, 1.0, 0.9), moss, 945, 0.1, 1.0),
        "weirface": weir(folder, size, moss),
    }
    out = {}
    for name, (face, relief) in made.items():
        out[name], out[f"{name}_nm"] = picture(face), picture(relief)
    concrete, foot, bumps = cast(folder, size, moss, litter)
    out["concrete"], out["footwall"], out["footwall_nm"] = picture(concrete), picture(foot), picture(bumps)
    return out
