from pathlib import Path

import numpy as np
from PIL import Image

from . import trunks

NEAR, MIDDLE = 15.0, 30.0
SIZE = 2048
CELLS = np.array([[0, 0], [0.5, 0], [0, 0.5], [0.5, 0.5]])
SPRAYS, BOUGHS = (0, 1), (2, 3)
# bottom, top, then the left and right edge at the bottom and at the top; the empty margin of a picture costs as much to draw as its leaves
SHAPES = np.array([
    [0.0, 1.0, 0.305, 0.775, 0.059, 0.786], [0.0, 0.97, 0.225, 0.615, 0.224, 1.0],
    [0.0, 1.0, 0.185, 0.795, 0.0, 0.797], [0.0, 1.0, 0.125, 0.875, 0.125, 0.901],
])
TINT = (1.07, 1.06, 1.3)
UP = np.array([0, 0.75, 0])


def picture(folder):
    half = SIZE // 2
    atlas = Image.new("RGBA", (SIZE, SIZE))
    for i, name in enumerate(("spray_a", "spray_b", "bough_a", "bough_b")):
        atlas.paste(Image.open(Path(folder) / f"{name}.png").convert("RGBA"), (half * (i % 2), half * (i // 2)))
    a = np.asarray(atlas, float)
    a[..., :3] *= TINT
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def along(spine, t):
    k = np.clip((t * 2).astype(int), 0, 1)
    row = np.arange(len(spine))
    return spine[row, k] + (spine[row, k + 1] - spine[row, k]) * (t * 2 - k)[:, None], unit(spine[row, k + 1] - spine[row, k])


def faces(count):
    return (np.array([[0, 2, 1], [1, 2, 3], [0, 1, 2], [1, 3, 2]])[None] + 4 * np.arange(count)[:, None, None]).reshape(-1, 3)


def quads(base, way, flat, size, wide, kinds, rng):
    kind = rng.choice(kinds, len(base))
    low, high, *edge = SHAPES[kind].T
    x = np.stack(edge, 1)
    y = np.stack([low, low, high, high], 1)
    uv = CELLS[kind][:, None] + np.stack([x, 1 - y], -1) / 2
    across = (x - 0.5) * np.where(rng.random(len(base)) < 0.5, -1, 1)[:, None] * wide[:, None]
    return base[:, None] + flat[:, None] * across[..., None] + way[:, None] * (y * size[:, None])[..., None], uv


def part(p, uv, normal):
    return p.reshape(-1, 3), uv.reshape(-1, 2), np.broadcast_to(normal, p.shape).reshape(-1, 3), faces(len(p))


def boughs(card, spine, rng):
    way = spine[:, 2] - spine[:, 0]
    size = np.linalg.norm(way, axis=1)
    across = card[:, 1] - card[:, 0]
    p, uv = quads(spine[:, 0], unit(way), unit(across), size * 1.04, np.linalg.norm(across, axis=1), BOUGHS, rng)
    return part(p, uv, unit(unit(p - spine[:, :1] + [0, 0.4, 0] * size[:, None, None]) + UP))


def tips(spine, reach, rng):
    count = len(spine)
    base, way = along(spine, rng.uniform(0.35, 0.68, count))
    level = unit(np.cross(way, [0.0, 1.0, 0.0]) + [1e-6, 0, 0])
    turn = rng.choice((-1, 1), count) * rng.uniform(0.0, 0.9, count)
    out = unit(way * np.cos(turn)[:, None] + level * np.sin(turn)[:, None] + np.c_[np.zeros(count), rng.normal(0.18, 0.3, count), np.zeros(count)])
    flat = unit(np.cross(out, [0.0, 1.0, 0.0]) + [1e-6, 0, 0])
    roll = rng.choice((-1, 1), count) * rng.uniform(0.2, 1.3, count)
    flat = flat * np.cos(roll)[:, None] + np.cross(out, flat) * np.sin(roll)[:, None]
    size = np.clip(0.55 * reach, 0.65, 1.5) * rng.uniform(0.82, 1.2, count)
    normal = unit(unit(base + out * size[:, None] / 2 - spine[:, 0] + [0, 0.4, 0]) + UP + rng.normal(0, 0.18, (count, 3)))
    return part(*quads(base, out, flat, size, size * rng.uniform(0.95, 1.2, count), SPRAYS, rng), normal[:, None])


def crown(leaf, distance, per=6):
    p = leaf[0]
    card = np.asarray(p, float).reshape(-1, per, 3)
    spine = card.reshape(len(card), 3, 2, 3).mean(2)
    rng = np.random.default_rng(trunks.seeded(*spine[:, 0, [0, 2]].mean(0)))
    parts = [boughs(card, spine, rng)]
    share = 0.55 if distance < NEAR else 0.3 if distance < MIDDLE else 0
    if share:
        reach = np.linalg.norm(np.diff(spine, axis=1), axis=2).sum(1)
        some = np.sort(rng.permutation(len(card))[: int(share * len(card))])
        parts.append(tips(spine[some], reach[some], rng))
    x, uv, n, t = trunks.joined(parts)
    x[:, 1] = np.minimum(x[:, 1], card[:, :, 1].max())
    return x, uv, n, t
