import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

SIZE = 512


def keys(size=SIZE, cell=30, bar=7):
    plate = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(plate)
    for j, y in enumerate(range(-cell, size + cell, cell)):
        for i, x in enumerate(range(-cell, size + cell, cell)):
            if (i + j) % 2:
                draw.rectangle((x + 3, y + 3, x + cell - 3, y + 3 + bar), fill=255)
                draw.rectangle((x + cell // 2 - bar // 2, y + 3, x + cell // 2 + bar // 2 + 1, y + cell - 4), fill=255)
            else:
                draw.rectangle((x + 3, y + 3, x + 3 + bar, y + cell - 3), fill=255)
                draw.rectangle((x + 3, y + cell // 2 - bar // 2, x + cell - 4, y + cell // 2 + bar // 2 + 1), fill=255)
    return plate


def relief(size=SIZE):
    centre, half = size / 2, size / 2
    y, x = np.mgrid[:size, :size]
    far = np.hypot(x - centre, y - centre) / half
    plate = Image.composite(keys(size), Image.new("L", (size, size), 0), Image.fromarray(((far < 0.8) & (far > 0.2)).astype(np.uint8) * 255))
    draw = ImageDraw.Draw(plate)

    def ring(outer, inner, tone):
        box = [centre - half * outer, centre - half * outer, centre + half * outer, centre + half * outer]
        draw.ellipse(box, outline=tone, width=max(1, round(half * (outer - inner))))

    ring(0.995, 0.93, 200)
    ring(0.86, 0.82, 255)
    ring(0.185, 0.16, 255)
    draw.ellipse([centre - half * 0.1, centre - half * 0.1, centre + half * 0.1, centre + half * 0.1], fill=255)
    for side in (-1, 1):
        at = centre + side * half * 0.7
        draw.ellipse([at - 16, centre - 12, at + 16, centre + 12], fill=160)
        draw.ellipse([at - 5, centre - 7, at + 5, centre + 7], fill=0)
    return gaussian_filter(np.asarray(plate, float) / 255, 1.2), far


def lid(seed=64):
    high, far = relief()
    rng = np.random.default_rng(seed)
    speck = gaussian_filter(rng.standard_normal(high.shape), 1.0) * 2.5
    patch = gaussian_filter(rng.standard_normal(high.shape), 28)
    patch /= patch.std()
    slope = np.gradient(gaussian_filter(high, 1.5), axis=0) + np.gradient(gaussian_filter(high, 1.5), axis=1)
    tone = 0.42 + 0.34 * high - 2.2 * slope + 0.03 * speck + 0.04 * patch
    iron = np.array([96, 100, 108]) * tone[..., None]
    rust = np.clip(0.5 * patch - 0.2, 0, 0.5)[..., None] * (1 - high[..., None])
    iron = iron * (1 - rust) + np.array([92, 62, 44]) * tone[..., None] * rust * 1.4
    dirt = np.clip(0.75 - high * 1.2, 0, 1)[..., None] * 0.35
    iron = iron * (1 - dirt) + np.array([52, 50, 46]) * dirt
    road = np.array([60, 60, 62]) * (1 + 0.05 * speck)[..., None]
    out = np.where((far < 1.0)[..., None], iron, road)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
