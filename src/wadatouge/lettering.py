from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

PENS = {
    "road": (("HGRSMP.TTF", "BIZ-UDGothicB.ttc"), 0.022),
    "brush": (("HGRSMP.TTF", "BIZ-UDGothicB.ttc"), 0.05),
    "ink": (("HGRGY.TTC", "HGRGYA.TTF", "HGRSKP.TTF", "yumindb.ttf", "BIZ-UDMinchoM.ttc"), 0.035),
    "chisel": (("HGRGY.TTC", "HGRGYA.TTF", "HGRSKP.TTF", "yumindb.ttf", "BIZ-UDMinchoM.ttc"), 0.0),
    "thin": (("HGRSMP.TTF", "BIZ-UDGothicR.ttc"), 0.008),
    "heavy": (("HGRSGU.TTC", "YuGothB.ttc"), 0.0),
    "print": (("NotoSansJP-Medium.otf", "YuGothB.ttc"), 0.0),
    "number": (("bahnschrift.ttf",), 0.022),
}


@cache
def load(font, pen, size):
    folder = Path(font).parent
    for name in PENS[pen][0]:
        if (folder / name).exists():
            return ImageFont.truetype(str(folder / name), size)
    return ImageFont.truetype(str(font), size)


def write(draw, font, text, at, high, ink, pen="road", anchor="mm", wide=None):
    if wide:
        high = min(high, high * wide / draw.textlength(text, font=load(str(font), pen, int(high))))
    stroke = round(high * PENS[pen][1])
    draw.text(at, text, font=load(str(font), pen, int(high)), fill=ink, anchor=anchor, stroke_width=stroke, stroke_fill=ink)


def stretched(image, font, text, centre, high, ink, wide):
    big = load(str(font), "number", 400)
    mask = Image.new("L", (900, 600), 0)
    ImageDraw.Draw(mask).text((450, 300), text, font=big, fill=255, anchor="mm", stroke_width=1)
    mask = mask.crop(mask.getbbox()).resize((int(wide), int(high)), Image.Resampling.LANCZOS)
    image.paste(ink, (int(centre[0] - wide / 2), int(centre[1] - high / 2)), mask)


def fitted(image, font, text, area, ink, pen="heavy"):
    big = load(str(font), pen, 160)
    mask = Image.new("L", (180 * len(text) + 80, 260), 0)
    ImageDraw.Draw(mask).text((40, 130), text, font=big, fill=255, anchor="lm", stroke_width=round(160 * PENS[pen][1]))
    mask = mask.crop(mask.getbbox())
    x0, y0, x1, y1 = (int(v) for v in area)
    image.paste(ink, (x0, y0), mask.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS))


FILLER = "この附近の通行には充分注意して下さい。工事関係者以外の立入りはご遠慮願います。林道内での火気の取扱いは禁止されています。"


def lines(draw, font, left, right, rows, ink, seed, high=7):
    rng = np.random.default_rng(seed)
    face = load(str(font), "print", max(int(high * 1.5), 6))
    for y in rows:
        k = int(rng.integers(len(FILLER)))
        text = (FILLER + FILLER)[k : k + max(int((right - left) * rng.uniform(0.75, 1) / (high * 1.5)), 1)]
        draw.text((left, y), text, font=face, fill=ink, anchor="lm")


def noise(seed, shape, scale):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), scale, mode="reflect")
    return f / f.std()


def step(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def weathered(image, seed, rust=0.1, fade=0.1, edge=0.35, specks=0.1, stain=0.0, tint=None):
    a = np.asarray(image.convert("RGB")).astype(float)
    shape = a.shape[:2]
    unit = min(shape) / 256
    a = a * (1 - fade) + a.mean((0, 1)) * fade
    if tint:
        a = a * (1 - tint[1]) + np.array(tint[0], float) * a.mean(-1, keepdims=True) / 200 * tint[1]
    a = a * (1 + 0.03 * noise(seed, shape, 22 * unit) + 0.018 * noise(seed + 1, shape, 1.2 * unit) + 0.012 * noise(seed + 2, shape, (40 * unit, 1.5 * unit)))[..., None]
    y, x = (np.minimum(np.arange(n), n - 1 - np.arange(n)) / (34 * unit) for n in shape)
    border = np.exp(-np.minimum(y[:, None], x[None])) * step(noise(seed + 3, shape, 9 * unit) + 0.5 * noise(seed + 4, shape, 2 * unit), -0.6, 1.4)
    blot = step(noise(seed + 5, shape, 17 * unit) + 0.6 * noise(seed + 6, shape, 3 * unit), 0.2, 2.6)
    dots = step(noise(seed + 7, shape, 1.7 * unit) + 0.7 * noise(seed + 8, shape, 14 * unit), 1.75, 2.3)
    red = step(noise(seed + 9, shape, (14 * unit, 5 * unit)) + 0.5 * noise(seed + 10, shape, 2 * unit), 0.9, 2.5)
    for mask, colour in ((border * edge, (84, 84, 58)), (blot * stain, (126, 104, 62)), (dots * min(specks * 1.6, 0.9), (50, 52, 36)), (red * rust, (112, 64, 36))):
        a = a * (1 - mask[..., None]) + np.array(colour, float) * mask[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
