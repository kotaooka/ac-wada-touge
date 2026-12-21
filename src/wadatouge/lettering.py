from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

ZEN = "ZenMaruGothic-"
MARU, NOTO = "HGRSMP.TTF", "NotoSansJP-"
PENS = {
    "road": ((ZEN + "Bold.ttf", 0.0), (MARU, 0.022), ("BIZ-UDGothicB.ttc", 0.0)),
    "brush": ((ZEN + "Black.ttf", 0.0), (MARU, 0.05), ("BIZ-UDGothicB.ttc", 0.02)),
    "ink": (("HGRGY.TTC", 0.035), ("HGRGYA.TTF", 0.035), ("YujiBoku-Regular.ttf", 0.03), ("HGRSKP.TTF", 0.035), ("yumindb.ttf", 0.035), ("BIZ-UDMinchoM.ttc", 0.035)),
    "chisel": (("HGRGY.TTC", 0.0), ("HGRGYA.TTF", 0.0), ("YujiBoku-Regular.ttf", 0.0), ("HGRSKP.TTF", 0.0), ("yumindb.ttf", 0.0), ("BIZ-UDMinchoM.ttc", 0.0)),
    "thin": ((ZEN + "Regular.ttf", 0.0), (MARU, 0.008), ("BIZ-UDGothicR.ttc", 0.0)),
    "heavy": (("HGRSGU.TTC", 0.0), (NOTO + "Black.otf", 0.0), ("YuGothB.ttc", 0.02)),
    "print": ((NOTO + "Medium.otf", 0.0), ("YuGothB.ttc", 0.0)),
    "number": (("bahnschrift.ttf", 0.022),),
    "digit": ((MARU, 0.03), (ZEN + "Bold.ttf", 0.0), ("bahnschrift.ttf", 0.022)),
    "maru_l": ((ZEN + "Light.ttf", 0.0), (MARU, 0.0), ("BIZ-UDGothicR.ttc", 0.0)),
    "maru_r": ((ZEN + "Regular.ttf", 0.0), (MARU, 0.006), ("BIZ-UDGothicR.ttc", 0.0)),
    "maru_m": ((ZEN + "Medium.ttf", 0.0), (MARU, 0.014), ("BIZ-UDGothicR.ttc", 0.01)),
    "maru_b": ((ZEN + "Bold.ttf", 0.0), (MARU, 0.024), ("BIZ-UDGothicB.ttc", 0.0)),
    "maru_h": ((ZEN + "Black.ttf", 0.0), (MARU, 0.042), ("BIZ-UDGothicB.ttc", 0.02)),
    "goth_r": ((NOTO + "Regular.otf", 0.0), ("YuGothM.ttc", 0.0), ("BIZ-UDGothicR.ttc", 0.0)),
    "goth_m": ((NOTO + "Medium.otf", 0.0), ("YuGothM.ttc", 0.008), ("BIZ-UDGothicR.ttc", 0.008)),
    "goth_b": ((NOTO + "Bold.otf", 0.0), ("YuGothB.ttc", 0.0), ("BIZ-UDGothicB.ttc", 0.0)),
    "goth_h": ((NOTO + "Black.otf", 0.0), ("HGRSGU.TTC", 0.0), ("YuGothB.ttc", 0.025)),
    "kai": (("HGRSKP.TTF", 0.0), ("YujiSyuku-Regular.ttf", 0.0), ("yumindb.ttf", 0.0), ("BIZ-UDMinchoM.ttc", 0.0)),
    "kai_b": (("YujiBoku-Regular.ttf", 0.022), ("HGRSKP.TTF", 0.03), ("yumindb.ttf", 0.02), ("BIZ-UDMinchoM.ttc", 0.03)),
    "kyo": (("KleeOne-SemiBold.ttf", 0.0), ("HGRKK.TTC", 0.012), ("UDDigiKyokashoN-R.ttc", 0.0), ("yumindb.ttf", 0.0)),
    "min": (("HGRME.TTC", 0.0), ("yumindb.ttf", 0.0), ("BIZ-UDMinchoM.ttc", 0.01)),
    "fude": (("PottaOne-Regular.ttf", 0.0), ("HGRGY.TTC", 0.06), ("HGRPP1.TTC", 0.0), ("yumindb.ttf", 0.05)),
    "fat": (("HGRGY.TTC", 0.06), ("HGRGYA.TTF", 0.06), ("YujiBoku-Regular.ttf", 0.06), ("HGRSKP.TTF", 0.07), ("yumindb.ttf", 0.06), ("BIZ-UDMinchoM.ttc", 0.07)),
    "sign": (("YujiBoku-Regular.ttf", 0.012), ("HGRSKP.TTF", 0.03), ("HGRGY.TTC", 0.06), ("yumindb.ttf", 0.06), ("BIZ-UDMinchoM.ttc", 0.07)),
    "marker": (("YuseiMagic-Regular.ttf", 0.0), (MARU, 0.02), ("BIZ-UDGothicB.ttc", 0.0)),
}
FOLDERS = [Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"]


def use(folder):
    if Path(folder) not in FOLDERS:
        FOLDERS.insert(0, Path(folder))
        chosen.cache_clear()
        load.cache_clear()


@cache
def chosen(font, pen):
    for name, stroke in PENS[pen]:
        for folder in (Path(font).parent, *FOLDERS):
            if (folder / name).exists():
                return str(folder / name), stroke
    return str(font), PENS[pen][-1][1]


@cache
def load(font, pen, size):
    return ImageFont.truetype(chosen(str(font), pen)[0], size)


SWAPS = {"～": "〜", "－": "−", "〜": "～", "−": "－"}


def spell(face, text):
    return "".join(SWAPS[c] if c in SWAPS and face.getmask(c).getbbox() is None else c for c in text)


def stroke(font, pen, high):
    return round(high * chosen(str(font), pen)[1])


def write(draw, font, text, at, high, ink, pen="road", anchor="mm", wide=None, gap=0.0):
    text = spell(load(str(font), pen, int(high)), text)
    if wide:
        high = min(high, high * wide / (draw.textlength(text, font=load(str(font), pen, int(high))) + gap * high * (len(text) - 1)))
    face, bold = load(str(font), pen, int(high)), stroke(font, pen, high)
    if not gap:
        draw.text(at, text, font=face, fill=ink, anchor=anchor, stroke_width=bold, stroke_fill=ink)
        return
    widths = [draw.textlength(letter, font=face) for letter in text]
    x = at[0] - {"l": 0, "m": 0.5, "r": 1}[anchor[0]] * (sum(widths) + gap * high * (len(text) - 1))
    for letter, wide_ in zip(text, widths):
        draw.text((x, at[1]), letter, font=face, fill=ink, anchor="l" + anchor[1], stroke_width=bold, stroke_fill=ink)
        x += wide_ + gap * high


TURNED = "ー〜～…─"


def upright(draw, font, letter, at, high, ink, pen="road", wide=None):
    if letter not in TURNED:
        write(draw, font, letter, at, high, ink, pen, "mm", wide)
        return
    face = load(str(font), pen, int(high))
    letter = spell(face, letter)
    if wide:
        high = min(high, high * wide / draw.textlength(letter, font=face))
        face = load(str(font), pen, int(high))
    side = int(high * 2)
    stamp = Image.new("L", (side, side), 0)
    ImageDraw.Draw(stamp).text((side / 2, side / 2), letter, font=face, fill=255, anchor="mm", stroke_width=stroke(font, pen, high), stroke_fill=255)
    draw.bitmap((int(at[0] - side / 2), int(at[1] - side / 2)), stamp.transpose(Image.Transpose.TRANSPOSE), fill=ink)


def painted(image, font, text, area, ink, pen="maru_m", seed=0, down=False, shake=0.05, fill=0.86, thin=0.0, squeeze=1.0):
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = area
    n = len(text)
    cell = ((x1 - x0), (y1 - y0) / n) if down else ((x1 - x0) / n, (y1 - y0))
    high = min(cell[0] / squeeze, cell[1]) * fill
    face, bold = load(str(font), pen, int(high * 2)), stroke(font, pen, high * 2)
    layer = Image.new("L", image.size, 0)
    for i, letter in enumerate(spell(face, text)):
        if letter.isspace():
            continue
        side = int(high * 3.2)
        stamp = Image.new("L", (side, side), 0)
        ImageDraw.Draw(stamp).text((side / 2, side / 2), letter, font=face, fill=255, anchor="mm", stroke_width=bold, stroke_fill=255)
        if down and letter in TURNED:
            stamp = stamp.transpose(Image.Transpose.TRANSPOSE)
        grow = 1 + rng.uniform(-shake, shake)
        size = (max(int(side / 2 * grow * squeeze), 1), max(int(side / 2 * grow), 1))
        stamp = stamp.resize(size, Image.Resampling.LANCZOS).rotate(rng.uniform(-shake, shake) * 70, resample=Image.Resampling.BICUBIC)
        cx = x0 + cell[0] * (0.5 if down else i + 0.5) + rng.uniform(-shake, shake) * high * 0.6
        cy = y0 + cell[1] * (i + 0.5 if down else 0.5) + rng.uniform(-shake, shake) * high * 0.6
        layer.paste(255, (int(cx - size[0] / 2), int(cy - size[1] / 2)), stamp)
    mask = np.asarray(layer).astype(float) / 255
    if thin:
        streak = noise(seed + 40, mask.shape, (2.5, 9) if down else (9, 2.5)) * 0.6 + noise(seed + 41, mask.shape, 14) * 0.7
        mask = mask * (1 - thin * step(streak, -0.2, 1.5))
    image.paste(ink, (0, 0), Image.fromarray((mask * 255).astype(np.uint8)))


def stretched(image, font, text, centre, high, ink, wide, pen="number"):
    big = load(str(font), pen, 400)
    mask = Image.new("L", (1200, 700), 0)
    ImageDraw.Draw(mask).text((600, 350), text, font=big, fill=255, anchor="mm", stroke_width=max(stroke(font, pen, 400), 1))
    mask = mask.crop(mask.getbbox()).resize((int(wide), int(high)), Image.Resampling.LANCZOS)
    image.paste(ink, (int(centre[0] - wide / 2), int(centre[1] - high / 2)), mask)


def fitted(image, font, text, area, ink, pen="heavy"):
    big = load(str(font), pen, 160)
    mask = Image.new("L", (180 * len(text) + 80, 260), 0)
    ImageDraw.Draw(mask).text((40, 130), spell(big, text), font=big, fill=255, anchor="lm", stroke_width=stroke(font, pen, 160))
    mask = mask.crop(mask.getbbox())
    x0, y0, x1, y1 = (int(v) for v in area)
    image.paste(ink, (x0, y0), mask.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS))


def lines(draw, font, left, right, rows, ink, text, high=7, pen="maru_m"):
    for y, row in zip(rows, text):
        if row:
            write(draw, font, row, (left, y), max(high * 1.5, 9), ink, pen, "lm", right - left)


def smooth(size, paint, scale=4):
    big = Image.new("RGB", (size[0] * scale, size[1] * scale))
    paint(ImageDraw.Draw(big), scale)
    return big.resize(size, Image.Resampling.LANCZOS)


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
