import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

SIZE = 1024
METRES = 3.0


def load(path):
    return np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)).astype(np.float32)


def blotch(seed, scale):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((SIZE, SIZE)), scale, mode="wrap")
    return f / f.std()


def mossed(base, seed, amount, colour=(62, 74, 34)):
    k = np.clip(blotch(seed, (40, 18)) * 0.5 + blotch(seed + 1, 5) * 0.22 + amount, 0, 0.85)[..., None]
    return base * (1 - k) + np.array(colour) * (0.75 + 0.5 * base.mean(-1, keepdims=True) / 128) * k


def net(base, pitch=SIZE // 24):
    lines = Image.new("L", (SIZE * 2, SIZE * 2), 0)
    draw = ImageDraw.Draw(lines)
    step = SIZE * 2 // (SIZE // pitch)
    for c in range(-SIZE * 2, SIZE * 4, step):
        draw.line([(c, 0), (c + SIZE * 2, SIZE * 2)], fill=255, width=3)
        draw.line([(c, SIZE * 2), (c + SIZE * 2, 0)], fill=255, width=3)
    mask = np.asarray(lines.resize((SIZE, SIZE), Image.BOX)).astype(np.float32)[..., None] / 255
    shadow = np.roll(mask, (3, 2), (0, 1))
    return base * (1 - 0.35 * shadow) * (1 - 0.75 * mask) + np.array([118, 112, 98]) * 0.75 * mask


def pictures(folder):
    concrete = load(folder / "concrete_wall_006" / "Diffuse.jpg")
    rock = load(folder / "lichen_rock" / "Diffuse.jpg")
    litter = load(folder / "forest_leaves_04" / "Diffuse.jpg")
    stone = load(folder / "mossy_stone_wall" / "Diffuse.jpg")
    streak = np.clip(blotch(3, (90, 6)) * 0.12, -0.25, 0.25)[..., None]
    grey = concrete / concrete.mean() * 112 * (1 - np.abs(streak))
    mortar = mossed(grey * 1.08, 11, 0.02, (70, 74, 52))
    beam = np.zeros((SIZE, SIZE), bool)
    wide = SIZE // 9
    beam[:wide] = beam[:, :wide] = beam[SIZE // 2 : SIZE // 2 + wide] = beam[:, SIZE // 2 : SIZE // 2 + wide] = True
    soft = gaussian_filter(beam.astype(np.float32), 1.2, mode="wrap")[..., None]
    shade = np.clip(np.roll(beam, (26, 14), (0, 1)).astype(np.float32) - beam, 0, 1)
    inner = net(litter * 0.5 + rock * 0.45) * (1 - 0.5 * gaussian_filter(shade, 6, mode="wrap")[..., None])
    made = {
        "masonry": mossed(stone * 0.95, 21, 0.22),
        "concrete": mossed(grey, 31, 0.12),
        "mortar": mortar,
        "net": net(mossed(rock * 0.55 + grey * 0.5, 41, 0.1)),
        "frame": mossed(grey, 51, 0.1) * soft + inner * (1 - soft),
    }
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in made.items()}


def signs(font):
    from PIL import ImageFont

    banner = Image.new("RGB", (1024, 128), (232, 234, 238))
    draw = ImageDraw.Draw(banner)
    big = ImageFont.truetype(font, 74)
    parts = (("豪雨・豪雪・地震時は", (36, 60, 140)), ("通行止", (196, 32, 36)))
    x = (1024 - sum(draw.textlength(t, font=big) for t, _ in parts)) / 2
    for text, colour in parts:
        draw.text((x, 18), text, font=big, fill=colour)
        x += draw.textlength(text, font=big)
    trail = Image.new("RGB", (512, 128), (66, 42, 30))
    draw = ImageDraw.Draw(trail)
    draw.text((34, 12), "和田峠・陣馬山", font=ImageFont.truetype(font, 56), fill=(238, 232, 220))
    draw.text((34, 80), "Wada Pass 1.7km", font=ImageFont.truetype(font, 32), fill=(238, 232, 220))
    return {"banner": banner, "trail": trail}


def steel_grate():
    a = np.full((128, 512, 3), 24, np.float32)
    a[:, ::16] = a[:, 1::16] = a[:, 2::16] = (112, 104, 92)
    for y in (0, 30, 62, 94, 122):
        a[y : y + 6] = (128, 120, 106)
    a[:, :6] = a[:, 250:262] = (120, 112, 100)
    return Image.fromarray(a.astype(np.uint8))
