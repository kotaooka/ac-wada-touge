import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter

from . import ironwork
from .lettering import fitted
from .lettering import load as face
from .lettering import weathered as dirty

SIZE = 1024
METRES = 3.0


def load(path):
    return np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)).astype(np.float32)


def blotch(seed, scale):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((SIZE, SIZE)), scale, mode="wrap")
    return f / f.std()


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return (t * t * (3 - 2 * t))[..., None]


def mossed(base, seed, amount, colour=(58, 62, 40), where=None):
    k = blotch(seed, (40, 18)) * 0.5 + blotch(seed + 1, 5) * 0.3 + blotch(seed + 2, 1.5) * 0.15 + amount
    if where is not None:
        k = k + where
    k = 0.8 * ramp(k, 0.35, 1.3)
    light = np.clip(base.mean(-1, keepdims=True) / max(base.mean(), 1), 0.4, 1.5)
    return base * (1 - k) + np.array(colour) * (0.55 + 0.45 * light) * k


def grimed(base, seed, amount=0.55, lichen=0.5):
    runs = blotch(seed, (110, 5)) * 0.6 + blotch(seed + 1, (45, 22)) * 0.6 + blotch(seed + 2, 2) * 0.12
    dark = amount * ramp(runs, -0.4, 1.5)
    out = base * (1 - dark) + np.array([40, 40, 36]) * dark
    spots = blotch(seed + 3, 2.2) * 0.7 + blotch(seed + 4, 30) * 0.5
    pale = lichen * ramp(spots, 1.25, 1.7)
    return out * (1 - pale) + np.array([138, 140, 130]) * pale


def greyed(base, level, keep=0.2):
    grey = base.mean(-1, keepdims=True)
    return (grey + (base - grey) * keep) / base.mean() * level * np.array([1.01, 1.0, 0.96])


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
    grey = grimed(greyed(concrete, 92), 3)
    mortar = mossed(grimed(greyed(concrete, 84), 13, 0.65, 0.3), 11, -0.1)
    beam = np.zeros((SIZE, SIZE), bool)
    wide = SIZE // 9
    beam[:wide] = beam[:, :wide] = beam[SIZE // 2 : SIZE // 2 + wide] = beam[:, SIZE // 2 : SIZE // 2 + wide] = True
    soft = gaussian_filter(beam.astype(np.float32), 1.2, mode="wrap")[..., None]
    shade = np.clip(np.roll(beam, (26, 14), (0, 1)).astype(np.float32) - beam, 0, 1)
    inner = net(mossed(greyed(rock, 62, 0.55) * 0.8 + litter * 0.12, 57, 0.15)) * (1 - 0.5 * gaussian_filter(shade, 6, mode="wrap")[..., None])
    made = {
        "blocks": mossed(grimed(blocks(), 63, 0.5, 0.75), 61, -0.1, where=joints()),
        "masonry": mossed(grimed(greyed(stone, 88, 0.35), 23, 0.35, 0.5), 21, 0.1),
        "concrete": mossed(grey, 31, -0.05),
        "mortar": mortar,
        "net": net(mossed(rock * 0.55 + grey * 0.5, 41, 0.1)),
        "frame": mossed(grey, 51, 0.1) * soft + inner * (1 - soft),
    }
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in made.items()}


def rusted(base, seed, amount):
    shape = base.shape[:2]
    rng = np.random.default_rng(seed)
    f = gaussian_filter(rng.standard_normal(shape), (26, 5), mode="wrap")
    g = gaussian_filter(rng.standard_normal(shape), 2, mode="wrap")
    k = amount * ramp(f / f.std() + 0.5 * g / g.std(), 0.7, 2.0)
    return base * (1 - k) + np.array([98, 62, 40]) * k


def weathered_rail(seed=5, shape=(256, 1024)):
    rng = np.random.default_rng(seed)

    def cloud(scale):
        f = gaussian_filter(rng.standard_normal(shape), scale, mode="wrap")
        return f / f.std()

    down = np.linspace(0, 1, shape[0])[:, None]
    base = np.array([168, 168, 160]) * (1 + 0.04 * cloud((2, 14)) - 0.1 * down)[..., None]
    drip = 0.6 * ramp(cloud((60, 2.5)) + 0.6 * cloud((8, 20)) + 0.8 * down, 0.5, 2.3)
    out = base * (1 - drip) + np.array([66, 68, 58]) * drip
    algae = 0.65 * ramp(cloud((6, 24)) * 0.7 + cloud(2) * 0.3 + 1.4 * down, 1.3, 2.4)
    out = out * (1 - algae) + np.array([72, 80, 52]) * algae
    return Image.fromarray(np.clip(rusted(out, seed + 1, 0.45), 0, 255).astype(np.uint8))


def with_window(base):
    image = picture(base)
    draw = ImageDraw.Draw(image)
    draw.rectangle((150, 140, 362, 320), fill=(120, 118, 110))
    for x in (160, 260):
        draw.rectangle((x, 150, x + 92, 310), fill=(38, 46, 52))
        draw.polygon([(x + 10, 310), (x + 60, 150), (x + 80, 150), (x + 30, 310)], fill=(52, 62, 68))
    draw.rectangle((140, 124, 372, 138), fill=(70, 66, 60))
    return image


def blocks():
    n, across = SIZE, 6
    y, x = np.mgrid[0:n, 0:n] / n * across
    u, v = (x + y) % across, (x - y) % across
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    near = np.minimum.reduce([u - iu, 1 - (u - iu), v - iv, 1 - (v - iv)])
    shade = np.random.default_rng(71).uniform(0.78, 1.12, (across, across))[iu % across, iv % across]
    lift = 0.35 + 0.65 * np.clip(near / 0.09, 0, 1)
    face = shade * lift * (1 + 0.06 * blotch(72, 3) + 0.06 * blotch(73, 14))
    return np.array([80, 79, 74]) * face[..., None]


def joints():
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE * 6
    near = np.minimum.reduce([(x + y) % 1, 1 - (x + y) % 1, (x - y) % 1, 1 - (x - y) % 1])
    return 0.9 * np.clip(1 - near / 0.1, 0, 1)


def chain(size=256, pitch=32):
    image = Image.new("RGBA", (size * 2, size * 2), (120, 124, 122, 0))
    draw = ImageDraw.Draw(image)
    for c in range(-size * 2, size * 4, pitch * 2):
        draw.line([(c, 0), (c + size * 2, size * 2)], fill=(120, 124, 122, 255), width=5)
        draw.line([(c, size * 2), (c + size * 2, 0)], fill=(120, 124, 122, 255), width=5)
    return image.resize((size, size), Image.BOX)


def aged(image, seed):
    a = np.asarray(image.convert("RGB").resize((256, 256), Image.LANCZOS)).astype(float)
    a = a * 0.86 + a.mean(-1, keepdims=True) * 0.1
    runs = np.clip(grain(seed, (256, 256), (1, 1, 1), (40, 3), 0.1), 0.55, 1.03)
    return picture(rusted(a * runs, seed + 2, 0.4))


def road_signs(font):
    yellow, black, white, blue = (226, 178, 30), (26, 26, 26), (224, 224, 216), (30, 74, 140)

    def blank(colour, size=(512, 512)):
        image = Image.new("RGB", size, colour)
        return image, ImageDraw.Draw(image)

    def words(lines, back, ink, size=(512, 512)):
        image, draw = blank(back, size)
        high = size[1] / len(lines)
        for i, text in enumerate(lines):
            fit = face(str(font), "maru_b", int(min(high * 0.78, size[0] * 0.92 / max(len(text), 1))))
            draw.text((size[0] / 2, high * (i + 0.5)), text, font=fit, fill=ink, anchor="mm")
        draw.rectangle((4, 4, size[0] - 5, size[1] - 5), outline=ink, width=6)
        return image

    def upright(path):
        image, draw = blank(yellow, (724, 724))
        draw.polygon([(362, 14), (710, 362), (362, 710), (14, 362)], outline=black, width=12)
        draw.line(path, fill=black, width=52, joint="curve")
        (x, y), (u, v) = path[-1], path[-2]
        d = np.array([x - u, y - v]) / np.hypot(x - u, y - v)
        side = np.array([-d[1], d[0]])
        tip = np.array([x, y], float)
        draw.polygon([tuple(tip + d * 90), tuple(tip + side * 72), tuple(tip - side * 72)], fill=black)
        return image.rotate(-45, expand=False, fillcolor=yellow).crop((106, 106, 618, 618))

    bend = [(380, 560), (380, 420), (300, 340), (270, 310)]
    made = {
        "narrow": words(["注意", "幅員狭小", "2t車以上", "通行困難"], white, (176, 30, 34)),
        "warning": words(list("落石注意"), yellow, black),
        "slip": words(["スリップ", "注意"], white, (176, 30, 34)),
        "whitetext": words(["林道", "通行注意"], white, black),
        "bluetext": words(["陣馬街道"], blue, white),
        "diamond_left": upright(bend),
        "diamond_right": upright([(724 - x, y) for x, y in bend]),
        "round_red": blank((184, 36, 40))[0],
    }
    return {k: aged(v, 90 + 5 * i) for i, (k, v) in enumerate(made.items())}


def signs(font):

    banner = Image.new("RGB", (1024, 128), (216, 214, 208))
    fitted(banner, font, "豪雨・豪雪・地震時は", (34, 26, 686, 102), (40, 78, 168))
    fitted(banner, font, "通行止", (706, 22, 992, 106), (200, 46, 44))
    banner = dirty(banner, 611, rust=0.03, edge=0.45, specks=0.06, stain=0.12)
    trail = Image.new("RGB", (512, 128), (66, 42, 30))
    draw = ImageDraw.Draw(trail)
    draw.text((34, 12), "和田峠・陣馬山", font=face(str(font), "goth_b", 52), fill=(238, 232, 220))
    draw.text((34, 84), "Wada Pass 1.7km", font=face(str(font), "goth_m", 28), fill=(238, 232, 220))
    return {"banner": banner, "trail": trail}


def steel_grate():
    a = np.full((128, 512, 3), 24, np.float32)
    a[:, ::16] = a[:, 1::16] = a[:, 2::16] = (112, 104, 92)
    for y in (0, 30, 62, 94, 122):
        a[y : y + 6] = (128, 120, 106)
    a[:, :6] = a[:, 250:262] = (120, 112, 100)
    return Image.fromarray(a.astype(np.uint8))


def grain(seed, shape, colour, scale, depth):
    f = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), scale, mode="wrap")
    g = gaussian_filter(np.random.default_rng(seed + 1).standard_normal(shape), 1, mode="wrap")
    return np.array(colour, float) * (1 + depth * f / f.std() + 0.4 * depth * g / g.std())[..., None]


def picture(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def centred(draw, box, text, font, fill):
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    draw.text((box[0] + (box[2] - box[0] - x1 - x0) / 2, box[1] + (box[3] - box[1] - y1 - y0) / 2), text, font=font, fill=fill)


def summit_pictures(font):
    def size(n):
        return face(str(font), "goth_b", n)

    planks = grain(51, (512, 512), (58, 44, 34), (2, 40), 0.1)
    planks[::64] *= 0.45
    planks[1::64] *= 0.6
    roof = grain(53, (512, 512), (84, 72, 64), (30, 8), 0.1)
    roof *= (0.86 + 0.2 * np.sin(np.arange(512) / 512 * 2 * np.pi * 16))[None, :, None]
    stump = grain(62, (512, 512), (104, 74, 58), (60, 3), 0.2)
    door = picture(np.full((512, 256, 3), (128, 112, 86), float))
    draw = ImageDraw.Draw(door)
    draw.rectangle((22, 20, 234, 250), fill=(92, 92, 84))
    draw.rectangle((22, 278, 234, 490), fill=(96, 86, 68))
    draw.ellipse((22, 255, 40, 273), fill=(190, 188, 180))
    lid = ironwork.lid()
    boards = grain(66, (512, 512), (46, 36, 29), (60, 2), 0.14)
    boards[:, ::40] *= 0.4
    tin = grain(67, (512, 512), (126, 130, 130), (50, 3), 0.07)
    tin *= (0.78 + 0.3 * np.sin(np.arange(512) / 512 * 2 * np.pi * 24))[None, :, None]
    tin = rusted(tin, 81, 0.75)
    plaster = grain(68, (512, 512), (178, 172, 158), (40, 20), 0.05)
    runs = grain(69, (512, 512), (1, 1, 1), (60, 3), 0.11)
    plaster *= np.clip(1 + (runs - 1) * 0.5, 0.75, 1.02)
    boards = boards * 0.85 + boards.mean(-1, keepdims=True) * 0.25 * np.clip(grain(70, (512, 512), (1, 1, 1), (50, 4), 0.3), 0, 2)
    homes = {"whitehouse": with_window(plaster), "woodhouse": with_window(boards * 1.25)}
    plain = Image.new("RGB", (64, 64), (222, 222, 216))
    board = picture(grain(61, (128, 1024), (206, 172, 40), (10, 30), 0.06))
    draw = ImageDraw.Draw(board)
    parts = (("豪雨・路面凍結・地震時は", (34, 34, 30)), ("通行止", (206, 52, 30)))
    x = (1024 - sum(draw.textlength(t, font=size(66)) for t, _ in parts)) / 2
    for text, colour in parts:
        draw.text((x, 20), text, font=size(66), fill=colour)
        x += draw.textlength(text, font=size(66))
    info = Image.new("RGB", (400, 512), (236, 236, 232))
    draw = ImageDraw.Draw(info)
    draw.rectangle((6, 6, 393, 505), outline=(60, 60, 60), width=4)
    centred(draw, (0, 10, 400, 110), "林道情報", size(80), (200, 40, 36))
    centred(draw, (0, 120, 400, 230), "この先", size(78), (30, 30, 30))
    draw.rectangle((24, 244, 376, 350), fill=(200, 40, 36))
    centred(draw, (24, 244, 376, 350), "通行止", size(84), (244, 244, 240))
    centred(draw, (0, 372, 400, 490), "土砂崩れ", size(80), (30, 30, 30))
    notice = picture(grain(63, (440, 512), (168, 156, 136), (20, 20), 0.06))
    draw = ImageDraw.Draw(notice)
    draw.rectangle((4, 4, 507, 435), outline=(110, 74, 60), width=6)
    draw.text((256, 56), "お 知 ら せ", font=face(str(font), "maru_h", 44), fill=(150, 52, 40), anchor="mm")
    for k, text in enumerate(("この先の林道は、落石や", "路肩の崩れが多いため、", "一般の車は通れません。", "陣馬山へは登山道を", "ご利用ください。", "ごみは必ず持ち帰り、", "火の始末にご注意ください。")):
        draw.text((44, 122 + 38 * k), text, font=face(str(font), "maru_b", 28), fill=(84, 66, 56), anchor="lm")
    draw.text((466, 404), "東京都", font=face(str(font), "maru_b", 24), fill=(84, 66, 56), anchor="rm")
    info, notice = info.resize((512, 512)), notice.resize((512, 512))
    return {"wood": picture(planks), "roofing": picture(roof), "stump": picture(stump), "toiletdoor": door, "manhole": lid, "whiteboard": plain, "woodwall": picture(boards), "greywall": picture(tin), "whitewall": picture(plaster),
            **homes, "passboard": board, "roadinfo": info, "notice": notice}


def wide(path, size):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32)


def asphalt(folder, size=2048, level=0.5, keep=0.3):
    colour = wide(folder / "asphalt_02" / "Diffuse.jpg", size) / 255
    relief = wide(folder / "asphalt_02" / "nor_dx.jpg", size)
    scale = size / 2048
    shade = gaussian_filter(colour.mean(-1), 70 * scale, mode="wrap")
    colour = colour * ((shade.mean() / shade) ** 0.9)[..., None]
    steps = [(dy, dx) for dy in range(size // 8, size, size // 8) for dx in range(size // 8, size, size // 8)]
    sound, flat = colour, relief
    for _ in range(3):
        grey = sound.mean(-1)
        dark = gaussian_filter(grey, 2.5 * scale, mode="wrap") < 0.76 * gaussian_filter(grey, 40 * scale, mode="wrap")
        crack = gaussian_filter(maximum_filter(dark.astype(np.float32), int(30 * scale), mode="wrap"), 6 * scale, mode="wrap")
        crack = np.clip(crack * 1.7, 0, 1)
        move = min(steps, key=lambda step: float((crack * np.roll(crack, step, (0, 1))).sum()))
        k = crack[..., None]
        sound = sound * (1 - k) + np.roll(sound, move, (0, 1)) * k
        flat = flat * (1 - k) + np.roll(flat, move, (0, 1)) * k
    mean = sound.mean((0, 1))
    tint = mean / mean.mean() * keep + (1 - keep)

    def tuned(a, gain=1.0):
        return Image.fromarray((np.clip(a / mean * tint * level * gain, 0, 1) * 255).astype(np.uint8))

    return {"asphalt": tuned(sound), "asphalt_old": tuned(colour, 0.96), "asphalt_nm": Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8))}


def kerb_rows(profile, high):
    step = np.diff(np.asarray(profile, float), axis=0)
    along = np.r_[0, np.cumsum(np.hypot(*step.T))]
    v = (np.arange(high) + 0.5) / high * along[-1]
    height = np.interp(v, along, np.asarray(profile, float)[:, 1])
    part = np.clip(np.searchsorted(along, v) - 1, 0, len(step) - 1)
    level = np.abs(step[part, 0]) > np.abs(step[part, 1])
    front = v < along[int(np.argmax(np.abs(step[:, 0]) > np.abs(step[:, 1])))]
    return height, gaussian_filter(level.astype(np.float32), high / 400), front


def kerb_pictures(folder, profile, high=1024):
    height, top, front = kerb_rows(profile, high)
    half = high
    wall = wide(folder / "worn_mossy_plasterwall" / "Diffuse.jpg", half)
    cast = wide(folder / "concrete_wall_006" / "Diffuse.jpg", half)
    base = np.concatenate([greyed(wall, 98, 0.45), greyed(cast, 94, 0.3)], 1)
    relief = np.concatenate([wide(folder / "worn_mossy_plasterwall" / "nor_dx.jpg", half), wide(folder / "concrete_wall_006" / "nor_dx.jpg", half)], 1)
    rng = np.random.default_rng(71)

    def cloud(sigma):
        f = gaussian_filter(rng.standard_normal((high, 2 * half)), sigma, mode=("nearest", "wrap"))
        return f / f.std()

    x = np.arange(2 * half)
    seam = np.minimum(np.abs(((x + half // 2) % half) - half // 2), half)
    joint = np.exp(-((seam / 2.2) ** 2))[None, :, None]
    near = np.exp(-((seam / 26.0) ** 2))[None, :, None]
    h, level, face = height[:, None], top[:, None], front[:, None]
    debris = wide(folder / "dirty_concrete" / "Diffuse.jpg", 2 * half)
    band = int(np.argmax(top > 0.5))
    lid = np.roll(debris, band - half // 3, 0)[:high]
    k = (level * 0.75)[..., None]
    base = base * (1 - k) + greyed(lid, 88, 0.6) * k
    runs = ramp(cloud((70, 5)) * 0.8 + cloud((25, 12)) * 0.4 + cloud(2) * 0.1, 0.1, 1.7) * (1 - level)[..., None]
    base = base * (1 - 0.55 * runs) + np.array([38, 38, 34]) * 0.55 * runs
    splash = ramp(0.16 - np.abs(h) + 0.05 * cloud(9) + 0.02 * cloud(2), 0.0, 0.14) * (1 - level)[..., None]
    base = base * (1 - 0.5 * splash) + np.array([52, 48, 40]) * 0.5 * splash
    foot = np.where(face, 0.06 - h, 0.12 - np.abs(h + 0.1)) * 12
    green = 0.9 * ramp(foot + 1.7 * level + cloud((6, 60)) * 0.55 + cloud(6) * 0.35 + cloud(1.5) * 0.15, 0.55, 1.5)
    moss = wide(folder / "concrete_moss" / "Diffuse.jpg", 2 * half)[:high] * np.array([0.62, 0.6, 0.6])
    base = base * (1 - green) + moss * green
    lip = np.exp(-((np.gradient(top) * high / 6) ** 2))[:, None, None]
    worn = (1 - lip) * 0.22 * ramp(cloud((3, 40)), -0.5, 1.0)
    base = base * (1 - worn) + np.array([150, 150, 142]) * worn
    base = base * (1 - 0.25 * near) * (1 - 0.45 * joint)
    calm = np.array([127.5, 127.5, 255.0])
    soft = np.clip(green + 0.8 * joint, 0, 1) * 0.7
    relief = relief * (1 - soft) + calm * soft
    return {"kerb": Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)), "kerb_nm": Image.fromarray(np.clip(relief, 0, 255).astype(np.uint8))}
