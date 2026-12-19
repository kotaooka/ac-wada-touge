import numpy as np
from PIL import Image, ImageDraw, ImageFont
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
        "blocks": mossed(blocks(), 61, 0.0),
        "masonry": mossed(stone * 0.95, 21, 0.22),
        "concrete": mossed(grey, 31, 0.12),
        "mortar": mortar,
        "net": net(mossed(rock * 0.55 + grey * 0.5, 41, 0.1)),
        "frame": mossed(grey, 51, 0.1) * soft + inner * (1 - soft),
    }
    return {k: Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)) for k, v in made.items()}


def blocks():
    n, across = SIZE, 6
    y, x = np.mgrid[0:n, 0:n] / n * across
    u, v = (x + y) % across, (x - y) % across
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    near = np.minimum.reduce([u - iu, 1 - (u - iu), v - iv, 1 - (v - iv)])
    shade = np.random.default_rng(71).uniform(0.78, 1.12, (across, across))[iu % across, iv % across]
    lift = 0.35 + 0.65 * np.clip(near / 0.09, 0, 1)
    face = shade * lift * (1 + 0.06 * blotch(72, 3) + 0.06 * blotch(73, 14))
    return np.array([104, 102, 95]) * face[..., None]


def chain(size=256, pitch=32):
    image = Image.new("RGBA", (size * 2, size * 2), (120, 124, 122, 0))
    draw = ImageDraw.Draw(image)
    for c in range(-size * 2, size * 4, pitch * 2):
        draw.line([(c, 0), (c + size * 2, size * 2)], fill=(120, 124, 122, 255), width=5)
        draw.line([(c, size * 2), (c + size * 2, 0)], fill=(120, 124, 122, 255), width=5)
    return image.resize((size, size), Image.BOX)


def signs(font):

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
        return ImageFont.truetype(font, n)

    planks = grain(51, (512, 512), (58, 44, 34), (2, 40), 0.1)
    planks[::64] *= 0.45
    planks[1::64] *= 0.6
    roof = grain(53, (512, 512), (84, 72, 64), (30, 8), 0.1)
    roof *= (0.86 + 0.2 * np.sin(np.arange(512) / 512 * 2 * np.pi * 16))[None, :, None]
    granite = grain(55, (512, 512), (66, 65, 59), (9, 9), 0.12)
    ink, white = (40, 34, 28), (226, 222, 208)
    blue = grain(57, (256, 256), (34, 66, 98), (30, 2), 0.06)
    blue[:, ::32] *= 0.6
    red = grain(58, (256, 256), (112, 44, 42), (20, 4), 0.1)
    red *= (0.8 + 0.25 * np.sin(np.arange(256) / 256 * 2 * np.pi * 8))[None, :, None]
    window = picture(np.full((256, 256, 3), (44, 50, 52), float))
    draw = ImageDraw.Draw(window)
    draw.rectangle((20, 150, 236, 236), fill=(120, 112, 98))
    for k in range(6):
        draw.rectangle((30 + 34 * k, 160 - 9 * (k % 3), 52 + 34 * k, 236), fill=((170, 150, 110), (150, 60, 48), (196, 192, 180))[k % 3])
    for x in (0, 120, 240):
        draw.rectangle((x, 0, x + 16, 255), fill=(36, 70, 104))
    draw.rectangle((0, 0, 255, 14), fill=(36, 70, 104))
    draw.rectangle((0, 240, 255, 255), fill=(36, 70, 104))
    tea = picture(grain(60, (128, 1024), (112, 78, 46), (3, 60), 0.14))
    draw = ImageDraw.Draw(tea)
    x = 24
    for text, colour in (("陣馬山和田峠", white), ("「峠の茶屋」", ink)):
        draw.text((x, 22), text, font=size(80), fill=colour)
        x += 490
    flag = Image.new("RGB", (128, 512), (196, 26, 30))
    draw = ImageDraw.Draw(flag)
    for k, letter in enumerate("おでん"):
        centred(draw, (0, 16 + 78 * k, 128, 94 + 78 * k), letter, size(74), (240, 238, 232))
    for k, letter in enumerate("コーヒー"):
        centred(draw, (0, 268 + 58 * k, 128, 326 + 58 * k), "｜" if letter == "ー" else letter, size(54), (240, 238, 232))
    stele = picture(grain(59, (1024, 512), (92, 96, 98), (8, 8), 0.05))
    draw = ImageDraw.Draw(stele)
    for k, letter in enumerate("和田林道完成記念碑"):
        centred(draw, (216, 160 + 74 * k, 296, 234 + 74 * k), letter, size(68), (34, 35, 35))
    for k, letter in enumerate("神奈川県知事津田文吾書"):
        centred(draw, (74, 540 + 33 * k, 110, 573 + 33 * k), letter, size(24), (46, 47, 47))
    stump = grain(62, (512, 512), (104, 74, 58), (60, 3), 0.2)
    door = picture(np.full((512, 256, 3), (128, 112, 86), float))
    draw = ImageDraw.Draw(door)
    draw.rectangle((22, 20, 234, 250), fill=(92, 92, 84))
    draw.rectangle((22, 278, 234, 490), fill=(96, 86, 68))
    draw.ellipse((22, 255, 40, 273), fill=(190, 188, 180))
    lid = picture(grain(64, (256, 256), (50, 47, 43), 3, 0.08))
    draw = ImageDraw.Draw(lid)
    for y in range(14, 250, 14):
        for x in range(14 + (y // 14 % 2) * 7, 250, 14):
            draw.rectangle((x - 4, y - 4, x + 4, y + 4), fill=(34, 32, 30))
    draw.ellipse((3, 3, 252, 252), outline=(48, 45, 42), width=8)
    boards = grain(66, (512, 512), (46, 36, 29), (60, 2), 0.14)
    boards[:, ::40] *= 0.4
    tin = grain(67, (512, 512), (126, 130, 130), (50, 3), 0.07)
    tin *= (0.78 + 0.3 * np.sin(np.arange(512) / 512 * 2 * np.pi * 24))[None, :, None]
    plaster = grain(68, (512, 512), (186, 180, 166), (40, 20), 0.05)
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
    for k in range(9):
        draw.line((40, 110 + 33 * k, 470 - (k * 53) % 130, 110 + 33 * k), fill=(112, 92, 80), width=7)
    draw.line((120, 54, 392, 54), fill=(150, 52, 40), width=22)
    info, notice = info.resize((512, 512)), notice.resize((512, 512))
    return {"wood": picture(planks), "roofing": picture(roof), "granite": picture(granite), "bluewall": picture(blue), "redroof": picture(red), "teawindow": window,
            "teasign": tea, "nobori": flag, "stele": stele, "stump": picture(stump), "toiletdoor": door, "manhole": lid, "whiteboard": plain, "woodwall": picture(boards), "greywall": picture(tin), "whitewall": picture(plaster),
            "passboard": board, "roadinfo": info, "notice": notice}
