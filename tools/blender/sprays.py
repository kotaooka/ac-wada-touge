import math
import sys
from pathlib import Path

import bpy
import numpy as np

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(parents=True, exist_ok=True)
GREENS = ((0.022, 0.042, 0.011), (0.038, 0.070, 0.016), (0.064, 0.108, 0.023), (0.110, 0.160, 0.036), (0.095, 0.060, 0.026))


def scene_of(scale, size=1024):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 1.5
    sun.data.angle = 0.5
    sun.rotation_euler = (0.45, 0.25, 0)
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = scale
    cam.location = (0, 0, 10)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene


def paint(name, colour):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = 1.0
    b.inputs["Specular IOR Level"].default_value = 0.0
    return m


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def line(rng, start, way, length, lift, n=14, wander=0.10):
    way = unit(np.asarray(way, float))
    p = [np.asarray(start, float)]
    for _ in range(n - 1):
        way = unit(way + np.asarray(lift) / n + rng.normal(0, wander, 3) * (1, 1, 0.6) / math.sqrt(n))
        p.append(p[-1] + way * length / (n - 1))
    return np.array(p)


def turned(way, angle, tilt):
    c, s = math.cos(angle), math.sin(angle)
    return unit(np.array([way[0] * c - way[1] * s, way[0] * s + way[1] * c, way[2] + tilt]))


def spray(rng, root, way, length, gap=0.026):
    main = line(rng, root, way, length, rng.normal(0, 0.25, 3) * (1, 1, 0.4), 24)
    wood, cords = [(main, 0.0045)], [(main[10:], 1.0)]
    heading = np.gradient(main, axis=0)
    side = rng.choice((-1, 1))
    at = rng.uniform(0.10, 0.2)
    while at < 0.97:
        k = int(at * 23)
        side = -side if rng.random() < 0.8 else side
        size = length * (0.16 + 0.40 * math.sin(math.pi * min(at * 0.9 + 0.12, 1)) ** 0.8) * rng.lognormal(0, 0.28)
        size = min(size, length * (1.12 - at) + 0.06, 0.52 * length)
        twig_way = turned(unit(heading[k]), side * rng.uniform(0.45, 0.95), rng.normal(0, 0.35))
        twig = line(rng, main[k], twig_way, size, unit(way) * 0.75 + (0, 0, rng.normal(0, 0.3)))
        wood.append((twig[:9], 0.0025))
        cords.append((twig[2:], 0.85))
        turn = np.gradient(twig, axis=0)
        flip = rng.choice((-1, 1))
        for j in np.arange(rng.uniform(0.12, 0.3), 0.93, rng.uniform(0.024, 0.036) / size):
            flip = -flip if rng.random() < 0.85 else flip
            bit = min(size * rng.uniform(0.22, 0.5) * (1.15 - 0.6 * j), 0.19)
            if bit > 0.02:
                i = int(j * 13)
                cords.append((line(rng, twig[i], turned(unit(turn[i]), flip * rng.uniform(0.4, 0.9), rng.normal(0, 0.5)), bit, unit(way) * 0.5, 8), 0.7))
        at += gap * rng.uniform(0.6, 1.6) / length
    return wood, cords


def build(scene, rng, wood, cords, needle=0.0175, wide=0.0019, density=1700):
    o, d, kind = [], [], []
    for path, thick in cords:
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total = seg.sum()
        n = int(total * density)
        s = np.sort(rng.random(n)) * total
        along = np.r_[0, np.cumsum(seg)]
        p = np.stack([np.interp(s, along, path[:, i]) for i in range(3)], 1)
        t = unit(np.stack([np.interp(s, along, np.gradient(path, axis=0)[:, i]) for i in range(3)], 1))
        r = rng.normal(size=(n, 3))
        r = unit(r - (r * t).sum(1, keepdims=True) * t)
        o.append(p)
        d.append((r * 0.8 + t) * (needle * (0.75 + 0.35 * thick)) * rng.uniform(0.8, 1.2, (n, 1)))
        tone = 1.15 + 1.5 * (s / max(total, 1e-6) - 0.45) + rng.normal(0, 0.35) + 0.5 * r[:, 2]
        shade = np.clip(rng.normal(tone, 0.45), 0, 3.4).astype(int)
        if rng.random() < 0.02:
            shade[:] = 4
        kind.append(shade)
    o, d, kind = np.concatenate(o), np.concatenate(d), np.concatenate(kind)
    across = unit(np.cross(d, rng.normal(size=d.shape))) * wide
    v = np.stack([o - across, o + across, o + d], 1).reshape(-1, 3)
    add(scene, "needles", v, np.arange(len(v)).reshape(-1, 3), [paint(f"g{i}", c) for i, c in enumerate(GREENS)], kind)
    v, f, base = [], [], 0
    for path, r in wood:
        t = np.gradient(path, axis=0)
        n = unit(np.c_[-t[:, 1], t[:, 0], np.zeros(len(path))]) * np.linspace(r, r * 0.35, len(path))[:, None]
        v.append(np.concatenate([path - n, path + n]))
        i = np.arange(len(path) - 1)
        f.append(base + np.c_[i, i + 1, i + 1 + len(path), i + len(path)])
        base += 2 * len(path)
    add(scene, "wood", np.concatenate(v), np.concatenate(f), [paint("wood", (0.040, 0.027, 0.018))])


def add(scene, name, verts, faces, mats, slots=None):
    d = bpy.data.meshes.new(name)
    d.from_pydata(verts.tolist(), [], faces.tolist())
    for m in mats:
        d.materials.append(m)
    if slots is not None:
        d.polygons.foreach_set("material_index", np.asarray(slots, np.int32))
    scene.collection.objects.link(bpy.data.objects.new(name, d))


def shoot(scene, name):
    scene.render.filepath = str(out / f"{name}.png")
    bpy.ops.render.render(write_still=True)


for name, seed in (("spray_a", 3), ("spray_b", 11)):
    rng = np.random.default_rng(seed)
    scene = scene_of(1.2)
    build(scene, rng, *spray(rng, (0, -0.59, 0), (rng.normal(0, 0.06), 1, 0), 0.98))
    shoot(scene, name)

for name, seed in (("bough_a", 5), ("bough_b", 17)):
    rng = np.random.default_rng(seed)
    scene = scene_of(2.5)
    limb = line(rng, (0, -1.24, 0), (0.04, 1, 0), 1.9, (0, 0, 0), 30, 0.14)
    wood, cords = [(limb, 0.016)], []
    heading = np.gradient(limb, axis=0)
    side = 1
    for at in np.r_[np.sort(rng.uniform(0.26, 0.93, 14)), 0.99]:
        k = int(at * 29)
        side = -side
        w, c = spray(rng, limb[k], turned(unit(heading[k]), 0 if at > 0.98 else side * rng.uniform(0.35, 1.0), rng.normal(0, 0.25)), rng.uniform(0.55, 0.95) * (0.72 if at > 0.9 else 1))
        wood += w
        cords += c
    build(scene, rng, wood, cords, needle=0.021, wide=0.003, density=1100)
    shoot(scene, name)
