import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

models = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out = Path(sys.argv[sys.argv.index("--") + 2]).resolve()
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(11)

N, S, W, G = "nettle_plant", "shrub_03", "weed_plant_02", "grass_medium_01"
SHEETS = {
    "weeds": (512, 4, (
        ((N, "tall_a", 0.0, 0.0), (N, "medium_b", 0.16, 1.0), (N, "small_a", -0.15, 2.0), (N, "medium_a", -0.3, 3.3), (N, "small_a", 0.3, 5.0)),
        ((N, "tall_b", 0.0, 0.5), (N, "medium_a", -0.17, 2.5), (N, "medium_b", 0.2, 4.0), (N, "small_a", 0.33, 1.0), (N, "medium_b", -0.33, 5.5)),
        ((N, "medium_a", -0.12, 0.0), (N, "medium_b", 0.1, 1.5), (N, "small_a", 0.27, 3.0), (N, "small_b", -0.3, 0.0), (N, "small_a", -0.36, 4.0), (N, "medium_a", 0.38, 2.2)),
        ((S, "_a", -0.14, 0.0), (S, "_b", 0.12, 2.0), (S, "_d", 0.3, 4.0), (N, "medium_a", -0.3, 1.0), (N, "medium_b", 0.0, 3.0), (N, "small_a", 0.2, 5.0)),
        ((N, "tall_a", -0.3, 1.0), (N, "tall_b", 0.05, 2.6), (N, "tall_a", 0.34, 4.4), (N, "medium_a", -0.14, 0.3), (N, "medium_b", 0.2, 5.2), (N, "medium_a", -0.42, 3.6), (N, "small_a", 0.45, 2.0)),
        ((N, "tall_b", -0.26, 3.0), (N, "tall_a", 0.12, 5.0), (N, "medium_b", -0.05, 1.2), (N, "medium_a", 0.34, 0.2), (N, "medium_b", -0.44, 4.2), (N, "small_a", 0.46, 3.0), (S, "_c", 0.24, 1.0)),
        ((S, "_c", -0.2, 1.0), (S, "_a", 0.05, 3.5), (N, "medium_a", 0.3, 5.0), (S, "_d", -0.4, 2.0), (N, "medium_b", -0.3, 0.4), (N, "small_a", 0.14, 2.2)),
        ((W, "_a", -0.14, 0.0), (W, "_b", 0.1, 1.0), (N, "small_a", 0.0, 2.0), (W, "_c", 0.3, 4.0), (N, "small_b", -0.3, 1.0), (N, "small_a", 0.22, 3.0), (N, "small_a", -0.22, 5.0)),
    )),
    "grass": (256, 4, (
        ((G, "tall_a", 0.0, 0.0), (G, "mid_b", 0.1, 1.0), (G, "tall_b", -0.1, 2.0), (G, "mid_a", -0.2, 3.0), (G, "mid_c", 0.22, 4.0)),
        ((G, "tall_c", 0.05, 0.5), (G, "mid_c", -0.08, 2.5), (G, "small_a", 0.14, 4.0), (G, "mid_a", 0.24, 1.5), (G, "mid_b", -0.24, 5.0)),
        ((G, "large_a", 0.0, 0.0), (G, "tall_a", 0.02, 3.0), (G, "mid_b", 0.18, 1.0), (G, "mid_c", -0.2, 2.0)),
        ((G, "mid_a", 0.0, 1.0), (G, "tall_b", 0.1, 4.0), (G, "small_b", -0.14, 2.0), (G, "large_c", 0.16, 3.0), (G, "mid_b", -0.24, 5.0)),
    )),
}


def scene_of(size):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = False
    scene.cycles.transparent_max_bounces = 48
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = scene.render.resolution_y = size
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.6
    sun.data.angle = 0.5
    sun.rotation_euler = (0.75, 0.25, 0)
    scene.collection.objects.link(sun)
    return scene


def cutout(folder):
    alpha = folder / "Alpha.jpg"
    for m in bpy.data.materials:
        if not m.use_nodes:
            continue
        tree = m.node_tree
        shader = tree.nodes.get("Principled BSDF")
        if shader is None or not alpha.exists():
            continue
        picture = tree.nodes.new("ShaderNodeTexImage")
        picture.image = bpy.data.images.load(str(alpha), check_existing=True)
        picture.image.colorspace_settings.name = "Non-Color"
        for link in list(shader.inputs["Alpha"].links):
            tree.links.remove(link)
        tree.links.new(picture.outputs[0], shader.inputs["Alpha"])
        shader.inputs["Roughness"].default_value = 0.6


def bring(name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(models / name / f"{name}.gltf"))
    cutout(models / name)
    return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]


def box(objects):
    bpy.context.view_layer.update()
    corners = np.array([o.matrix_world @ Vector(c) for o in objects for c in o.bound_box])
    return corners.min(0), corners.max(0)


def cell(size, group):
    scene = scene_of(size)
    shown = []
    loaded = {}
    for name, key, shift, turn in group:
        if name not in loaded:
            loaded[name] = bring(name)
        source = next(o for o in loaded[name] if key in o.name and "LOD0" in o.name or o.name.endswith(key))
        o = source.copy()
        scene.collection.objects.link(o)
        o.parent = None
        o.matrix_world = Matrix.Rotation(turn, 4, "Z") @ source.matrix_world
        low, high = box([o])
        o.matrix_world = Matrix.Translation((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2])) @ o.matrix_world
        shown.append((o, shift, turn))
    for objects in loaded.values():
        for o in objects:
            o.hide_render = True
    tall = max(box([o])[1][2] - box([o])[0][2] for o, _, _ in shown)
    for o, shift, turn in shown:
        o.hide_render = False
        low, high = box([o])
        wide = max(high[0] - low[0], high[1] - low[1])
        o.location.x += shift * max(tall, wide) * 1.3
        o.location.y += float(rng.uniform(-0.2, 0.2)) * wide
    low, high = box([o for o, _, _ in shown])
    span = max(high[0] - low[0], high[2] - low[2]) * 1.04
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = span
    cam.location = ((low[0] + high[0]) / 2, low[1] - 5.0, low[2] + span / 2 - span * 0.01)
    cam.rotation_euler = (np.pi / 2, 0, 0)
    cam.data.clip_end = 50
    scene.collection.objects.link(cam)
    scene.camera = cam
    path = out / "_cell.png"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    picture = bpy.data.images.load(str(path))
    a = np.array(picture.pixels[:], np.float32).reshape(size, size, 4)[::-1]
    return a, span


for sheet, (size, across, groups) in SHEETS.items():
    rows = -(-len(groups) // across)
    whole = np.zeros((rows * size, across * size, 4), np.float32)
    spans = []
    for k, group in enumerate(groups):
        a, span = cell(size, group)
        whole[k // across * size : k // across * size + size, k % across * size : k % across * size + size] = a
        spans.append(span)
    result = bpy.data.images.new(sheet, across * size, rows * size, alpha=True)
    result.pixels = whole[::-1].ravel().tolist()
    result.filepath_raw = str(out / f"{sheet}.png")
    result.file_format = "PNG"
    result.save()
    print(sheet, "metres per cell", [round(float(s), 3) for s in spans])
(out / "_cell.png").unlink(missing_ok=True)
