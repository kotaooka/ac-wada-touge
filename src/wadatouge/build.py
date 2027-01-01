import hashlib
import inspect
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import (
    bridges,
    cladding,
    corner,
    facades,
    fx,
    hardware,
    hit,
    junction,
    landmarks,
    lettering,
    lights,
    markings,
    metalpaint,
    oldsheds,
    pads,
    pass_signs,
    passart,
    passhouse,
    props,
    roadend,
    roadside,
    roadworks,
    scenery,
    seat,
    sideroad,
    signs,
    slopes,
    stonework,
    street,
    summit,
    surface,
    thicket,
    towndetail,
    townwalls,
    trailside,
    trunks,
    verge,
    village,
    walls,
)
from . import paint as painting
from .grid import ORIGIN
from .kn5 import Material, Mesh
from .mesh import (
    inside_polygon,
    inside_road,
    road_meshes,
    split_by_chunk,
    to_track,
)
from .paint import EXTENT, STRIDE, Field, paint, tile_keys, tile_uv
from .texture import dds

NEAR = 45.0
SHINY = ("steel", "grate", "paint_blue", "paint_white", "paint_green", "rail_lime", "paint_yellow", "orange", "cone_red", "v_red", "v_machine_red", "v_machine_white", "v_vend_red", "v_vend_white", "v_machine_lit_red", "v_machine_lit_white", "tea_bay_a", "tea_bay_b", "tea_bay_c", "tea_bay_d")
PLAIN = {"ksAmbient": 0.3, "ksDiffuse": 0.3, "ksSpecular": 0.02, "ksSpecularEXP": 8, "ksEmissive": 0, "ksAlphaRef": 0}
from . import pads as footings


def layered(tile_metres, gain, shine=0.0, nm=2.5):
    r, g, b, a = (1 / m for m in tile_metres)
    return {
        **PLAIN, "multR": r, "multG": g, "multB": b, "multA": a, "magicMult": gain,
        "fresnelC": 0.0, "fresnelEXP": 5, "fresnelMaxLevel": shine, "tarmacSpecularMultiplier": 1, "detailNMMult": 1 / nm,
    }


def detail(path, size=1024, keep=0.6, level=0.5):
    a = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    mean = a.mean((0, 1))
    grey = mean.mean()
    tint = mean / grey * keep + (1 - keep)
    out = a / mean * tint * level
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def plant_picture(folder):
    colour = Image.open(next((folder / "textures").glob("*_diff_1k.*"))).convert("RGB")
    out = colour.convert("RGBA")
    out.putalpha(Image.open(folder / "Alpha.jpg").convert("L").resize(colour.size))
    return out


def normal_map(path, size=1024):
    return Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)


def remembered(folder, key, make):
    digest = hashlib.sha256(pickle.dumps(key)).hexdigest()[:24]
    path = Path(folder) / f"{digest}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.part")
    part.write_bytes(pickle.dumps(value))
    part.replace(path)
    return value


def toned(image, tint, gamma=1.0):
    a = np.asarray(image, float)
    a[..., :3] = 255 * (a[..., :3] / 255) ** gamma * tint
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), image.mode)


def asset_textures(assets, branches):
    ph = Path(assets)
    out = {}
    details = {
        "litter": ("forest_leaves_04", 0.55, 0.42), "moss": ("concrete_moss", 0.9, 0.4),
        "grass": ("leafy_grass", 1.0, 0.45), "rock": ("mossy_rock", 0.9, 0.45), "soil": ("forest_ground_04", 1.0, 0.36),
        "needles": ("forest_leaves_03", 0.5, 0.33),
    }
    for name, (source, keep, level) in details.items():
        tint = {"grass": (0.78, 0.9, 0.8), "litter": (0.88, 0.9, 0.9), "soil": (0.9, 0.92, 0.92), "moss": (0.74, 0.84, 0.92)}.get(name, (1.0, 1.0, 1.0))
        out[f"{name}.dds"] = dds(toned(detail(ph / source / "Diffuse.jpg", keep=keep, level=level), tint))
    rock = np.asarray(Image.open(ph / "lichen_rock" / "Diffuse.jpg").convert("RGB").resize((2048, 2048))).astype(np.float32)
    moss = np.asarray(Image.open(ph / "mossy_rock" / "Diffuse.jpg").convert("RGB").resize((2048, 2048))).astype(np.float32)
    out["cliff.dds"] = dds(Image.fromarray(np.clip((rock * 0.4 + moss * 0.6) * (0.66, 0.72, 0.6), 0, 255).astype(np.uint8)))
    out["cliff_nm.dds"] = dds(normal_map(ph / "lichen_rock" / "nor_dx.jpg", 2048))
    for name, picture in walls.asphalt(ph).items():
        out[f"{name}.dds"] = dds(picture)
    out["ground_nm.dds"] = dds(normal_map(ph / "forest_leaves_04" / "nor_dx.jpg"))
    for name, source in (("cedar_bark", "japanese_cedar_bark"), ("oak_bark", "jolcham_oak_bark_01")):
        bark = Image.open(ph / source / "Diffuse.jpg").convert("RGB").resize((512, 1024), Image.LANCZOS)
        out[f"{name}.dds"] = dds(toned(bark, (0.76, 0.86, 1.0) if name == "cedar_bark" else (0.78, 0.8, 0.84)))
    out.update({f"{name}.dds": dds(picture) for name, picture in trunks.pictures(ph).items()})
    b = Path(branches)
    cedar = Image.new("RGBA", (2048, 1024))
    for i, n in enumerate(("cedar_a", "cedar_b")):
        cedar.paste(Image.open(b / f"{n}.png"), (1024 * i, 0))
    leaf = Image.new("RGBA", (2048, 2048))
    for i, n in enumerate(("leaf_a", "leaf_b", "leaf_c")):
        leaf.paste(Image.open(b / f"{n}.png"), (1024 * (i % 2), 1024 * (i // 2)))
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "meiryob.ttc"
    lettering.use(ph.parent.parent / "fonts")
    worn = detail(ph / "worn_asphalt" / "Diffuse.jpg", keep=0.5, level=0.5)
    out["gravel.dds"] = dds(detail(ph / "forest_ground_04" / "Diffuse.jpg", keep=0.3, level=0.42))
    out["lane.dds"] = dds(Image.fromarray((np.asarray(worn.convert("L"))[..., None] * [0.62, 0.62, 0.61]).astype(np.uint8)))
    out["lot.dds"] = dds(slopes.gravel(ph))
    out["dirtlane.dds"] = dds(pass_signs.lane_picture(ph))
    out["lot_nm.dds"] = dds(normal_map(ph / "gravel_floor_02" / "nor_dx.jpg"))
    out["grate.dds"] = dds(walls.steel_grate())
    for name, colour in (("steel", (136, 134, 122)), ("wire", (22, 22, 24)), ("paint_blue", (160, 178, 186)), ("paint_white", (206, 208, 204)), ("paint_green", (44, 112, 70)), ("paint_yellow", (214, 170, 24))):
        out[f"{name}.dds"] = dds(Image.new("RGB", (16, 16), colour))
    for name, picture in markings.pictures(font).items():
        out[f"{name}.dds"] = dds(picture, cutout=0.35)
    out["chain.dds"] = dds(metalpaint.chain_link(), fade=(0.9, 0.45, 0.1))
    out.update({f"{name}.dds": dds(image) for name, image in metalpaint.pictures().items()})
    for name, cells in (("fern", "fern_02"),):
        out[f"{name}.dds"] = dds(toned(plant_picture(ph / cells), (0.7, 0.78, 0.92), 1.1), cutout=0.4)
    for i, name in enumerate(("cedar_full", "leaf_full")):
        source = b / f"{name}.png"
        if source.exists():
            whole = Image.open(source).convert("RGBA").resize((512, 1024), Image.LANCZOS)
            out[f"{name}.dds"] = dds(toned(whole, (0.52, 0.6, 0.56), 1.1) if name == "leaf_full" else toned(whole, (0.8, 0.86, 0.84)), cutout=0.4)
    grass, weed = b / "grass.png", b / "weeds.png"
    out["tuft.dds"] = dds(toned(Image.open(grass).convert("RGBA"), (0.7, 0.87, 0.58), 1.1) if grass.exists() else verge.picture(), cutout=0.4)
    if weed.exists():
        out["weed.dds"] = dds(toned(Image.open(weed).convert("RGBA"), (0.71, 0.97, 0.64), 1.1), cutout=0.4)
    out["litter_edge.dds"] = dds(thicket.litter_picture(ph), cutout=0.4)
    out["cedar_leaf.dds"] = dds(toned(cedar, (0.8, 0.86, 0.9)), cutout=0.45)
    out["leaf.dds"] = dds(toned(leaf, (0.52, 0.6, 0.56), 1.1), cutout=0.45)
    faces = walls.pictures(ph)
    skins = slopes.pictures(ph, faces)
    faces = {name: picture for name, picture in faces.items() if name not in skins}
    for made in (faces, lights.pictures(), walls.kerb_pictures(ph, roadside.KERB), skins, walls.signs(font), walls.road_signs(font), walls.summit_pictures(font), facades.pictures(font), trailside.pictures(font), signs.pictures(font), pass_signs.pictures(font), roadworks.pictures(font), passart.pictures(font), towndetail.pictures(font), props.pictures(font), bridges.pictures(ph), townwalls.pictures(ph), junction.pictures(font, ph)):
        for name, picture in made.items():
            if f"{name}.dds" in out:
                raise ValueError(f"two pictures are called {name}")
            out[f"{name}.dds"] = dds(picture)
    out.update({f"{name}.dds": dds(picture) for name, picture in stonework.pictures(ph).items()})
    out.update({f"{name}.dds": dds(picture) for name, picture in cladding.pictures(ph).items()})
    out["v_gravel.dds"] = out["lot.dds"]
    return out


_field = None
_cache = None


def _start(road, dem, cache, stamp):
    global _field, _cache
    _field = Field(road, dem)
    _cache = cache, stamp


def _tile(job):
    road, middle = _field.road, (np.array(job[0]) + 0.5) * STRIDE
    near = np.hypot(*(road.centre - middle).T) < EXTENT * 0.71 + 12
    shape = np.c_[road.left[near], road.right[near], road.s[near]].round(3).tobytes()
    return remembered(_cache[0], (_cache[1], job, shape), lambda: _draw(job))


def _draw(job):
    key, on_road = job
    pictures = paint(_field, np.array(key), pixels=2048 if on_road else 1024)
    names = ("road", "road_mask", "ground", "ground_mask") if on_road else ("ground", "ground_mask")
    return {f"{n}_{key[0]}_{key[1]}.dds": dds(pictures[n]) for n in names}


def by_tile(points, tris, keys):
    _, group = np.unique(keys, axis=0, return_inverse=True)
    for g, used, t in split_by_chunk(points, tris, group.ravel()):
        yield keys[np.nonzero(group.ravel() == g)[0][0]], used, t


def field_tangent(road):
    t = np.gradient(road.centre, axis=0)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def ground(road, dem, points, tris, cache, rows=(), pads=()):
    materials, meshes, jobs = [], [], {}
    points, tris = summit.trimmed(road, points, tris) if pads else (points, tris)
    lots = [("lot", p) for p in summit.gravel(road)] if pads else []
    lots += [(p["look"], p["polygon"]) for p in pads if "look" in p]
    origin = ORIGIN
    for mesh in road_meshes(road, origin, length=100):
        world = np.c_[mesh.points[:, 0] + origin[0], origin[1] - mesh.points[:, 2], mesh.points[:, 1]]
        t = mesh.triangles
        for key, used, local in by_tile(world, t, tile_keys(world[t].mean(1))):
            key = tuple(int(x) for x in key)
            jobs[key] = True
            meshes.append(Mesh(f"1ROAD_{len(meshes):03d}", mesh.points[used], tile_uv(world[used], key), local, f"road_{key[0]}_{key[1]}", normal=mesh.normals()[used]))
    d, i = cKDTree(road.centre).query(points[:, :2][tris].mean(1))
    track = to_track(points, origin)
    whole = Mesh("x", track, track[:, [0, 2]], tris, "x").normals()
    paved = np.zeros(len(tris), bool)
    for kind, lot in lots:
        chosen = inside_polygon(points[:, :2][tris].mean(1), lot) & ~paved
        paved |= chosen
        for _, used, local in split_by_chunk(points, tris[chosen], np.zeros(chosen.sum(), int)):
            surface = "GRAVEL" if kind in ("lot", "v_gravel", "dirt") else "ROAD"
            meshes.append(Mesh(f"1{surface}_LOT_{len(meshes):03d}", track[used], track[used][:, [0, 2]] / 2.6, local, kind, normal=whole[used]))
    if lots:
        materials.append(Material("lot", "ksPerPixelNM", {**PLAIN, "ksAmbient": 0.2, "ksDiffuse": 0.2}, {"txDiffuse": "lot.dds", "txNormal": "lot_nm.dds"}))
        materials.append(Material("dirt", "ksPerPixel", {**PLAIN, "ksAmbient": 0.13, "ksDiffuse": 0.12}, {"txDiffuse": "soil.dds"}))
    near = (d < NEAR) & ~paved
    far = ~near & ~paved
    for key, used, local in by_tile(points, tris[near], tile_keys(points[tris[near]].mean(1))):
        key = tuple(int(x) for x in key)
        jobs.setdefault(key, False)
        meshes.append(Mesh(f"1GROUND_{len(meshes):03d}", track[used], tile_uv(points[used], key), local, f"ground_{key[0]}_{key[1]}", normal=whole[used]))
    for _, used, local in split_by_chunk(points, tris[far], (road.s[i[far]] // 300).astype(int)):
        meshes.append(Mesh(f"FAR_{len(meshes):03d}", track[used], track[used][:, [0, 2]] / 6, local, "far", normal=whole[used]))
    materials.append(Material("cliff", "ksPerPixelNM", {**PLAIN, "ksAmbient": 0.24, "ksDiffuse": 0.24}, {"txDiffuse": "cliff.dds", "txNormal": "cliff_nm.dds"}))
    stone = {**PLAIN, "ksAmbient": 0.27, "ksDiffuse": 0.27}
    materials += [Material(k, "ksPerPixel", stone, {"txDiffuse": f"{k}.dds"}) for k in ("concrete", "mortar", "net", "frame")]
    materials.append(Material("masonry", "ksPerPixelNM", stone, {"txDiffuse": "masonry.dds", "txNormal": "masonry_nm.dds"}))
    materials.append(Material("far", "ksPerPixel", {**PLAIN, "ksAmbient": 0.16, "ksDiffuse": 0.14}, {"txDiffuse": "needles.dds"}))
    for key, on_road in jobs.items():
        tag = f"{key[0]}_{key[1]}"
        if on_road:
            materials.append(Material(f"road_{tag}", "ksMultilayer_fresnel_nm", layered((3.0, 3.0, 1.6, 1.2), 0.9, nm=3.0), {
                "txDiffuse": f"road_{tag}.dds", "txMask": f"road_mask_{tag}.dds", "txDetailR": "asphalt.dds", "txDetailG": "asphalt_old.dds",
                "txDetailB": "litter.dds", "txDetailA": "moss.dds", "txDetailNM": "asphalt_nm.dds"}))
        materials.append(Material(f"ground_{tag}", "ksMultilayer_fresnel_nm", layered((2.1, 1.7, 3.1, 2.4), 0.75), {
            "txDiffuse": f"ground_{tag}.dds", "txMask": f"ground_mask_{tag}.dds", "txDetailR": "litter.dds", "txDetailG": "grass.dds",
            "txDetailB": "rock.dds", "txDetailA": "soil.dds", "txDetailNM": "ground_nm.dds"}))
    textures = {}
    stamp = hashlib.sha256(inspect.getsource(painting).encode()).hexdigest()
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), initializer=_start, initargs=(road, dem, cache, stamp)) as pool:
        for made in pool.map(_tile, jobs.items()):
            textures.update(made)
    return materials, meshes, textures


TRUNK_REACH = 8.0
TRUNK_NEAR = 3.0
TRUNK_MOST = 0.6


def stem(part):
    p = np.asarray(part[0], float)
    low = p[(p[:, 1] > 0.0) & (p[:, 1] < 1.2)]
    return float(np.hypot(low[:, 0], low[:, 2]).max()) if len(low) else 0.0


def trees(road, dem, table, seed=3, rows=(), pads=(), sides=(), skins=()):
    table = table[~village.occupied(table, 0.8)]
    table = table[~sideroad.covered(sides, table, 1.0)]
    rng = np.random.default_rng(seed)
    table = table[~street.in_house(road, rows, table[:, :2])]
    table = table[~footings.beside(table[:, :2], footings.shapes(road, rows), 1.0)]
    clearing = [{"polygon": passhouse.stairs_clear(road)}, *summit.clearings(road), *pads, *roadworks.open_ground(road)] if pads else pads
    table = np.vstack([table[~summit.covered(table[:, :2], clearing, 1.6)], *([summit.cherry(road)] if pads else [])])
    d, i = cKDTree(road.centre).query(table[:, :2])
    close = d < road.width[i] / 2 + 1.5
    spots = np.concatenate([table[~close], np.c_[scenery.keep_off_road(road, table[close, :2], 1.0), table[close, 2]]]) if close.any() else table
    spots = spots[np.isfinite(spots[:, 0])]
    spots = np.c_[landmarks.clear_walls(road, rows, spots[:, :2]), spots[:, 2]]
    spots = spots[np.isfinite(spots[:, 0])]
    spots = np.c_[slopes.uprooted(skins, spots[:, :2]), spots[:, 2]]
    spots = spots[~inside_road(road, spots[:, :2])]
    spots = spots[~signs.hidden(road, rows, spots[:, :2])]
    d, i = cKDTree(road.centre).query(spots[:, :2])
    s = road.s[i]
    z = dem.sample(spots[:, 0], spots[:, 1])
    ok = np.isfinite(z)
    position = to_track(np.c_[spots[:, :2], np.nan_to_num(z)], ORIGIN)
    leafy = (spots[:, 2] < 12) | (rng.random(len(spots)) < np.where(s > 3390, np.where(s > 3484, 0.95, 0.75), 0.06))
    groups, posts = {}, []
    for k in np.nonzero(ok)[0]:
        height = float(np.clip(spots[k, 2], 5, 38))
        if leafy[k]:
            made = scenery.broadleaf(min(height, scenery.TALLEST), rng, 46 if d[k] < 15 else 26)
        else:
            made = scenery.cedar(height, rng, rng.uniform(0.22, 0.42) if d[k] < 8 else rng.uniform(0.35, 0.5), 64 if d[k] < 15 else 38)
        turn = rng.uniform(0, 2 * np.pi)
        for material, part in made.items():
            stood = scenery.put(part, position[k], turn)
            for name, shape in (trunks.dressed(stood[0], d[k]) if material == "cedar_bark" else {material: stood}).items():
                groups.setdefault((name, int(s[k] // 100)), []).append(shape)
        if d[k] < road.width[i[k]] / 2 + TRUNK_REACH:
            thick = float(np.clip(0.011 * height, 0.12, 0.4))
            if d[k] < road.width[i[k]] / 2 + TRUNK_NEAR:
                thick = max(thick, min(max(stem(part) for material, part in made.items() if material.endswith("bark")), TRUNK_MOST))
            posts.append(scenery.put(scenery.tube([[0, -0.5, 0], [0, 3.0, 0]], [thick, thick], 6), position[k], 0.0))
    meshes = scenery.merge("1WALL_TRUNK", "cedar_bark", posts, renderable=False, shadows=False)
    for (material, chunk), parts in groups.items():
        meshes += scenery.merge(f"TREE_{material}_{chunk}", material, parts)
    bark = {**PLAIN, "ksAmbient": 0.25, "ksDiffuse": 0.25}
    leaf = {**PLAIN, "ksAmbient": 0.3, "ksDiffuse": 0.21, "ksSpecular": 0, "ksAlphaRef": 0.45}
    materials = [Material(n, "ksPerPixel", bark, {"txDiffuse": f"{n}.dds"}) for n in ("cedar_bark", "oak_bark")]
    materials += [Material(n, "ksPerPixelNM", {**bark, "ksAmbient": 0.42, "ksDiffuse": 0.15}, {"txDiffuse": f"{n}.dds", "txNormal": f"{n}_nm.dds"}) for n in ("cedar_trunk", "cedar_foot")]
    materials += [Material(n, "ksTree", leaf, {"txDiffuse": f"{n}.dds"}, alpha_test=True) for n in ("cedar_leaf", "leaf")]
    return materials, meshes


def side_roads(road, dem, rows):
    flat = {**PLAIN, "ksAmbient": 0.17, "ksDiffuse": 0.17}
    return [Material(n, "ksPerPixel", flat, {"txDiffuse": f"{n}.dds"}) for n in ("gravel", "lane", "grasstrack", "v_slab", "v_gravel", "v_asphalt")], sideroad.meshes(road, dem, rows)


def guard_tip(tip, way, facing, deep=0.06, inside=0.4, steps=8):
    a = np.linspace(0, np.pi, steps + 1)[:, None]
    middle, wide = tip - facing * hardware.TURN, hardware.TURN + deep
    look = facing * np.cos(a) + way * np.sin(a)
    bend = middle + look * wide
    closing = np.stack([bend[-1], tip - way * inside - facing * deep])
    return [street.towards(street.strip(line, np.array([0.0, -0.5, 0.0]), np.array([0.0, 0.9, 0.0])), np.repeat(out, 2, axis=0)) for line, out in ((bend, look), (closing, np.stack([-facing] * 2)))]


def guards(path, facing, base, ends=(True, True)):
    out = []
    for wanted, k, near in zip(ends, (0, -1), (1, -2), strict=True):
        if wanted:
            way = (path[k] - path[near]) * [1.0, 0.0, 1.0]
            out += guard_tip(path[k] + np.array([0.0, base[k], 0.0]), way / np.linalg.norm(way), facing[k] / np.linalg.norm(facing[k]))
    for shift in (-0.06, 0.06):
        line = path + facing * shift + np.array([0.0, 1.0, 0.0]) * base[:, None]
        out.append(street.towards(street.strip(line, np.array([0.0, -0.5, 0.0]), np.array([0.0, 0.9, 0.0])), np.repeat(facing * np.sign(shift), 2, axis=0)))
    return out


def short_guards(road, rows):
    out = []
    for row in rows:
        if row["kind"] == "trailside" and row["style"] == "shortrail":
            kerb = [{"kind": "kerb", "side": row["side"], "start": row["start"] - 1.0, "end": row["end"] + 1.0}] if float(row.get("size") or 0) else ()
            out += guards(*roadside.rail_line(road, row["side"], row["start"], row["end"], rows=kerb))
    return out


def rails(road, dem, rows=()):
    drop = roadside.seen_rails(road.s, roadside.valley_side(road, dem), rows)
    parts = {"rail": [], "rail_post": []}
    used, guard = [], []
    for side, flag in drop.items():
        for start, end in roadside.spans(road.s, flag, open_at=roadside.left_open(road.s, side, rows), keep=roadside.kept(road.s, side, rows)):
            used.append((side, start, end))
            for name, made in roadside.rail_parts(road, side, start, end, rows=rows).items():
                parts[name] += made
            path, facing, base = roadside.rail_line(road, side, start, end, rows=rows)
            guard += guards(path, facing, base, roadside.open_ends(start, end, rows))
    for row in rows:
        if row["kind"] == "fence":
            high, base, gap = street.numbers(row, 1.2, 0.0, street.GAP)[:3]
            if base < 0.6:
                path, facing, _ = street.line(road, row["side"], row["start"], row["end"], gap)
                guard.append(street.towards(street.strip(path, np.array([0.0, base - 0.2, 0.0]), np.array([0.0, base + high, 0.0])), np.repeat(facing, 2, axis=0)))
    meshes = [m for name, group in parts.items() for m in scenery.merge(f"OBJ_{name}", "rail", group)]
    meshes += scenery.merge("1WALL_RAILHIT", "rail", guard, renderable=False, shadows=False)
    steel = {**PLAIN, "ksAmbient": 0.3, "ksDiffuse": 0.3, "ksSpecular": 0.25, "ksSpecularEXP": 30}
    return [Material("rail", "ksPerPixel", steel, {"txDiffuse": "rail.dds"})], meshes, used


def far_forest(road, points, tris, seed=9, spacing=4.2, sides=()):
    rng = np.random.default_rng(seed)
    corner = points[tris]
    d, i = cKDTree(road.centre).query(corner.mean(1)[:, :2])
    keep = d > 37
    corner, i = corner[keep], i[keep]
    u, v = corner[:, 1, :2] - corner[:, 0, :2], corner[:, 2, :2] - corner[:, 0, :2]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    count = int(area.sum() / spacing**2)
    pick = rng.choice(len(area), count, p=area / area.sum())
    w = rng.dirichlet((1, 1, 1), count)
    stand = (corner[pick] * w[..., None]).sum(1)
    spot = to_track(stand, ORIGIN)
    height = rng.uniform(19, 31, count)
    leafy = rng.random(count) < 0.12
    height[leafy] *= 0.7
    wide = height * np.where(leafy, 0.62, 0.36)
    turn = rng.uniform(0, np.pi, count)
    if len(sides):
        free = ~sideroad.covered(sides, stand[:, :2], 3.0)
        pick, spot, height, leafy, wide, turn = pick[free], spot[free], height[free], leafy[free], wide[free], turn[free]
    groups = {}
    for name, chosen in (("cedar_full", ~leafy), ("leaf_full", leafy)):
        chunk = (road.s[i[pick]] // 300).astype(int)
        for c in np.unique(chunk[chosen]):
            k = np.flatnonzero(chosen & (chunk == c))
            for extra in (0, np.pi / 2):
                a = turn[k] + extra
                side = np.c_[np.cos(a), np.zeros(len(k)), np.sin(a)] * wide[k, None] / 2
                foot, top = spot[k] - [0, 0.8, 0], np.c_[np.zeros(len(k)), height[k] + 0.8, np.zeros(len(k))]
                p = np.stack([foot - side, foot + side, foot + side + top, foot - side + top], 1).reshape(-1, 3)
                uv = np.tile([[0, 1], [1, 1], [1, 0], [0, 0]], (len(k), 1)).astype(float)
                out = np.stack([-side, side, side, -side], 1).reshape(-1, 3)
                n = out / np.linalg.norm(out, axis=1, keepdims=True) * 0.5 + [0, 0.85, 0]
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                t = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
                t = (t[None] + 4 * np.arange(len(k))[:, None, None]).reshape(-1, 3)
                for a0 in range(0, len(k), 10000):
                    a1 = min(a0 + 10000, len(k))
                    groups.setdefault((name, c), []).append((p[4 * a0 : 4 * a1], uv[4 * a0 : 4 * a1], n[4 * a0 : 4 * a1], t[4 * a0 : 4 * a1] - 4 * a0))
    meshes = [m for (name, c), parts in groups.items() for m in scenery.merge(f"FOREST_{name}_{c}", name, parts)]
    leaf = {**PLAIN, "ksAmbient": 0.26, "ksDiffuse": 0.18, "ksSpecular": 0, "ksAlphaRef": 0.4}
    return [Material(n, "ksTree", leaf, {"txDiffuse": f"{n}.dds"}, alpha_test=True) for n in ("cedar_full", "leaf_full")], meshes


def plant_shapes(folder, most=1300):
    listing = json.loads((folder / f"{folder.name}.gltf").read_text(encoding="utf-8"))
    blob = (folder / listing["buffers"][0]["uri"]).read_bytes()

    def read(index, width):
        a = listing["accessors"][index]
        view = listing["bufferViews"][a["bufferView"]]
        kind = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, kind, a["count"] * width, start).reshape(-1, width)

    shapes = []
    for mesh in listing["meshes"]:
        for part in mesh["primitives"]:
            t = read(part["indices"], 1).reshape(-1, 3).astype(int)
            if len(t) > most:
                continue
            p = read(part["attributes"]["POSITION"], 3).astype(float)
            p = p - [p[:, 0].mean(), p[:, 1].min(), p[:, 2].mean()]
            uv = read(part["attributes"]["TEXCOORD_0"], 2).astype(float)
            n = read(part["attributes"]["NORMAL"], 3) * 0.4 + [0, 0.8, 0]
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            shapes.append((p, uv, n, np.concatenate([t, t[:, ::-1]])))
    return shapes


def undergrowth(road, dem, assets, seed=21, per_metre=1.1, pads=(), rows=(), sides=(), solids=None):
    rng = np.random.default_rng(seed)
    kinds = {"fern": ("fern_02", 1.5)}
    shapes = {k: plant_shapes(Path(assets) / folder, 900) for k, (folder, _) in kinds.items()}
    shapes["weed"] = [thicket.clump(rng, 0.7) for _ in range(12)]
    groups = {}
    for side in ("left", "right"):
        edge, out, _ = roadside.outward(road, side)
        count = int((road.s[-1] - road.s[0]) * per_metre)
        i = rng.integers(4, len(road.s) - 4, count)
        away = 0.5 + rng.gamma(1.6, 0.9, count)
        spot = edge[i] + out[i] * away[:, None]
        z = dem.sample(*spot.T)
        clear = cKDTree(road.centre).query(spot)
        good = np.isfinite(z) & (clear[0] > road.width[clear[1]] / 2 + 0.3) & ~summit.covered(spot, [*pads, {"polygon": passhouse.open_ground(road)}] if pads else pads, 0.4) & ~signs.hidden(road, rows, spot, 4.0, 0.9)
        blocked = sideroad.covered(sides, spot, 0.5)
        where = to_track(np.c_[spot, np.nan_to_num(z) - 0.04], ORIGIN)
        for k in np.flatnonzero(good):
            kind = "fern" if rng.random() < 0.3 else "weed"
            p, uv, n, t = shapes[kind][rng.integers(len(shapes[kind]))]
            size = kinds["fern"][1] * rng.uniform(0.7, 1.5) if kind == "fern" else np.clip((clear[0][k] - road.width[clear[1][k]] / 2 - 0.1) / 0.75, 0.4, rng.uniform(0.7, 1.7))
            part = scenery.put((p * size, uv, n, t), where[k], rng.uniform(0, 2 * np.pi))
            if blocked[k]:
                continue
            root = where[k] + [0.0, 0.12, 0.0]
            if kind == "weed":
                part = scenery.clear_cards(part, root, solids, per=4)
            elif solids is not None and solids.crossed(np.tile(root, (len(part[0][::7]), 1)), part[0][::7]).any():
                continue
            if len(part[0]):
                groups.setdefault((kind, int(road.s[i[k]] // 60)), []).append(part)
    meshes = [m for (kind, c), parts in groups.items() for m in scenery.merge(f"PLANT_{kind}_{c}", kind, parts, lod_out=70.0)]
    meshes += [m for c, parts in verge.tufts(road, dem, rows, pads, sides, solids).items() for m in scenery.merge(f"PLANT_tuft_{c}", "tuft", parts, lod_out=60.0, shadows=False)]
    for (kind, c), parts in thicket.overgrowth(road, dem, rows, pads, sides, solids).items():
        meshes += scenery.merge(f"PLANT_{kind}_{c}", "weed", parts, lod_out=90.0, shadows=kind == "brush")
    meshes += [m for c, parts in thicket.litter(road).items() for m in scenery.merge(f"PLANT_litter_{c}", "litter_edge", parts, lod_out=70.0, shadows=False)]
    leaf = {**PLAIN, "ksAmbient": 0.28, "ksDiffuse": 0.23, "ksSpecular": 0, "ksAlphaRef": 0.4}
    made = [Material(k, "ksTree", {**leaf, "ksAmbient": 0.23, "ksDiffuse": 0.19} if k == "tuft" else leaf, {"txDiffuse": f"{k}.dds"}, alpha_test=True) for k in (*kinds, "weed", "tuft")]
    made.append(Material("litter_edge", "ksPerPixelAT", {**PLAIN, "ksAmbient": 0.3, "ksDiffuse": 0.3, "ksAlphaRef": 0.4}, {"txDiffuse": "litter_edge.dds"}, alpha_test=True))
    return made, meshes


def placing(road, terrain, dem, sides=()):
    return surface.rendered(road, terrain, sideroad.meshes(road, dem, sides), raw=dem)


DIM = {"rockface": 0.68, "shotcrete": 0.62, "blocks": 0.65, "footwall": 0.65, "beam": 0.7}
HOLLOW = ("wire", "leaf", "leaf_dark", "chain", "lamp_glow", "lamp_warm", "v_line", "v_tomare", "v_redpave", "v_hole", "manhole", "grate", "streamwater", "unseen")


def solid(tag, material):
    return material not in HOLLOW and not material.startswith("mark_") and not tag.startswith(("markings/", "wires"))


def soup(items):
    parts = [part for tag, material, part in items if solid(tag, material) and len(part[0]) and len(part[3])]
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return surface.Soup(np.concatenate([p[0] for p in parts]), np.concatenate([np.asarray(p[3]) + b for p, b in zip(parts, base, strict=True)]))


def sources(road, rows, dem=None, sides=(), ground=None):
    items = list(fixtures(road, rows, dem, sides, ground))
    if dem is not None:
        others = [part for tag, material, part in items if solid(tag, material)]
        for material, parts in village.gather(road, ground or dem, others=others).items():
            items += [(f"village/{material}#{n}", material, part) for n, part in enumerate(parts)]
    return items


def offroad(road, sides, row, gap, homes=(), reach=5.0):
    edge, out, _ = roadside.outward(road, row["side"])
    ring = np.linspace(0, 2 * np.pi, 9)[:-1]
    around = np.r_[[[0.0, 0.0]], 0.35 * np.c_[np.cos(ring), np.sin(ring)]]
    for step in np.arange(0.0, reach + 0.01, 0.5):
        for shift in ((0.0,) if step == 0 else (step, -step)):
            i = int(np.argmin(abs(road.s - (row["start"] + shift))))
            spots = edge[i] + out[i] * gap + around
            if not (sideroad.covered(sides, spots, 0.0) | pads.beside(spots, homes, 0.3) | np.any([inside_polygon(spots, village.world(shape)) for look, shape in village.YARDS if look == "v_asphalt"], axis=0)).any():
                return {**row, "start": float(road.s[i]), "end": float(road.s[i])} if shift else row
    return row


FACES = ("slopes", "bridges", "corner", "works", "town", "tw")


def facing(seen, made, reach=7.0):
    centre = np.concatenate([p for name, (p, *_) in made.items() if name.startswith("plate_")]).mean(0)
    near = []
    for material, (p, _, _, t) in seen:
        if (material == "chain" or material not in HOLLOW) and len(p) and len(t):
            corners = np.asarray(p, float)[np.asarray(t, int)]
            near.append(corners[np.linalg.norm(corners[:, 0, [0, 2]] - centre[[0, 2]], axis=1) < reach])
    corners = np.concatenate(near) if near else np.zeros((0, 3, 3))
    return surface.Soup(corners.reshape(-1, 3), np.arange(len(corners) * 3).reshape(-1, 3)) if len(corners) else None


def fixtures(road, rows, dem=None, sides=(), ground=None):
    land = ground or dem
    seen, held = [], []
    seat.use(ground)
    if dem is not None:
        homes = pads.shapes(road, rows)
        rows = [offroad(road, sides, row, float(row.get("size") or 0.75) if row["kind"] == "mirror" else street.numbers(row, 0.6)[0], homes) if row["kind"] in ("mirror", "pole") else row for row in rows]
        rows = [street.behind_walls(rows, row) if row["kind"] == "pole" else row for row in rows]
    gathered = () if dem is None else (
        ("markings", markings.gather(road, dem, sides)), ("slopes", slopes.gather(road, dem, rows)), ("bridges", bridges.gather(road, dem, ORIGIN)),
        ("corner", corner.gather(road, land, ORIGIN)), ("works", roadworks.gather(road, land, ORIGIN)), ("town", towndetail.gather(road, land, ORIGIN)), ("tw", townwalls.gather(road, land, ORIGIN, rows)), ("end", roadend.gather(road, land, ORIGIN, sides)), ("eaves", {name: [part] for name, part in oldsheds.eaves(road, ORIGIN).items()}))
    for tag, made in gathered:
        for material, parts in made.items():
            for n, part in enumerate(parts):
                if tag in FACES:
                    seen.append((material, part))
                yield f"{tag}/{material}#{n}", material, part
    for row in rows:
        if row["kind"] == "mirror":
            plate, _, shape = row["style"].partition("/")[2].partition("/")
            made = landmarks.mirror(road, row["start"], row["side"], gap=float(row.get("size") or 0.75), plate=plate, double=shape == "double")
        elif row["kind"] == "gate":
            made = landmarks.gate(road, row["start"])
        elif row["kind"] == "sign":
            made = landmarks.trail_sign(road, row["start"], row["side"])
        elif row["kind"] == "grate":
            made = {"grate": landmarks.grate(road, row["start"])}
        elif row["kind"] == "monument":
            made = landmarks.monument(road, row["start"], row["side"])
        elif row["kind"] == "shelter":
            made = landmarks.shelter(road, row["start"], row["side"])
        elif row["kind"] == "barrier":
            made = landmarks.barrier(road, row["start"], 0.0)
        elif row["kind"] == "summit":
            maker = {**summit.PARTS, **pass_signs.PARTS, **passhouse.PARTS}[row["style"]]
            made = maker(road, dem=dem) if row["style"] in ("trail", "kerbs") else maker(road)
        elif row["kind"] == "kerb":
            made = {"kerb": roadside.kerb(road, row["side"], row["start"], row["end"])}
        elif row["kind"] == "junction":
            made = {} if dem is None else junction.nango(road, dem, rows=rows)
        elif row["kind"] == "trailside":
            seat.use(None if row["style"].startswith(("numbered", "skew")) else ground)
            face = street.wall_face(rows, row["start"], row["side"], 1.3) if row["style"].startswith("numbered") else None
            made = trailside.parts(road, {**row, "size": f"{face[0]:.3f};{face[1]:.3f};0;{face[2]:.2f}"} if face else row)
            seat.use(ground)
        elif row["kind"] == "fence":
            made = street.fence_parts(road, row, land)
        elif row["kind"] == "house":
            made = street.house_parts(road, row, None if dem is None else pads.row_house(road, row, dem))
        elif row["kind"] == "wall":
            made = street.wall_parts(road, row, rows)
        elif row["kind"] in street.PARTS:
            made = street.PARTS[row["kind"]](road, row)
        else:
            continue
        if dem is not None and row["kind"] in ("trailside", "board", "pole", "sign", "mirror"):
            if row["style"].startswith("numbered"):
                held.append((row, made))
                continue
            else:
                made = seat.settled(made, land, row["style"])
        if row["kind"] == "wall" or row["style"].startswith("weir"):
            seen.extend(made.items())
        for material, part in made.items():
            yield f"{row['kind']}/{row['style']}/{row['side']}@{row['start']:.0f}", material, part
    for material, part in street.wires(road, rows).items():
        yield "wires", material, part
    for row, made in held:
        made = seat.faced(made, facing(seen, made), land) or seat.mounted(made, dem)
        for material, part in made.items():
            yield f"{row['kind']}/{row['style']}/{row['side']}@{row['start']:.0f}", material, part


BOXED = (
    "rail", "rail_lime", "orange", "steel", "steel_old", "cobble", "plinth", "v_brail", "v_bpicket", "v_machine_lit_red", "v_machine_lit_white", "v_vend_red", "v_vend_white",
    "v_red", "v_benchkit", "v_duct", "v_tarpgreen", "v_recycle", "v_gatebar", "tea_iron", "v_mast", "drum_a", "drum_b", "drum_c", "way_wood", "paint_green", "paint_white",
    "paint_yellow", "paint_blue", "logwood", "stele", "wc_stump", "tea_plank", "stairwood", "whiteboard", "office", "fee",
)
LOOSE = (
    "v_flag", "v_nobori", "v_orangecloth", "v_awning", "v_way", "v_street", "v_ahead", "v_stamp", "v_poster", "v_warning", "v_lastbus", "v_localmap", "v_parking",
    "v_fishfarm", "v_built", "v_phone", "v_extinguisher",
)


GRATE_PROUD = 0.02
STREWN = {"v_blitter": "1LEAF_BRIDGE"}
FLOORS = {"v_slab": "1ROAD_FLOOR", "v_gravel": "1GRAVEL_FLOOR"}


SHUT = (("3486", 46.0, -32.0, 13.0),)


def shut(road, sides, level):
    made = []
    for name, far, low, high in SHUT:
        row = next((row for row in sides if row["name"].startswith(name)), None)
        if row is None:
            continue
        line = sideroad.middle(row)
        run = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        a, b = (np.array([np.interp(d, run, line[:, 0]), np.interp(d, run, line[:, 1])]) for d in (far, far + 0.5))
        way = (b - a) / np.hypot(*(b - a))
        across = np.array([way[1], 0.0, way[0]])
        x, z = a[0] - ORIGIN[0], ORIGIN[1] - a[1]
        foot = np.array([x, float(level(np.array([x]), np.array([z]))[0]), z]) + across * (low + high) / 2
        made.append(hit.slab(foot, across, high - low, 15.0, 30.0))
    k = int(np.argmin(abs(road.s + summit.GATE_AT)))
    foot, left, right = to_track(np.c_[[road.centre[k], road.left[k], road.right[k]], np.full(3, road.heights[k].mean())], ORIGIN)
    made.append(hit.slab(foot, left - right, summit.GATE_SHUT, 15.0, 30.0))
    return made


def seal(meshes):
    walls, floors = hit.sealed([m for m in meshes if m.name.startswith(hit.FLOORS)])
    return scenery.merge("1WALL_UNSEEN_RIM", "concrete", walls, renderable=False, shadows=False) + scenery.merge("1GROUND_UNSEEN", "concrete", floors, renderable=False, shadows=False)


def named(names, material):
    if material in names:
        return names[material]
    if material.startswith("v_") and material not in village.SOFT and material not in BOXED and material not in LOOSE:
        return f"1WALL_{material}".replace("PATCH", "MEND").replace("patch", "mend").replace("KERB", "CURB")
    return f"OBJ_{material}"


def objects(road, rows, dem=None, sides=(), ground=None):
    groups, bent, airy, floors = {}, [], [], []
    for tag, material, part in sources(road, rows, dem, sides, ground):
        groups.setdefault(material, []).append(part)
        if tag.startswith("trailside/shortrail"):
            bent.append(id(part))
        if tag.startswith("eaves/"):
            airy.append((material, part))
            groups[material].pop()
        elif material in FLOORS and len(part[2]) and np.asarray(part[2])[:, 1].min() > 0.9:
            floors.append((material, part))
            groups[material].pop()
    unseen = groups.pop(corner.UNSEEN, [])
    apron = groups.pop(village.APRON, [])
    grates = groups.get("grate", []) if ground is not None else []
    names = {**STREWN, "blocks": "1WALL_BLOCKS", "woodwall": "1WALL_HOUSE", "greywall": "1WALL_SHED", "whitewall": "1WALL_WHITE", "whitehouse": "1WALL_HOME", "woodhouse": "1WALL_COTTAGE", "streambed": "1GROUND_BED", "grate": "1GRATE" if ground is None else "OBJ_grate", "concrete": "1KERB_CONC", "kerb": "1KERB_EDGE", "granite": "1WALL_STONE", "wood": "1WALL_WOOD", "masonry": "1WALL_LOT", "rubble": "1WALL_RUBBLE", "weirface": "1WALL_WEIR", "tagwall": "1WALL_TAG", "bluewall": "1WALL_TEA", "bark": "1WALL_TOILET", "tea_log": "1WALL_TEALOG", "sutra": "1WALL_SUTRA", "rockface": "1WALL_ROCK", "footwall": "1WALL_FOOT", "shotcrete": "1WALL_SPRAY"}
    meshes = [m for k, parts in groups.items() for m in scenery.merge(named(names, k), k, [(*part[:3], hit.whole(part[0], part[3])) for part in parts] if named(names, k)[0] == "1" else parts)]
    for k in dict.fromkeys(k for k, _ in airy):
        meshes += scenery.merge(f"OBJ_EAVES_{k}", k, [part for name, part in airy if name == k])
    for k in dict.fromkeys(k for k, _ in floors):
        meshes += scenery.merge(FLOORS[k], k, [(*part[:3], hit.whole(part[0], part[3])) for name, part in floors if name == k])
    for mesh in meshes:
        if mesh.material == "chain":
            mesh.transparent, mesh.shadows = True, False
    level = None if ground is None else (lambda x, z: ground.sample(x + ORIGIN[0], ORIGIN[1] - z))
    faces = [part for k, parts in groups.items() if named(names, k)[0] == "1" for part in parts] + [part for _, part in floors] + unseen
    unseen = unseen + hit.boxes([part for k in BOXED if not k.startswith("drum_") for part in groups.get(k, []) if id(part) not in bent], level) + short_guards(road, rows) + [made for k in BOXED if k.startswith("drum_") for made in hit.boxes(groups.get(k, []), level)] + (shut(road, sides, level) if level else [])
    joints = [(row["side"], at) for row in rows if row["kind"] == "wall" for at in (row["start"], row["end"]) if at > 20]
    unseen = unseen + hit.plugs(road, faces, joints, ground=getattr(ground, "soup", None))
    meshes += scenery.merge("1WALL_UNSEEN", "concrete", unseen, renderable=False, shadows=False)
    meshes += scenery.merge("OBJ_APRON", "v_slab", apron)
    meshes += scenery.merge("1GRATE", "grate", [(np.c_[p[:, 0], level(p[:, 0], p[:, 2]) + GRATE_PROUD, p[:, 2]], uv, n, t) for p, uv, n, t in grates], renderable=False, shadows=False)
    paint = {**PLAIN, "ksAmbient": 0.35, "ksDiffuse": 0.35, "ksSpecular": 0.2, "ksSpecularEXP": 30}
    dull = {**paint, "ksSpecular": 0.02, "ksSpecularEXP": 8}
    materials = []
    for k in groups:
        if k in ("concrete", "masonry", "mortar", "cedar_bark", "oak_bark", "leaf", "rail"):
            continue
        if k.startswith("mark_"):
            materials.append(Material(k, "ksPerPixelAT", dull, {"txDiffuse": f"{k}.dds"}, alpha_test=True))
            continue
        if k == "chain":
            materials.append(Material(k, "ksPerPixel", paint, {"txDiffuse": f"{k}.dds"}, blend=1))
            continue
        if k == "leaf_dark":
            materials.append(Material(k, "ksTree", {**PLAIN, "ksAmbient": 0.23, "ksDiffuse": 0.15, "ksSpecular": 0, "ksAlphaRef": 0.45}, {"txDiffuse": "leaf.dds"}, alpha_test=True))
            continue
        if k == "mirror":
            values = {**paint, "ksSpecular": 0.6, "ksSpecularEXP": 200, "fresnelC": 0.75, "fresnelEXP": 1, "fresnelMaxLevel": 0.9, "isAdditive": 0}
            materials.append(Material(k, "ksPerPixelReflection", values, {"txDiffuse": "mirror.dds"}))
        else:
            bumpy = k in slopes.BUMPY or k in stonework.BUMPY or k in cladding.BUMPY or k in ("kerb", "grate")
            values = paint if k in SHINY or "glass" in k else {**dull, "ksAmbient": 0.35 * DIM.get(k, 1.0), "ksDiffuse": 0.35 * DIM.get(k, 1.0)}
            materials.append(Material(k, "ksPerPixelNM" if bumpy else "ksPerPixel", values, {"txDiffuse": f"{k}.dds", **({"txNormal": f"{k}_nm.dds"} if bumpy else {})}))
    return materials, meshes


ABOUT = """[ABOUT]
AUTHOR=kotaooka

"""
EXTENSION = ABOUT + lights.CONFIG + fx.CONFIG


def extension(road, ground, meshes=()):
    return ABOUT + lights.CONFIG + fx.site(road, ground, meshes)
