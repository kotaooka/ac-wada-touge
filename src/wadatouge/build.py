import hashlib
import inspect
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import paint as painting
from . import scenery
from .grid import ORIGIN
from .kn5 import Material, Mesh
from .mesh import road_meshes, split_by_chunk, to_track
from .paint import Field, paint, tile_keys, tile_uv
from .texture import dds

NEAR = 45.0
PLAIN = {"ksAmbient": 0.3, "ksDiffuse": 0.3, "ksSpecular": 0.02, "ksSpecularEXP": 8, "ksEmissive": 0, "ksAlphaRef": 0}


def layered(tile_metres, gain, shine=0.0):
    r, g, b, a = (1 / m for m in tile_metres)
    return {
        **PLAIN, "multR": r, "multG": g, "multB": b, "multA": a, "magicMult": gain,
        "fresnelC": 0.0, "fresnelEXP": 5, "fresnelMaxLevel": shine, "tarmacSpecularMultiplier": 1, "detailNMMult": 1 / 2.5,
    }


def detail(path, size=1024, keep=0.6, level=0.5):
    a = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    mean = a.mean((0, 1))
    grey = mean.mean()
    tint = mean / grey * keep + (1 - keep)
    out = a / mean * tint * level
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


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


def asset_textures(assets, branches):
    ph = Path(assets)
    out = {}
    details = {
        "asphalt": ("asphalt_04", 0.2, 0.5), "asphalt_old": ("worn_asphalt", 0.5, 0.5),
        "litter": ("forest_leaves_04", 1.0, 0.42), "moss": ("concrete_moss", 0.9, 0.4),
        "grass": ("leafy_grass", 1.0, 0.45), "rock": ("mossy_rock", 0.9, 0.45), "soil": ("forest_ground_04", 1.0, 0.36),
        "needles": ("forest_leaves_03", 0.8, 0.33),
    }
    for name, (source, keep, level) in details.items():
        out[f"{name}.dds"] = dds(detail(ph / source / "Diffuse.jpg", keep=keep, level=level))
    out["asphalt_nm.dds"] = dds(normal_map(ph / "asphalt_04" / "nor_dx.jpg"))
    out["ground_nm.dds"] = dds(normal_map(ph / "forest_leaves_04" / "nor_dx.jpg"))
    for name, source in (("cedar_bark", "japanese_cedar_bark"), ("oak_bark", "jolcham_oak_bark_01")):
        out[f"{name}.dds"] = dds(Image.open(ph / source / "Diffuse.jpg").convert("RGB").resize((512, 1024), Image.LANCZOS))
    b = Path(branches)
    cedar = Image.new("RGBA", (2048, 1024))
    for i, n in enumerate(("cedar_a", "cedar_b")):
        cedar.paste(Image.open(b / f"{n}.png"), (1024 * i, 0))
    leaf = Image.new("RGBA", (2048, 2048))
    for i, n in enumerate(("leaf_a", "leaf_b", "leaf_c")):
        leaf.paste(Image.open(b / f"{n}.png"), (1024 * (i % 2), 1024 * (i // 2)))
    out["cedar_leaf.dds"] = dds(cedar, cutout=0.45)
    out["leaf.dds"] = dds(leaf, cutout=0.45)
    return out


_field = None
_cache = None


def _start(road, dem, cache, stamp):
    global _field, _cache
    _field = Field(road, dem)
    _cache = cache, stamp


def _tile(job):
    return remembered(_cache[0], (_cache[1], job), lambda: _draw(job))


def _draw(job):
    key, on_road = job
    pictures = paint(_field, np.array(key), pixels=2048 if on_road else 1024)
    names = ("road", "road_mask", "ground", "ground_mask") if on_road else ("ground", "ground_mask")
    return {f"{n}_{key[0]}_{key[1]}.dds": dds(pictures[n]) for n in names}


def by_tile(points, tris, keys):
    _, group = np.unique(keys, axis=0, return_inverse=True)
    for g, used, t in split_by_chunk(points, tris, group.ravel()):
        yield keys[np.nonzero(group.ravel() == g)[0][0]], used, t


def ground(road, dem, points, tris, cache):
    materials, meshes, jobs = [], [], {}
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
    near = d < NEAR
    for key, used, local in by_tile(points, tris[near], tile_keys(points[tris[near]].mean(1))):
        key = tuple(int(x) for x in key)
        jobs.setdefault(key, False)
        meshes.append(Mesh(f"1GROUND_{len(meshes):03d}", track[used], tile_uv(points[used], key), local, f"ground_{key[0]}_{key[1]}", normal=whole[used]))
    for _, used, local in split_by_chunk(points, tris[~near], (road.s[i[~near]] // 300).astype(int)):
        meshes.append(Mesh(f"FAR_{len(meshes):03d}", track[used], track[used][:, [0, 2]] / 6, local, "far", normal=whole[used]))
    materials.append(Material("far", "ksPerPixel", {**PLAIN, "ksAmbient": 0.16, "ksDiffuse": 0.14}, {"txDiffuse": "needles.dds"}))
    for key, on_road in jobs.items():
        tag = f"{key[0]}_{key[1]}"
        if on_road:
            materials.append(Material(f"road_{tag}", "ksMultilayer_fresnel_nm", layered((1.9, 1.3, 1.6, 1.2), 0.9), {
                "txDiffuse": f"road_{tag}.dds", "txMask": f"road_mask_{tag}.dds", "txDetailR": "asphalt.dds", "txDetailG": "asphalt_old.dds",
                "txDetailB": "litter.dds", "txDetailA": "moss.dds", "txDetailNM": "asphalt_nm.dds"}))
        materials.append(Material(f"ground_{tag}", "ksMultilayer_fresnel_nm", layered((2.1, 1.7, 3.1, 2.4), 0.75), {
            "txDiffuse": f"ground_{tag}.dds", "txMask": f"ground_mask_{tag}.dds", "txDetailR": "litter.dds", "txDetailG": "grass.dds",
            "txDetailB": "rock.dds", "txDetailA": "soil.dds", "txDetailNM": "ground_nm.dds"}))
    textures = {}
    stamp = hashlib.sha256(inspect.getsource(painting).encode() + road.left.tobytes() + road.right.tobytes()).hexdigest()
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), initializer=_start, initargs=(road, dem, cache, stamp)) as pool:
        for made in pool.map(_tile, jobs.items()):
            textures.update(made)
    return materials, meshes, textures


def trees(road, dem, table, seed=3):
    rng = np.random.default_rng(seed)
    d, i = cKDTree(road.centre).query(table[:, :2])
    close = d < road.width[i] / 2 + 1.5
    spots = np.concatenate([table[~close], np.c_[scenery.keep_off_road(road, table[close, :2], 1.0), table[close, 2]]]) if close.any() else table
    spots = spots[np.isfinite(spots[:, 0])]
    d, i = cKDTree(road.centre).query(spots[:, :2])
    s = road.s[i]
    z = dem.sample(spots[:, 0], spots[:, 1])
    ok = np.isfinite(z)
    position = to_track(np.c_[spots[:, :2], np.nan_to_num(z)], ORIGIN)
    leafy = (spots[:, 2] < 12) | (rng.random(len(spots)) < 0.06)
    groups = {}
    for k in np.nonzero(ok)[0]:
        height = float(np.clip(spots[k, 2], 5, 38))
        if leafy[k]:
            made = scenery.broadleaf(height, rng, 46 if d[k] < 15 else 26)
        else:
            made = scenery.cedar(height, rng, rng.uniform(0.22, 0.42) if d[k] < 8 else rng.uniform(0.35, 0.5), 64 if d[k] < 15 else 38)
        turn = rng.uniform(0, 2 * np.pi)
        for material, part in made.items():
            groups.setdefault((material, int(s[k] // 100)), []).append(scenery.put(part, position[k], turn))
    meshes = []
    for (material, chunk), parts in groups.items():
        meshes += scenery.merge(f"TREE_{material}_{chunk}", material, parts)
    bark = {**PLAIN, "ksAmbient": 0.25, "ksDiffuse": 0.25}
    leaf = {**PLAIN, "ksAmbient": 0.36, "ksDiffuse": 0.22, "ksSpecular": 0, "ksAlphaRef": 0.45}
    materials = [Material(n, "ksPerPixel", bark, {"txDiffuse": f"{n}.dds"}) for n in ("cedar_bark", "oak_bark")]
    materials += [Material(n, "ksTree", leaf, {"txDiffuse": f"{n}.dds"}, alpha_test=True) for n in ("cedar_leaf", "leaf")]
    return materials, meshes
