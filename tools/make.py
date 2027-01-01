import argparse
import inspect
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wadatouge import (
    ailine,
    bridges,
    build,
    cladding,
    facades,
    foliage,
    hardware,
    ironwork,
    junction,
    landmarks,
    lettering,
    lights,
    markings,
    mesh,
    metalpaint,
    pads,
    pass_signs,
    passart,
    props,
    road,
    roadside,
    roadworks,
    shopfronts,
    sideroad,
    signs,
    slopes,
    source,
    stonework,
    street,
    summit,
    surface,
    texture,
    thicket,
    towndetail,
    townwalls,
    track,
    trailside,
    trunks,
    verge,
    village,
    walls,
)
from wadatouge.grid import Raster

CACHE = ROOT / "cache"
ROWS = ROOT / "data" / "landmarks.csv"
SIDES = ROOT / "data" / "sideroads.csv"
LINE_FROM = 18.0
PICTURED = (
    walls, ironwork, facades, trailside, signs, pass_signs, lettering, shopfronts, roadworks, passart, towndetail, townwalls, slopes,
    bridges, lights, props, metalpaint, hardware, markings, junction, stonework, cladding, texture, trunks, foliage)


def saved(name):
    with open(CACHE / name, "rb") as file:
        return pickle.load(file)


def save(name, thing):
    with open(CACHE / name, "wb") as file:
        pickle.dump(thing, file)


def raster(name):
    d = np.load(CACHE / name)
    return Raster(d["a"], d["b"][0], d["b"][3], 0.25)


def trace_road(rows):
    line = source.trimmed(source.join_ways(source.load_ways(CACHE / "osm.json")), LINE_FROM)
    return summit.extend(road.extract_road(raster("dem.npz"), line, fixes=landmarks.edge_fixes(rows), drawn=village.edges()))


def shape_road():
    rows = landmarks.load(ROWS)
    keep = [(-1e9, 40.0), (3180.0, 1e9)]
    keep += [(w["start"] - 8, w["end"] + 8) for w in rows if w["kind"] == "pulloff"]
    keep += [(w["start"] - 14, w["end"] + 14) for w in rows if w["kind"] == "junction"]
    r = road.calm(trace_road(rows), keep)
    r = road.inset(road.eased(r, landmarks.edge_eases(rows)), landmarks.edge_insets(rows))
    r = road.fanned(road.unfolded(road.level(road.flattened(r, landmarks.flat_spots(rows)), landmarks.level_spots(rows))), landmarks.fan_spots(rows))
    save("road.pkl", r)


def shape_terrain():
    r, dem, rows = saved("road.pkl"), raster("dem_filled.npz"), landmarks.load(ROWS)
    flats = summit.pads(r) + village.yards() + summit.rims(r) + street.pulloffs(r, rows)
    save("terrain.pkl", mesh.terrain(dem, r, pads=flats, shelves=slopes.shelf(r, rows, dem)))


def load():
    r, land, dem = saved("road.pkl"), saved("terrain.pkl"), raster("dem_filled.npz")
    rows, sides = landmarks.load(ROWS), sideroad.load(SIDES)
    points = street.carve(r, rows, street.level_off(r, rows, land[0]))
    points = mesh.pinned(r, slopes.sink(r, dem, rows, sideroad.carve(sides, points, r, dem)))
    points = surface.lowered(r, bridges.carve(r, dem, points), pads.cuts(r, rows, dem), keep=pads.kept(sides))
    flats = summit.pads(r) + village.yards() + street.pulloffs(r, rows)
    return r, (village.channelled(dem, points, r), land[1]), dem, rows, sides, flats


def pictures():
    key = (
        inspect.getsource(build.asset_textures), inspect.getsource(build.detail), inspect.getsource(build.plant_picture),
        *(inspect.getsource(module) for module in PICTURED), inspect.getsource(thicket.litter_picture), inspect.getsource(verge.picture),
        roadside.KERB.tobytes(), "lot", [p.stat().st_mtime for p in sorted((CACHE / "branches").glob("*.png"))],
    )
    return build.remembered(str(CACHE / "built"), key, lambda: build.asset_textures(str(CACHE / "cc0" / "ph"), str(CACHE / "branches")))


def part(name, flat=False):
    if flat:
        cladding.BUMPY = ()
    if name == "pictures":
        return pictures()
    r, land, dem, rows, sides, flats = load()
    if name == "trees":
        spots = np.concatenate([np.load(CACHE / "trees.npy")[:, :3], summit.forest(r, raster("dem.npz"))])
        return build.trees(r, build.placing(r, land, dem, sides), spots, rows=rows, pads=flats, sides=sides, skins=slopes.covered(r, dem, rows))
    if name == "forest":
        return build.far_forest(r, *land, sides=sides)
    ground = build.placing(r, land, dem, sides)
    solids = build.soup(build.sources(r, rows, dem, sides=sides, ground=ground))
    return build.undergrowth(r, ground, str(CACHE / "cc0" / "ph"), pads=flats, rows=rows, sides=sides, solids=solids)


def make_track(out, flat=False):
    if flat:
        cladding.BUMPY = ()
    with ProcessPoolExecutor(4) as pool:
        jobs = {name: pool.submit(part, name, flat) for name in ("pictures", "trees", "forest", "under")}
        r, land, dem, rows, sides, flats = load()
        looks, ground_nodes, textures = build.ground(r, dem, *land, str(CACHE / "built"), rows, flats)
        rail_looks, rail_nodes, used = build.rails(r, dem, rows)
        ground = build.placing(r, land, dem, sides)
        object_looks, object_nodes = build.objects(r, rows, dem, sides=sides, ground=ground)
        lane_looks, lane_nodes = build.side_roads(r, dem, sides)
        done = {name: job.result() for name, job in jobs.items()}
    textures.update(done["pictures"])
    tree_looks, tree_nodes = done["trees"]
    forest_looks, forest_nodes = done["forest"]
    under_looks, under_nodes = done["under"]
    floor = ground_nodes + lane_nodes
    groups = {
        "ground": floor + build.seal(floor + object_nodes),
        "trees": tree_nodes,
        "roadside": rail_nodes + under_nodes + object_nodes,
        "forest": forest_nodes,
    }
    materials = looks + tree_looks + rail_looks + forest_looks + under_looks + object_looks + lane_looks
    folder = track.write_track(
        str(out), r, materials, [], textures, groups=groups, extension=build.extension(r, ground, object_nodes), hard=[*ailine.hard_sides(rows, used), *ailine.AWAY]
    )
    subprocess.run([sys.executable, str(ROOT / "tools" / "vao.py"), str(folder)], check=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "split.py"), str(folder)], check=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description="和田峠のトラックを cache/ の元データから作る")
    parser.add_argument("steps", nargs="*", default=["track"], choices=["road", "terrain", "track", "all"], help="road：標高から求めた路面、terrain：地形、track：コースの書き出し")
    parser.add_argument("--out", default=str(ROOT / "build"))
    parser.add_argument("--flat", action="store_true", help="壁の凹凸の絵を省く")
    parser.add_argument("--install", action="store_true", help="環境変数 AC_GAME のフォルダに入れる（同じ名前のコースを置き換える）")
    args = parser.parse_args()
    steps = ["road", "terrain", "track"] if "all" in args.steps else args.steps
    if args.install and not os.environ.get("AC_GAME"):
        parser.error("--install には環境変数 AC_GAME（Assetto Corsa のフォルダ）が要る")
    start = time.time()
    if "road" in steps:
        shape_road()
        print("road", round(time.time() - start), "s")
    if "terrain" in steps:
        shape_terrain()
        print("terrain", round(time.time() - start), "s")
    if "track" in steps:
        folder = make_track(args.out, args.flat)
        print("track", round(time.time() - start), "s", folder)
        if args.install:
            print(track.install(folder, os.environ["AC_GAME"], replace=True))


if __name__ == "__main__":
    main()
