import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.polyhaven.com/files/"
TEXTURES = (
    "aerial_asphalt_01", "asphalt_02", "asphalt_04", "worn_asphalt", "road_damaged_clean",
    "forest_ground_04", "forest_leaves_02", "forest_leaves_03", "forest_leaves_04", "brown_mud_leaves_01",
    "dry_decay_leaves", "leafy_grass", "grass_path_2", "gravel_floor_02",
    "japanese_stone_wall", "mossy_stone_wall", "mossy_rock", "lichen_rock", "concrete_moss", "concrete_wall_004",
    "concrete_wall_006", "concrete_layers_02", "aerial_rocks_02", "dirty_concrete", "worn_mossy_plasterwall",
    "japanese_cedar_bark", "jolcham_oak_bark_01", "japanese_zelkova_bark",
    "rock_wall_10", "rock_wall_13", "black_painted_planks", "weathered_planks",
    "rock_wall_16", "cobblestone_01", "rock_wall_08", "rock_wall_17", "concrete_wall_007",    "worn_corrugated_iron", "rusty_corrugated_iron", "corrugated_iron_02", "box_profile_metal_sheet", "painted_metal_shutter", "rusty_metal_sheet",
    "old_planks_02", "wood_planks_grey", "dark_planks", "weathered_brown_planks", "plywood",
    "roof_09", "roof_07", "painted_plaster_wall", "white_plaster_rough_01", "river_small_rocks",
)
MODELS = (
    "fir_tree_01", "fir_sapling_medium", "tree_small_02", "jacaranda_tree", "fern_02", "nettle_plant",
    "shrub_02", "shrub_03", "shrub_04", "weed_plant_02", "grass_medium_01", "rock_moss_set_01", "dry_branches_medium_01",
)
FONT_SOURCE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONTS = (
    ("Zen Maru Gothic", "zenmarugothic", ("ZenMaruGothic-Light.ttf", "ZenMaruGothic-Regular.ttf", "ZenMaruGothic-Medium.ttf", "ZenMaruGothic-Bold.ttf", "ZenMaruGothic-Black.ttf")),
    ("Yuji Syuku", "yujisyuku", ("YujiSyuku-Regular.ttf",)),
    ("Yuji Boku", "yujiboku", ("YujiBoku-Regular.ttf",)),
    ("Klee One", "kleeone", ("KleeOne-SemiBold.ttf",)),
    ("Potta One", "pottaone", ("PottaOne-Regular.ttf",)),
    ("Yusei Magic", "yuseimagic", ("YuseiMagic-Regular.ttf",)),
)
FONT_LICENCE = "SIL Open Font License 1.1"
MAPS = {"Diffuse": "jpg", "nor_dx": "jpg", "Rough": "jpg", "AO": "jpg"}


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "wadatouge-build/0.1"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return reply.read()


def fetch(url, path, md5=None, get=download, tries=4, wait=2.0):
    path = Path(path)
    if path.exists():
        return path
    reason = None
    for attempt in range(tries):
        try:
            data = get(url)
            if md5 and hashlib.md5(data).hexdigest() != md5:
                raise OSError("the received file is damaged")
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            part.replace(path)
            return path
        except OSError as error:
            reason = error
            time.sleep(wait * 2**attempt)
    raise RuntimeError(f"could not download {path.name} from {url}: {reason}")


def wanted(name, folder, kind, size):
    listing = json.loads(fetch(API + name, folder / name / "files.json").read_text(encoding="utf-8"))
    if kind == "model":
        entry = listing["gltf"][size]["gltf"]
        yield entry["url"], folder / name / f"{name}.gltf", entry["md5"]
        for relative, item in entry["include"].items():
            target = (folder / name / relative).resolve()
            if not target.is_relative_to((folder / name).resolve()):
                raise RuntimeError(f"{name} lists a file outside its folder: {relative}")
            yield item["url"], target, item["md5"]
        if "Alpha" in listing:
            entry = listing["Alpha"][size]["jpg"]
            yield entry["url"], folder / name / "Alpha.jpg", entry["md5"]
        return
    for key, ext in MAPS.items():
        if key in listing:
            entry = listing[key][size][ext]
            yield entry["url"], folder / name / f"{key}.{ext}", entry["md5"]


def fetch_all(folder, textures=TEXTURES, models=MODELS):
    folder = Path(folder)
    with ThreadPoolExecutor(6) as pool:
        plans = [pool.submit(lambda n=n: list(wanted(n, folder, "texture", "2k"))) for n in textures]
        plans += [pool.submit(lambda n=n: list(wanted(n, folder, "model", "1k"))) for n in models]
        jobs = [job for plan in plans for job in plan.result()]
        return list(pool.map(lambda job: fetch(*job), jobs))


def fetch_fonts(folder, fonts=FONTS, get=download):
    folder = Path(folder)
    found = []
    for _, family, files in fonts:
        found.append(fetch(FONT_SOURCE + family + "/OFL.txt", folder / f"OFL-{family}.txt", get=get))
        found += [fetch(FONT_SOURCE + family + "/" + name, folder / name, get=get) for name in files]
    return found
