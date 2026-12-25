import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import summit, village
from .ailine import beyond, fast_lane, hints, ideal_line, slowed
from .aispline import write_ai
from .cameras import scene_of, sights, write_cameras
from .grid import ORIGIN
from .kn5 import Kn5, Node, write_kn5
from .mesh import to_track

TRACK_ID = "ko_wada_pass"
PREVIEWS = Path(__file__).resolve().parents[2] / "data"
PITS = 4
GRID_GAP = 7.0
LAYOUTS = {
    "downhill": {
        "title": "Wada Pass - Downhill",
        "text": "和田峠（標高 約 690 m）からふもとのゲートへ下る。",
        "english": "Runs down from the top of the pass (about 690 m) to the gate at the bottom.",
        "start": 34.0, "finish": 3190.0, "pit": 28.0, "spacing": 6.5, "sign": 1, "spawn": "lot", "grid": 3.0, "gap": 6.0, "stop": 3545.0, "via": ((-12.0, 0.2), (-4.0, 0.5)),
        "slow": ((840.0, 857.0, 26.0), (1336.0, 1354.0, 26.0), (1612.0, 1630.0, 22.0), (2410.0, 2427.0, 26.0)),
    },
    "uphill": {
        "title": "Wada Pass - Uphill",
        "text": "陣馬高原下バス停の広場から出て、ふもとのゲートから和田峠（標高 約 690 m）へ上る。",
        "english": "Starts from the bus stop square at Jimba-Kogen-shita and climbs from the gate at the bottom to the top of the pass (about 690 m).",
        "start": 3190.0, "finish": 34.0, "pit": 3218.0, "spacing": 7.0, "sign": -1, "spawn": "plaza", "grid": 3528.0, "stop": -30.0, "via": ((3553.0, 0.36),),
    },
}
CREDITS_ENGLISH = (
    "Terrain and road: made from the Tokyo Digital Twin Project point cloud data for the Tama area (Tokyo Metropolitan Government, CC BY 4.0). "
    "Road position: © OpenStreetMap contributors (ODbL 1.0)."
)
YEAR = 2026
CREDITS = (
    "地形・道路：東京都デジタルツイン実現プロジェクト 多摩地域点群データ（東京都、CC BY 4.0）を加工して作成。"
    "道路の位置：© OpenStreetMap contributors（ODbL 1.0）。"
)
GATE_OUT = 1.5
SURFACES = (
    ("ROAD", 0.96, "", 0, 1, 0, 0),
    ("PATCH", 0.94, "", 0, 1, 0, 0),
    ("GRATE", 0.70, "kerb.wav", 0, 1, 0, 2.0),
    ("KERB", 0.90, "", 0, 1, 0.1, 0.15),
    ("LEAF", 0.82, "extraturf.wav", 0.15, 1, 0, 0),
    ("GRAVEL", 0.90, "sand.wav", 0.5, 1, 0.08, 0.2),
    ("SHOULDER", 0.74, "grass.wav", 0.8, 1, 0.25, 0.6),
    ("GROUND", 0.60, "grass.wav", 1, 0, 0.4, 0.8),
)


def frame(position, forward):
    z = np.asarray(forward, float) / np.linalg.norm(forward)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, np.cross(z, x), z, position
    return m


def place(road, s, fraction, origin, lift=0.0, sign=1):
    i = int(np.clip(np.searchsorted(road.s, s), 2, len(road.centre) - 3))
    f = np.array([fraction])
    xy, z = road.position(f)[:, 0], road.surface(f)[:, 0]
    p = to_track(np.c_[xy[i - 2 : i + 3], z[i - 2 : i + 3]], origin)
    return p[2] + [0, lift, 0], sign * (p[4] - p[0])


def spawn_spots(road, layout, origin=ORIGIN):
    sign = layout["sign"]
    if layout.get("spawn") == "lot":
        return summit.parking_spots(road, PITS, origin)
    if layout.get("spawn") == "plaza":
        return village.plaza_spots(PITS, origin)
    return [place(road, layout["pit"] - sign * i * layout["spacing"], 0.5, origin, 0.5, sign) for i in range(PITS)]


def layout_nodes(road, layout, origin=ORIGIN):
    sign = layout["sign"]
    out = []
    spots = spawn_spots(road, layout, origin)
    grid = spots
    if "grid" in layout:
        grid = [place(road, layout["grid"] - sign * i * layout.get("gap", GRID_GAP), 0.5, origin, 0.5, sign) for i in range(PITS)]
    for i, ((p, d), (q, e)) in enumerate(zip(spots, grid, strict=True)):
        out += [Node(f"AC_PIT_{i}", frame(p, d)), Node(f"AC_START_{i}", frame(q, e))]
    p, d = spots[0]
    out.append(Node("AC_HOTLAP_START_0", frame(p, d)))
    for kind in ("start", "finish"):
        for side in "LR":
            left = (side == "L") == (sign > 0)
            p, d = place(road, layout[kind], 1.0 if left else 0.0, origin, 0.3, sign)
            away = (p - place(road, layout[kind], 0.5, origin, 0.3, sign)[0]) * [1, 0, 1]
            p = p + away / np.linalg.norm(away) * GATE_OUT
            out.append(Node(f"AC_AB_{kind.upper()}_{side}", frame(p, d)))
    return out


def surfaces_text():
    rows = []
    for i, (key, grip, wav, dirt, valid, height, shake) in enumerate(SURFACES):
        rows.append(
            f"[SURFACE_{i}]\nKEY={key}\nFRICTION={grip}\nDAMPING={0.05 if dirt >= 0.4 else 0}\n"
            f"WAV={wav}\nWAV_PITCH={1.3 if wav == 'kerb.wav' else 0}\nFF_EFFECT={'1' if shake else 'NULL'}\nDIRT_ADDITIVE={dirt}\n"
            f"IS_VALID_TRACK={valid}\nBLACK_FLAG_TIME=0\nSIN_HEIGHT={height * 0.02:.3f}\n"
            f"SIN_LENGTH={0.5 if height else 0}\nIS_PITLANE=0\nVIBRATION_GAIN={shake}\n"
            f"VIBRATION_LENGTH={1.5 if shake else 0}\n"
        )
    return "\n".join(rows)


def draw_map(road, folder, origin, margin=20, size=1600):
    left, right = (to_track(np.c_[e, np.zeros(len(e))], origin)[:, [0, 2]] for e in (road.left, road.right))
    both = np.concatenate([left, right])
    lo, hi = both.min(0) - margin, both.max(0) + margin
    scale = max((hi - lo).max() / size, 0.1)
    w, h = np.ceil((hi - lo) / scale).astype(int)
    big = Image.new("RGBA", (int(w) * 2, int(h) * 2), (0, 0, 0, 0))
    mid = (left + right) / 2
    line = [tuple(p) for p in (mid - lo) / scale * 2]
    ImageDraw.Draw(big).line(line, fill=(255, 255, 255, 255), width=12, joint="curve")
    image = big.resize((int(w), int(h)), Image.LANCZOS)
    image.save(folder / "map.png")
    (folder / "data" / "map.ini").write_text(
        f"[PARAMETERS]\nWIDTH={w}\nHEIGHT={h}\nX_OFFSET={-lo[0]:.4f}\nZ_OFFSET={-lo[1]:.4f}\n"
        f"MARGIN={margin}\nSCALE_FACTOR={scale:.6f}\nDRAWING_SIZE=10\n",
        encoding="ascii",
    )
    return image


def write_track(folder, road, materials, meshes, textures, layouts=LAYOUTS, origin=ORIGIN, groups=None, extension=None, hard=()):
    out = Path(folder) / TRACK_ID
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    by_name = {m.name: m for m in materials}
    groups = groups or {"main": meshes}
    files = []
    for name, group in groups.items():
        used = [by_name[n] for n in sorted({m.material for m in group})]
        tex = {t: textures[t] for m in used for t in m.textures.values()}
        write_kn5(out / f"{TRACK_ID}_{name}.kn5", Kn5(tex, used, group, []))
        files.append(f"{TRACK_ID}_{name}.kn5")
    scene = scene_of(road, [m for group in groups.values() for m in group], origin)
    marks = sights(road, origin)
    for name, layout in layouts.items():
        data = out / name / "data"
        data.mkdir(parents=True)
        own = f"{TRACK_ID}_{name}.kn5"
        write_kn5(out / own, Kn5({}, [], [], layout_nodes(road, layout, origin)))
        (out / f"models_{name}.ini").write_text(
            "\n".join(
                f"[MODEL_{i}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n" for i, f in enumerate([*files, own])
            ),
            encoding="ascii",
        )
        (data / "surfaces.ini").write_text(surfaces_text(), encoding="ascii")
        (data / "lighting.ini").write_text("[LIGHTING]\nSUN_PITCH_ANGLE=45\nSUN_HEADING_ANGLE=45\n", encoding="ascii")
        (data / "groove.ini").write_text("[HEADER]\nGROOVES_NUMBER=0\n", encoding="ascii")
        (data / "crew.ini").write_text("[HEADER]\nVERSION=1\n", encoding="ascii")
        lane = fast_lane(road, layout, spawn_spots(road, layout, origin)[0], origin, hard=hard)
        write_ai(out / name / "ai" / "fast_lane.ai", lane)
        write_ai(data / "ideal_line.ai", ideal_line(lane, beyond(road, layout, lane, origin)))
        (data / "ai_hints.ini").write_text(hints(lane, slowed(road, layout, lane.points["position"], origin)), encoding="ascii")
        write_cameras(data, lane, scene, marks)
        outline = draw_map(road, out / name, origin)
        ui = out / "ui" / name
        ui.mkdir(parents=True)
        outline.thumbnail((355, 200))
        card = Image.new("RGBA", (355, 200), (0, 0, 0, 0))
        card.paste(outline, ((355 - outline.width) // 2, (200 - outline.height) // 2))
        card.save(ui / "outline.png")
        picture = PREVIEWS / f"preview_{name}.png"
        shown = Image.open(picture).convert("RGB").resize((355, 200), Image.LANCZOS) if picture.exists() else Image.new("RGB", (355, 200), (40, 60, 45))
        shown.save(ui / "preview.png")
        length = abs(layout["finish"] - layout["start"])
        info = {
            "name": layout["title"],
            "description": (
                f"Wada Pass on Jimba-kaido (Tokyo Route 521) in Hachioji, Tokyo. {layout['english']}<br><br>{CREDITS_ENGLISH}<br><br>"
                f"東京都八王子市、陣馬街道（都道521号）の和田峠。{layout['text']}<br><br>{CREDITS}"
            ),
            "tags": ["japan", "touge", "tokyo", "hachioji", "narrow", "lidar"],
            "geotags": ["35.6576", "139.1685"],
            "country": "Japan",
            "city": "Hachioji, Tokyo",
            "year": YEAR,
            "length": f"{length:.0f}",
            "width": f"{np.percentile(road.width, 5):.1f}-{np.percentile(road.width, 95):.1f}",
            "pitboxes": str(PITS),
            "run": "a to b",
            "author": "kotaooka",
            "version": "0.2.0",
            "url": "https://github.com/kotaooka/ac-wada-touge",
        }
        (ui / "ui_track.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if extension:
        (out / "extension").mkdir()
        (out / "extension" / "ext_config.ini").write_text(extension, encoding="utf-8")
    return out


def game_running():
    if sys.platform != "win32":
        return False
    listing = subprocess.run(["tasklist", "/FI", "IMAGENAME eq acs.exe"], capture_output=True, text=True, check=True)
    return "acs.exe" in listing.stdout


def install(source, game, replace=False):
    if game_running():
        raise RuntimeError("Assetto Corsa is running. Close it first. Nothing was changed")
    target = Path(game) / "content" / "tracks" / TRACK_ID
    if not (Path(game) / "content" / "tracks").is_dir():
        raise FileNotFoundError(f"{game} does not look like an Assetto Corsa folder")
    if target.exists():
        if not replace:
            raise FileExistsError(f"{target} already exists. Add --replace to overwrite it")
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return target
