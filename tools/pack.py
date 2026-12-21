import argparse
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wadatouge.grid import ORIGIN
from wadatouge.mesh import to_track
from wadatouge.track import TRACK_ID

APP = "apps/python/wada_distance"


def centre_text(road):
    centre = to_track(np.c_[road.centre, np.zeros(len(road.s))], ORIGIN)
    left = to_track(np.c_[road.left, np.zeros(len(road.s))], ORIGIN)
    i = len(centre) // 2
    way, side = centre[i + 1] - centre[i - 1], left[i] - centre[i]
    sign = 1.0 if way[0] * side[2] - way[2] * side[0] > 0 else -1.0
    return f"{sign}\n" + "\n".join(f"{p[0]:.2f} {p[2]:.2f} {s:.1f}" for p, s in zip(centre, road.s)) + "\n"


def pack(build, road, out):
    track = Path(build) / TRACK_ID
    version = json.loads((track / "ui" / "downhill" / "ui_track.json").read_text(encoding="utf-8"))["version"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    course, app = out / f"{TRACK_ID}-{version}.zip", out / f"wada_distance-{version}.zip"
    with zipfile.ZipFile(course, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(track.rglob("*")):
            if path.is_file():
                archive.write(path, f"content/tracks/{TRACK_ID}/{path.relative_to(track).as_posix()}")
        for name in ("README.md", "README.ja.md", "LICENSE"):
            archive.write(ROOT / name, name)
    with zipfile.ZipFile(app, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "tools" / "wada_distance" / "wada_distance.py", f"{APP}/wada_distance.py")
        archive.writestr(f"{APP}/centre.txt", centre_text(road))
        archive.write(ROOT / "LICENSE", "LICENSE")
    return course, app


def main():
    parser = argparse.ArgumentParser(description="作ったコースと距離表示アプリを、それぞれ zip にまとめる")
    parser.add_argument("--build", default=str(ROOT / "build"))
    parser.add_argument("--out", default=str(ROOT / "dist"))
    args = parser.parse_args()
    with open(ROOT / "cache" / "road.pkl", "rb") as file:
        road = pickle.load(file)
    for target in pack(args.build, road, args.out):
        print(target, round(target.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
