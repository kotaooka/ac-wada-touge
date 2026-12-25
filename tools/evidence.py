import argparse
import io
import math
import pickle
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from check_road import compare

from wadatouge.grid import Raster
from wadatouge.landmarks import load

CACHE = ROOT / "cache"
TILES = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.png"
LAYERS = (("dem1a_png", 17), ("dem5a_png", 15))
NATIONAL = 0.5
SHAPING = ("edge", "level", "norail", "pulloff", "clearing", "shoulder", "junction", "taper", "height", "toe", "bench")


def tile(layer, z, x, y):
    path = CACHE / "gsi" / layer / f"{z}_{x}_{y}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(TILES.format(layer=layer, z=z, x=x, y=y), headers={"User-Agent": "wadatouge-build/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                path.write_bytes(reply.read())
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            path.write_bytes(b"")
    if not path.stat().st_size:
        return None
    rgb = np.asarray(Image.open(io.BytesIO(path.read_bytes())).convert("RGB")).astype(np.int64)
    raw = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
    height = np.where(raw < 2**23, raw, raw - 2**24) * 0.01
    return np.where(raw == 2**23, np.nan, height)


def national(lon, lat, layer, z):
    n = 2**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n
    out = np.full(len(lon), np.nan)
    for x, y in sorted(set(zip(fx.astype(int), fy.astype(int)))):
        grid = tile(layer, z, x, y)
        k = (fx.astype(int) == x) & (fy.astype(int) == y)
        if grid is not None:
            out[k] = grid[np.clip(((fy[k] - y) * 256).astype(int), 0, 255), np.clip(((fx[k] - x) * 256).astype(int), 0, 255)]
    return out


def comparable(road, other):
    return np.isfinite(other) & ~road.filled


def counted(rows):
    return Counter(row["certainty"] for row in rows if row["kind"] not in SHAPING)


def main():
    parser = argparse.ArgumentParser(description="README に載せる数字を出す（路面と標高データの差、道ばたの物の件数、国土地理院の標高との照合）")
    parser.add_argument("--offline", action="store_true", help="国土地理院の標高タイルを取りに行かない")
    args = parser.parse_args()
    with open(CACHE / "road.pkl", "rb") as file:
        road = pickle.load(file)
    d = np.load(CACHE / "dem.npz")
    dem = Raster(d["a"], d["b"][0], d["b"][3], 0.25)
    middle = road.surface(np.array([0.5]))[:, 0]
    step = np.hypot(*np.diff(road.centre, axis=0).T)
    k = np.searchsorted(road.s, np.arange(road.s[0], road.s[-1], 20.0))
    grade = np.abs(np.diff(middle[k])) / np.diff(road.s[k]) * 100
    print(f"length {step.sum():.0f} m, s {road.s[0]:.0f}..{road.s[-1]:.0f}")
    print(f"height {middle.max():.1f} m -> {middle.min():.1f} m, fall {middle.max() - middle.min():.1f} m")
    print(f"gradient over 20 m: mean {grade.mean():.1f} %, 90% {np.percentile(grade, 90):.1f} %, steepest {grade.max():.1f} %")
    print("width percentiles 10/50/90:", np.round(np.percentile(road.width, [10, 50, 90]), 1), "narrowest", round(float(road.width.min()), 1))
    rows = load(ROOT / "data" / "landmarks.csv")
    found = compare(road, dem, rows)
    print(f"road vs Tokyo 0.25 m grid: 95% within {found.typical_all:.3f} m, largest {found.middle:.2f} m in the middle and {found.side:.2f} m near the edges")
    things = counted(rows)
    print(f"things by the road: {sum(things.values())} ({', '.join(f'{k} {n}' for k, n in things.most_common())})")
    if args.offline:
        return 0
    passed = True
    lon, lat = Transformer.from_crs("EPSG:6677", "EPSG:4326", always_xy=True).transform(road.centre[:, 0], road.centre[:, 1])
    for layer, z in LAYERS:
        other = national(np.asarray(lon), np.asarray(lat), layer, z)
        good = comparable(road, other)
        if not good.any():
            print(f"{layer}: no data here")
            passed &= layer != LAYERS[0][0]
            continue
        gap = middle[good] - other[good]
        if layer == LAYERS[0][0]:
            passed = np.percentile(abs(gap), 95) <= NATIONAL
            print(f"{'PASS' if passed else 'FAIL'}  limit {NATIONAL} m at 95% of points")
        print(f"{layer}: {good.mean() * 100:.0f}% of the road covered, median {np.median(gap):+.2f} m, 50% within {np.percentile(abs(gap), 50):.2f} m, 95% within {np.percentile(abs(gap), 95):.2f} m")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
