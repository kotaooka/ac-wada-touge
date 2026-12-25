import argparse
import pickle
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wadatouge import landmarks
from wadatouge.bridges import BRIDGES
from wadatouge.grid import Raster

TYPICAL = 0.07
NOTED = 0.2
EDGE = 0.3
SPOTS = np.linspace(0.1, 0.9, 9)


class Difference(NamedTuple):
    typical: float
    typical_all: float
    middle: float
    side: float
    where: list


def set_aside(s, rows):
    out = np.zeros(len(s), bool)
    for start, end, _, *soft in landmarks.level_spots(rows):
        reach = soft[1] if len(soft) > 1 else 9.0
        out |= (s >= start - reach) & (s <= end + reach)
    for _, start, end, *_ in landmarks.fan_spots(rows) + landmarks.flat_spots(rows):
        out |= (s >= start) & (s <= end)
    for bridge in BRIDGES:
        for side in ("left", "right"):
            if bridge[side]:
                out |= (s >= bridge[side]["deck"][0]) & (s <= bridge[side]["deck"][1])
    return out


def compare(road, dem, rows=()):
    p = road.position(SPOTS)
    ground = dem.sample(p[..., 0].ravel(), p[..., 1].ravel()).reshape(len(road.s), len(SPOTS))
    error = np.abs(ground - road.surface(SPOTS))
    error[road.filled] = np.nan
    inner = (SPOTS > EDGE - 0.01) & (SPOTS < 1 - EDGE + 0.01)
    middle, side = (np.nan_to_num(error[:, k]).max(1) for k in (inner, ~inner))
    typical = np.nanpercentile(error[~set_aside(road.s, rows)], 95)
    return Difference(float(typical), float(np.nanpercentile(error, 95)), float(middle.max()), float(side.max()), sorted({round(s) for s in road.s[middle > NOTED]}))


def main():
    p = argparse.ArgumentParser(description="路面の高さを東京都の 0.25 m 標高と照らす")
    p.add_argument("--cache", default="cache")
    cache = Path(p.parse_args().cache)
    road = pickle.loads((cache / "road.pkl").read_bytes())
    data = np.load(cache / "dem.npz")
    found = compare(road, Raster(data["a"], data["b"][0], data["b"][3], 0.25), landmarks.load(ROOT / "data" / "landmarks.csv"))
    passed = found.typical <= TYPICAL
    print(f"{'PASS' if passed else 'FAIL'}  95% of points: {found.typical:.3f} m (limit {TYPICAL}; filled, bridge and shaped spots set aside)")
    print(f"      95% of points with bridges and shaped spots: {found.typical_all:.3f} m")
    print(f"      largest difference: {found.middle:.2f} m in the middle of the road, {found.side:.2f} m near its edges")
    if found.where:
        print(f"      more than {NOTED} m in the middle at", found.where, "m from the pass")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
