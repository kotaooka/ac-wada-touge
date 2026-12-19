import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from wadatouge.grid import Raster

TYPICAL = 0.07
WORST = 0.2
EDGE = 0.3


def compare(road, dem):
    f = np.linspace(0.1, 0.9, 9)
    p = road.position(f)
    ground = dem.sample(p[..., 0].ravel(), p[..., 1].ravel()).reshape(len(road.s), len(f))
    error = np.abs(ground - road.surface(f))
    error[road.filled] = np.nan
    middle = np.nan_to_num(error[:, (f > EDGE - 0.01) & (f < 1 - EDGE + 0.01)]).max(1)
    return float(np.nanpercentile(error, 95)), float(middle.max()), road.s[middle > WORST]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="cache")
    cache = Path(p.parse_args().cache)
    road = pickle.loads((cache / "road.pkl").read_bytes())
    data = np.load(cache / "dem.npz")
    typical, worst, where = compare(road, Raster(data["a"], data["b"][0], data["b"][3], 0.25))
    print(f"{'PASS' if typical <= TYPICAL else 'FAIL'}  95% of points: {typical:.3f} m (limit {TYPICAL})")
    print(f"{'PASS' if worst <= WORST else 'FAIL'}  worst away from the edges: {worst:.3f} m (limit {WORST})")
    if len(where):
        print("      at", sorted({int(round(s)) for s in where}), "m from the pass")
    return int(typical > TYPICAL or worst > WORST)


if __name__ == "__main__":
    raise SystemExit(main())
