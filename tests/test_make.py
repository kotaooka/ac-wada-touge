import csv
import sys
from pathlib import Path

import numpy as np
import pytest

from wadatouge import source

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make

ROWS = make.ROWS
NEEDED = [ROOT / "cache" / name for name in ("osm.json", "dem.npz")]
real = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the downloaded map data")


@pytest.fixture
def built(monkeypatch, tmp_path):
    kept = {}
    monkeypatch.setattr(make, "save", lambda name, thing: kept.update({name: thing}))

    def run(drop=None):
        with open(ROWS, encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        left = [row for row in rows if (row["kind"], row["start"], row["side"]) != drop]
        assert len(rows) - len(left) == (drop is not None)
        path = tmp_path / "rows.csv"
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, rows[0].keys())
            writer.writeheader()
            writer.writerows(left)
        monkeypatch.setattr(make, "ROWS", path)
        make.shape_road()
        monkeypatch.setattr(make, "ROWS", ROWS)
        return kept["road.pkl"]

    return run


def test_the_start_of_a_line_is_cut_off_at_the_asked_distance():
    line = source.trimmed(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [10.0, 20.0]]), 12.0)
    assert np.allclose(line, [[10.0, 2.0], [10.0, 10.0], [10.0, 20.0]])


@real
def test_the_road_step_makes_the_whole_road_from_the_elevation_data_and_the_map_line(built):
    made = built()
    middle = made.surface(np.array([0.5]))[:, 0]
    assert 3500 <= np.hypot(*np.diff(made.centre, axis=0).T).sum() <= 3700
    assert abs(middle.max() - middle.min() - 355) <= 10


@real
@pytest.mark.parametrize("start,side", [("701", "left"), ("2168", "right")])
def test_a_plain_or_straight_edge_row_changes_the_road_where_it_stands(built, start, side):
    whole, without = built(), built(("edge", start, side))
    i = int(np.argmin(abs(whole.s - float(start))))
    near = slice(i, i + 100)
    assert np.hypot(*(getattr(whole, side)[near] - getattr(without, side)[near]).T).max() > 0.05
