import sys
from pathlib import Path

import numpy as np
import pytest
from test_road import synthetic

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import check_road
import evidence

from wadatouge.landmarks import load
from wadatouge.road import extract_road


def row(kind, start, end, style="", side="both", size="", certainty="確認"):
    return {"kind": kind, "start": start, "end": end, "style": style, "side": side, "size": size, "certainty": certainty}


@pytest.fixture
def course():
    dem, line, *_ = synthetic(5.0, 0.0)
    return extract_road(dem, line), dem


@pytest.mark.parametrize("made", [row("level", 60, 90, size="4;1.5;0"), row("level", 60, 90, "fan", "right"), row("level", 60, 90, "flat", "right")])
def test_shaped_spots_are_set_aside_from_the_limit_only(course, made):
    road, dem = course
    road.heights[(road.s >= 60) & (road.s <= 90)] += 0.5
    plain, aside = check_road.compare(road, dem), check_road.compare(road, dem, [made])
    assert plain.typical > check_road.TYPICAL > aside.typical
    assert aside.typical_all == plain.typical and aside.middle == plain.middle > 0.4


def test_bridges_are_set_aside():
    s = np.array([1080.0, 1087.0, 1100.0, 1141.0, 1152.0])
    assert check_road.set_aside(s, []).tolist() == [False, True, False, True, True]


def test_filled_stretches_are_left_out_of_the_comparison_with_the_national_grid(course):
    road, _ = course
    road.filled[:] = False
    road.filled[10:20] = True
    other = np.zeros(len(road.s))
    other[0] = np.nan
    good = evidence.comparable(road, other)
    assert not good[0] and not good[10:20].any() and good.sum() == len(road.s) - 11


def test_only_things_that_stand_by_the_road_are_counted():
    rows = [row("rail", 1, 2), row("mirror", 1, 1, certainty="推定位置"), row("edge", 1, 2), row("norail", 1, 2), row("height", 1, 2), row("board", 1, 1, certainty="実物なし")]
    assert evidence.counted(rows) == {"確認": 1, "推定位置": 1, "実物なし": 1}


def test_the_readmes_give_the_number_of_things_by_the_road():
    found = evidence.counted(load("data/landmarks.csv"))
    whole = sum(found.values())
    assert f"| {whole}. Of these, {found['確認']} were checked on photos and {found['推定位置']} were placed by estimate" in Path("README.md").read_text(encoding="utf-8")
    assert f"| {whole} 件。うち {found['確認']} 件は写真で確認、{found['推定位置']} 件" in Path("README.ja.md").read_text(encoding="utf-8")
