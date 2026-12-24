from pathlib import Path

import numpy as np
import pytest
from test_road import synthetic

from wadatouge import bridges, cladding
from wadatouge.road import extract_road

SPEC = {"open": (101.0, 105.0), "deck": (100.0, 106.0), "rail": "beam"}


def test_the_ground_stays_up_at_the_road_edge_outside_the_deck():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    bridge = {"name": "x", "left": SPEC, "right": None}
    left, right = (bridges.Edge(road, name) for name in ("left", "right"))
    on_left, out, _ = left.plan(np.array([99.0, 103.0, 107.0]))
    on_right = right.plan(np.array([103.0]))[0]
    spots = np.vstack([on_left, on_right, on_left[1:2] + out[1:2] * 0.5])
    assert bridges.abutting(road, bridge, spots).tolist() == [True, False, True, True, False]


def test_the_slot_between_the_asphalt_and_the_kerb_is_closed():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    edge = bridges.Edge(road, "left", (0.0, 0.0))
    p, uv, n, t = bridges.filler(edge, edge, SPEC)
    s = bridges.samples(*SPEC["deck"], 0.25)
    base, out = edge.at(s)
    reach = ((p.reshape(-1, 2, 3) - base[:, None]) * out[:, None]).sum(-1)
    assert (reach[:, 0] < 0).all() and (reach[:, 1] > bridges.KERB_IN).all()
    assert np.allclose(p.reshape(-1, 2, 3)[:, 0, 1], base[:, 1] - bridges.DROP)
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    assert (face[:, 1] > 0).all() and len(uv) == len(n) == len(p)


def test_the_village_bridge_has_mossy_kerbs_and_leaves_beside_the_road():
    assert bridges.SKINS["picket"] == ("v_bmoss", "v_blitter")
    folder = Path("cache/cc0/ph")
    if not folder.exists():
        pytest.skip("素材が無い")
    made = cladding.pictures(folder, only=("v_bconc", "v_bmoss", "v_blitter"))
    light = {name: np.asarray(made[name].convert("RGB")).astype(float).mean((0, 1)) for name in ("v_bconc", "v_bmoss", "v_blitter")}
    for name in ("v_bmoss", "v_blitter"):
        assert light[name].mean() < 0.7 * light["v_bconc"].mean()
        assert light[name][0] > light[name][2]


def test_the_leaves_lie_just_above_the_ground_beside_the_road():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    spec = {"open": (101.0, 105.0), "deck": (100.0, 106.0), "rail": "picket", "leaves": (96.0, 109.0)}
    true = bridges.Edge(road, "left", (0.0, 0.0))
    parts = bridges.leaves(true, bridges.Chord(true, *spec["deck"]), spec)
    assert len(parts) == 3
    for (p, _, _, t), (a, b) in zip(parts, ((96.0, 100.0), (100.0, 106.0), (106.0, 109.0))):
        base, out = true.at(bridges.samples(a, b, 0.25))
        reach = p.reshape(-1, 2, 3) - base[:, None]
        assert (reach[..., 1] > 0).all() and (reach[..., 1] < 0.05).all()
        across = (reach * out[:, None]).sum(-1)
        assert (across[:, 0] < 0).all() and (across[:, 1] > 0).all() and (across[:, 1] < 0.7).all()
        assert (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] > 0).all()


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_name_plate_reads_the_right_way_round(side):
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    spec = {"open": (101.0, 105.0), "deck": (100.0, 106.0), "rail": "picket", "plate": True}
    edge = bridges.Edge(road, side, (0.0, 0.0))
    (p, uv, n, _), = bridges.picket_rail(edge, spec)[1]
    right = np.cross([0.0, 1.0, 0.0], n[0])
    assert np.corrcoef(p @ right, uv[:, 0])[0, 1] > 0.99
    assert uv.min() > -0.01 and uv.max() < 1.01


def test_the_leaves_have_no_slit_where_a_wide_gap_meets_the_deck():
    dem, line, *_ = synthetic(5.0, 0.0)
    road = extract_road(dem, line)
    spec = {"open": (101.0, 105.0), "deck": (100.0, 106.0), "rail": "picket", "leaves": (96.0, 109.0)}
    true = bridges.Edge(road, "left", (0.0, 0.0))
    chord = bridges.Chord(true, *spec["deck"])
    chord.ends = chord.ends + chord.out * 0.4
    before, middle, after = (part[0].reshape(-1, 2, 3) for part in bridges.leaves(true, chord, spec))
    assert np.allclose(before[-1], middle[0]) and np.allclose(after[0], middle[-1])
