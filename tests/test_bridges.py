import numpy as np
from test_road import synthetic

from wadatouge import bridges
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
