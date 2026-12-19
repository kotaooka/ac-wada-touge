import numpy as np

from wadatouge.mesh import road_meshes, split_by_chunk, terrain
from wadatouge.road import extract_road

from test_road import synthetic


def heights_below(points, tris, xz):
    out = np.full(len(xz), np.nan)
    a, b, c = (points[tris[:, i]] for i in range(3))
    v0, v1 = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    for i, q in enumerate(xz):
        w = q - a[:, [0, 2]]
        u = (w[:, 0] * v1[:, 1] - v1[:, 0] * w[:, 1]) / den
        v = (v0[:, 0] * w[:, 1] - w[:, 0] * v0[:, 1]) / den
        hit = np.nonzero((u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5))[0]
        if len(hit):
            k = hit[0]
            out[i] = a[k, 1] + u[k] * (b - a)[k, 1] + v[k] * (c - a)[k, 1]
    return out


def test_road_has_no_holes_steps_or_flipped_faces():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    meshes = road_meshes(road, (0.0, 0.0))
    p, t = [], []
    n = 0
    for m in meshes:
        p.append(m.points)
        t.append(m.triangles + n)
        n += len(m.points)
        assert (m.normals()[:, 1] > 0).all()
    p, t = np.concatenate(p), np.concatenate(t)
    for f in (0.05, 0.5, 0.95):
        q = road.position(np.array([f]))[5:-5, 0]
        y = heights_below(p, t, np.c_[q[:, 0], -q[:, 1]])
        assert np.isfinite(y).all()
        assert np.abs(np.diff(y)).max() < 0.15


def test_terrain_meets_the_road_edge_without_covering_the_road():
    dem, line, *_ = synthetic(4.0, 0.0)
    road = extract_road(dem, line)
    pts, tris = terrain(dem, road, rings=((6, 0.5), (20, 1.0)))
    cen = pts[tris].mean(1)
    k = np.argmin(np.hypot(*(cen[:, None, :2] - road.centre[None, 20:-20:4]).transpose(2, 0, 1)), 1)
    d = np.hypot(*(cen[:, :2] - road.centre[20:-20:4][k]).T)
    assert d.min() > 1.6
    edge = {tuple(v) for v in np.round(road.left[5:-5], 3)}
    used = {tuple(v) for v in np.round(pts[np.unique(tris)][:, :2], 3)}
    assert len(edge - used) == 0


def test_chunks_stay_under_the_vertex_limit_and_keep_every_triangle():
    rng = np.random.default_rng(0)
    pts = rng.random((90000, 3))
    tris = rng.integers(0, 90000, (120000, 3))
    parts = split_by_chunk(pts, tris, np.zeros(len(tris), int))
    assert sum(len(t) for _, _, t in parts) == len(tris)
    assert max(len(i) for _, i, _ in parts) <= 65535
