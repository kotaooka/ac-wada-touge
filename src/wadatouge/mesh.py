import numpy as np
from scipy.spatial import Delaunay, cKDTree

from .kn5 import LIMIT, Mesh


def to_track(points, origin):
    p = np.asarray(points, float)
    return np.stack([p[..., 0] - origin[0], p[..., 2], -(p[..., 1] - origin[1])], axis=-1)


def road_meshes(road, origin, length=50.0, name="1ROAD", material="asphalt"):
    n, k = road.heights.shape
    f = np.linspace(0, 1, k)
    xy = road.position(f)
    p = to_track(np.concatenate([xy, road.heights[..., None]], -1), origin)
    s = road.s
    off = (f - 0.5) * road.width[:, None]
    uv = np.stack([off / 4.0, np.repeat(s[:, None] / 4.0, k, 1)], -1)
    out = []
    step = max(int(round(length / (s[-1] / (n - 1)))), 1)
    for c, a in enumerate(range(0, n - 1, step)):
        b = min(a + step, n - 1) + 1
        rows = b - a
        i = np.arange(rows * k).reshape(rows, k)
        q = [i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]]
        t = np.concatenate([np.stack([q[0], q[2], q[1]], -1), np.stack([q[0], q[3], q[2]], -1)])
        t = t.reshape(-1, 3)
        m = Mesh(f"{name}_{c:03d}", p[a:b].reshape(-1, 3), uv[a:b].reshape(-1, 2), t, material)
        if m.normals()[:, 1].mean() < 0:
            m.triangles = t[:, ::-1]
        out.append(m)
    smooth = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    smooth /= np.linalg.norm(smooth, axis=-1, keepdims=True)
    smooth *= np.sign(smooth[..., 1:2])
    for c, a in enumerate(range(0, n - 1, step)):
        b = min(a + step, n - 1) + 1
        out[c].normal = smooth[a:b].reshape(-1, 3)
    return out


def outline(road):
    return np.concatenate([road.left, road.right[::-1]])


def inside_road(road, points, reach=12.0):
    tree = cKDTree(road.centre)
    k = min(4, len(road.centre))
    d, i = tree.query(points, k=k, distance_upper_bound=reach)
    t = np.gradient(road.centre, axis=0)
    t /= np.hypot(*t.T)[:, None]
    normal = np.c_[-t[:, 1], t[:, 0]]
    a = ((road.left - road.centre) * normal).sum(1)
    b = ((road.right - road.centre) * normal).sum(1)
    hit = np.zeros(len(points), bool)
    last = len(road.centre) - 1
    for j in range(k):
        ok = np.isfinite(d[:, j])
        m = i[ok, j]
        v = points[ok] - road.centre[m]
        side, along = (v * normal[m]).sum(1), (v * t[m]).sum(1)
        free = ~(((m == 0) & (along < -0.01)) | ((m == last) & (along > 0.01)))
        hit[ok] |= (side < a[m] - 1e-6) & (side > b[m] + 1e-6) & (np.abs(along) < 0.8) & free
    return hit


def terrain(dem, road, rings=((12, 0.5), (35, 1.0), (90, 2.5), (290, 8.0))):
    lo, hi = road.centre.min(0) - rings[-1][0], road.centre.max(0) + rings[-1][0]
    tree = cKDTree(road.centre)
    clouds = []
    inner = 0.0
    for reach, cell in rings:
        e, n = np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell)
        g = np.stack(np.meshgrid(e, n), -1).reshape(-1, 2)
        d, _ = tree.query(g, distance_upper_bound=reach)
        g = g[np.isfinite(d) & (d >= inner)]
        clouds.append(g)
        inner = reach
    g = np.concatenate(clouds)
    edges = np.concatenate([road.left, road.right])
    d, _ = cKDTree(edges).query(g, distance_upper_bound=0.35)
    g = g[~np.isfinite(d)]
    g = g[~inside_road(road, g)]
    z = dem.sample(g[:, 0], g[:, 1])
    keep = np.isfinite(z)
    g, z = g[keep], z[keep]
    ez = np.r_[road.heights[:, -1], road.heights[:, 0]]
    xy = np.concatenate([edges, g])
    pts = np.c_[xy, np.r_[ez, z]]
    tri = Delaunay(xy - xy.mean(0)).simplices
    cen = xy[tri].mean(1)
    n = len(road.centre)
    on_road = (tri < 2 * n).all(1) & inside_road(road, cen)
    on_road |= inside_road(road, cen)
    size = np.max([np.hypot(*(xy[tri[:, i]] - xy[tri[:, i - 1]]).T) for i in range(3)], axis=0)
    dist, _ = tree.query(cen)
    cells = np.array([c for _, c in rings])
    allowed = cells[np.minimum(np.searchsorted([r for r, _ in rings], dist), len(rings) - 1)]
    tri = tri[~on_road & (size < np.maximum(allowed * 4, 3.0))]
    a, b, c = (xy[tri[:, i]] for i in range(3))
    ccw = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri[ccw < 0] = tri[ccw < 0][:, ::-1]
    return pts, tri


def split_by_chunk(points, tris, chunk):
    out = []
    for c in np.unique(chunk):
        todo = [tris[chunk == c]]
        while todo:
            t = todo.pop()
            used, inv = np.unique(t, return_inverse=True)
            if len(used) > LIMIT:
                half = len(t) // 2
                todo += [t[half:], t[:half]]
                continue
            out.append((int(c), used, inv.reshape(-1, 3)))
    return out
