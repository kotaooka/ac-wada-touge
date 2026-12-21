import numpy as np

METRES = 2.0


def loft(sections, closed=True, ends=True, tile=METRES, flip=False):
    s = np.asarray(sections, float)
    count, ring = s.shape[:2]
    middle = s.mean(1)
    along = np.gradient(middle, axis=0) if count > 2 else np.tile(middle[-1] - middle[0], (count, 1))
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))] / tile
    around = np.c_[np.zeros(count), np.cumsum(np.linalg.norm(np.diff(s, axis=1, append=s[:, :1]), axis=2), axis=1)] / tile
    points, uvs, normals, tris = [], [], [], []
    start = 0
    for k in range(ring if closed else ring - 1):
        j = (k + 1) % ring
        a, b = s[:, k], s[:, j]
        n = np.cross(along, b - a)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(length > 1e-9, n / np.maximum(length, 1e-9), [0.0, 1.0, 0.0])
        out = ((a + b) / 2 - middle) * n
        sign = -1.0 if (out.sum() < 0) != flip else 1.0
        if not closed:
            sign = -1.0 if flip else 1.0
        n = n * sign
        points += [a, b]
        uvs += [np.c_[run, around[:, k]], np.c_[run, around[:, k + 1]]]
        normals += [n, n]
        i = start + np.arange(count - 1)
        quads = np.c_[i, i + 1, i + 1 + count, i + count]
        first = np.cross(a[1] - a[0], b[1] - a[0]) @ n[0]
        if first < 0:
            quads = quads[:, ::-1]
        tris.append(np.r_[quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        start += 2 * count
    if closed and ends:
        for at, way in ((0, -along[0]), (-1, along[-1])):
            p = s[at]
            i = start + np.arange(1, ring - 1)
            fan = np.c_[np.full(ring - 2, start), i, i + 1]
            if np.cross(p[1] - p[0], p[2] - p[0]) @ way < 0:
                fan = fan[:, ::-1]
            flatten = p - p.mean(0)
            side = np.cross(way, [0.0, 1.0, 0.0])
            side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
            points.append(p)
            uvs.append(np.c_[flatten @ side, -flatten[:, 1]] / tile)
            normals.append(np.tile(way, (ring, 1)))
            tris.append(fan)
            start += ring
    return np.concatenate(points), np.concatenate(uvs), np.concatenate(normals), np.concatenate(tris)


def beam(path, across, wide, high, tile=METRES, lift=0.0):
    p = np.asarray(path, float) + [0.0, lift, 0.0]
    a = np.asarray(across, float)
    a = np.tile(a, (len(p), 1)) if a.ndim == 1 else a
    up = np.array([0.0, high, 0.0])
    return loft(np.stack([p - a * wide / 2, p + a * wide / 2, p + a * wide / 2 + up, p - a * wide / 2 + up], 1), tile=tile)


def facing(corners, toward, uv=((0, 1), (1, 1), (1, 0), (0, 0))):
    c = np.asarray(corners, float)
    uv = np.asarray(uv, float)
    n = np.cross(c[1] - c[0], c[2] - c[0])
    if n @ toward < 0:
        c, uv, n = c[[1, 0, 3, 2]], uv[[1, 0, 3, 2]], -n
    n = np.tile(n / np.linalg.norm(n), (4, 1))
    return c, uv, n, np.array([[0, 1, 2], [0, 2, 3]])
