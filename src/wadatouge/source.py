import json

import numpy as np

from .grid import to_plane

DOWN = [
    391709815, 248034787, 1080066890, 1080066891, 1080066892, 1080066893, 1080066894,
    1080066895, 839943127, 839943126, 839943120, 839943121, 839943119, 248034788,
]
BRIDGES = [1080066891, 1080066893, 1080066895, 839943126]


def load_ways(path):
    with open(path, encoding="utf-8") as f:
        return {w["id"]: w for w in json.load(f)["elements"] if w["type"] == "way"}


def way_points(way):
    return np.stack(to_plane([p["lat"] for p in way["geometry"]], [p["lon"] for p in way["geometry"]]), -1)


def trimmed(line, start):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    first = [np.interp(start, s, line[:, 0]), np.interp(start, s, line[:, 1])]
    return np.vstack([first, line[s > start]])


def join_ways(ways, ids=DOWN):
    parts = [way_points(ways[i]) for i in ids]
    if len(parts) > 1 and min(np.hypot(*(parts[0][0] - e)) for e in parts[1][[0, -1]]) < 0.01:
        parts[0] = parts[0][::-1]
    line = parts[0]
    for i, p in zip(ids[1:], parts[1:]):
        if np.hypot(*(p[0] - line[-1])) > 0.01:
            p = p[::-1]
        if np.hypot(*(p[0] - line[-1])) > 0.01:
            raise ValueError(f"way {i} does not connect to the road")
        line = np.concatenate([line, p[1:]])
    return line
