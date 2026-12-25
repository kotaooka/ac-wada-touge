import sys
from pathlib import Path

import numpy as np
import pytest

from wadatouge import build, surface
from wadatouge.grid import ORIGIN
from wadatouge.mesh import to_track

TOOLS = Path("cache/handoff/tools")
NEEDED = [TOOLS / "b3.py", Path("cache/road.pkl"), Path("cache/terrain.pkl"), Path("cache/dem_filled.npz")]


@pytest.fixture(scope="module")
def course():
    sys.path.insert(0, str(TOOLS))
    try:
        import b3
    finally:
        sys.path.remove(str(TOOLS))
    road, terrain, dem, rows, sides, _ = b3.load()
    land = build.placing(road, terrain, dem, sides)
    return road, land, list(build.fixtures(road, rows, dem, sides=sides, ground=land))


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the built course data")
def test_every_numbered_plate_lies_on_a_face_and_looks_at_the_road(course):
    road, land, items = course
    others = [(material, part) for tag, material, part in items if "/numbered/" not in tag and (material == "chain" or build.solid(tag, material)) and len(part[0]) and len(part[3])]
    base = np.cumsum([0] + [len(part[0]) for _, part in others[:-1]])
    solids = surface.Soup(np.concatenate([part[0] for _, part in others]), np.concatenate([np.asarray(part[3]) + b for (_, part), b in zip(others, base, strict=True)]))
    tags = sorted({tag for tag, _, _ in items if "/numbered/" in tag})
    assert len(tags) >= 20
    for tag in tags:
        parts = {material: part for t, material, part in items if t == tag}
        faces = [part for material, part in parts.items() if material.startswith("plate_")]
        points = np.concatenate([p for p, *_ in faces])
        normal = np.concatenate([n for _, _, n, *_ in faces]).mean(0)
        normal /= np.linalg.norm(normal)
        behind = np.fmin(solids.reached(points, points - normal * 0.5), land.soup.reached(points, points - normal * 0.5)) * 0.5
        assert np.isfinite(behind).all() and behind.max() < 0.05, (tag, behind)
        ahead = np.fmin(solids.reached(points + normal * 0.002, points + normal * 0.4), land.soup.reached(points + normal * 0.002, points + normal * 0.4))
        assert not np.isfinite(ahead).any(), (tag, ahead)
        i = int(np.argmin(abs(road.s - float(tag.rpartition("@")[2]))))
        middle = to_track(np.r_[road.centre[i], road.heights[i].mean()][None], ORIGIN)[0]
        toward = (middle - points.mean(0)) * [1.0, 0.0, 1.0]
        level = normal * [1.0, 0.0, 1.0]
        assert level @ toward / np.linalg.norm(level) / np.linalg.norm(toward) > 0.85, tag
        assert normal[1] > -0.05, tag
        assert len(parts["steel"][0]) == 24, tag


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the built course data")
def test_every_piece_beside_the_road_is_a_whole_mesh(course):
    _, _, items = course
    assert any(tag.startswith("eaves/") for tag, *_ in items)
    for tag, _, part in items:
        assert len(part) == 4 and np.asarray(part[0]).ndim == 2 and np.asarray(part[3]).ndim == 2, tag


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs the built course data")
def test_the_gravel_floor_of_the_shed_shows_above_the_drawn_ground(course):
    _, land, items = course
    p, _, _, t = next(part for tag, material, part in items if tag.startswith("works/") and material == "v_gravel")
    spots = np.concatenate([p, p[t].mean(1)])
    gap = spots[:, 1] - land.sample(spots[:, 0] + ORIGIN[0], ORIGIN[1] - spots[:, 2])
    assert 0.005 < gap.min() and gap.max() < 0.035
    cones = [part[0] for tag, material, part in items if tag.startswith("works/") and material == "cone_red"]
    plate = next(q[:24] for q in cones if abs(q[:, [0, 2]].mean(0) - p[:, [0, 2]].mean(0)).max() < 1.5)
    level = np.sort(plate[:, 1] - land.sample(plate[:, 0] + ORIGIN[0], ORIGIN[1] - plate[:, 2]))
    assert level[:12].max() < 0.022 and level[12:].min() > 0.025
