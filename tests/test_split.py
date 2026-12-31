import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import split
import vao

from wadatouge.kn5 import Kn5, Material, Mesh, read_kn5, write_kn5


def strip(name, count, material="steel", step=1.0, **more):
    x = np.arange(count) * step
    p = np.stack([np.c_[x, x * 0, x * 0], np.c_[x, x * 0, x * 0 + 1], np.c_[x + step, x * 0, x * 0 + 1], np.c_[x + step, x * 0, x * 0]], 1)
    t = np.array([[0, 1, 2], [0, 2, 3]]) + 4 * np.arange(count)[:, None, None]
    uv = np.random.default_rng(1).random((4 * count, 2)).astype(np.float32)
    return Mesh(name, p.reshape(-1, 3).astype(np.float32), uv, t.reshape(-1, 3), material, **more)


def folder(tmp_path, *meshes):
    kinds = [Material("steel", "ksPerPixel"), Material("leaf", "ksTree", alpha_test=True), Material("chain", "ksPerPixel", blend=1), Material("glass", "ksPerPixel", blend=1)]
    write_kn5(tmp_path / "a.kn5", Kn5({}, kinds, list(meshes), []))
    light = np.random.default_rng(2)
    records = [vao.Record(m.name, tuple(map(float, m.points[0])), light.integers(0, 255, len(m.points), np.uint8)) for m in meshes]
    vao.write_patch(tmp_path / "models_a.vao-patch", records, {"note.txt": "kept"})
    return tmp_path


def triangles(path):
    values = {(r.name, r.anchor): r.values for r in vao.read_patch(path / "models_a.vao-patch")}
    out = []
    for m in read_kn5(path / "a.kn5").meshes:
        light = values[m.name, tuple(map(float, m.points[0]))]
        corner = np.c_[m.points, m.normals(), m.uv, m.tangents(m.normals()), light]
        out += [(m.material, *row) for row in corner[m.triangles].reshape(len(m.triangles), -1).tolist()]
    return sorted(out)


def test_splitting_keeps_every_triangle_and_its_shading(tmp_path):
    course = folder(tmp_path, strip("OBJ_rail_000", 2000), strip("TREE_leaf_0_000", 400, "leaf"), strip("FOREST_leaf_000", 400, "leaf"))
    before = triangles(course)
    split.split(course)
    assert triangles(course) == before
    meshes = read_kn5(course / "a.kn5").meshes
    rails = [m for m in meshes if m.name.startswith("OBJ_rail")]
    assert len(rails) > 10
    assert max(np.ptp(m.points[:, 0]) for m in rails) <= split.CELL + 1


def test_nothing_is_hidden_by_distance(tmp_path):
    course = folder(tmp_path, strip("OBJ_rail_000", 2000), strip("TREE_leaf_0_000", 400, "leaf"))
    split.split(course)
    assert all(m.renderable and not m.lod_in and not m.lod_out for m in read_kn5(course / "a.kn5").meshes)


def test_see_through_wire_mesh_is_split_but_other_glass_is_not(tmp_path):
    course = folder(tmp_path, strip("OBJ_chain_000", 2000, "chain", transparent=True, shadows=False), strip("OBJ_glass_000", 2000, "glass", transparent=True))
    before = triangles(course)
    split.split(course)
    assert triangles(course) == before
    meshes = read_kn5(course / "a.kn5").meshes
    assert sum(m.material == "chain" for m in meshes) > 10 and sum(m.material == "glass" for m in meshes) == 1
    assert all(m.transparent for m in meshes) and not any(m.shadows for m in meshes if m.material == "chain")


def test_solid_and_short_things_stay_whole(tmp_path):
    course = folder(tmp_path, strip("1WALL_ROCK_000", 2000), strip("OBJ_post_000", 2000, step=0.05), strip("OBJ_few_000", 1000))
    split.split(course)
    assert [m.name for m in read_kn5(course / "a.kn5").meshes] == ["1WALL_ROCK_000", "OBJ_post_000", "OBJ_few_000"]


def test_only_some_leaves_cast_shadows_and_the_far_forest_none(tmp_path):
    course = folder(tmp_path, strip("TREE_leaf_0_000", 4000, "leaf"), strip("FOREST_leaf_000", 40, "leaf"), strip("OBJ_leaf_000", 40, "leaf"))
    split.split(course)
    meshes = read_kn5(course / "a.kn5").meshes
    casts = {part: sum(len(m.triangles) for m in meshes if m.shadows and m.name.startswith(part)) for part in ("TREE", "FOREST", "OBJ")}
    assert abs(casts["TREE"] / 8000 - split.SHADE) < 0.03
    assert casts["FOREST"] == 0 and casts["OBJ"] == 80


def test_a_leaf_is_never_cut_in_half():
    mesh = strip("TREE_leaf_0_000", 500, "leaf")
    for part, _ in split.shaded(mesh):
        assert len(part.points) == 2 * len(part.triangles)
