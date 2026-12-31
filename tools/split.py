import argparse
import sys
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import vao

from wadatouge.kn5 import read_kn5, write_kn5

CELL = 120.0
FEW = 3000
ONLY = ("OBJ_",)
VEILS = ("chain",)
LEAVES = ("cedar_leaf", "leaf")
SHADE = 0.35
UNSHADED = "FOREST_"


def splits(mesh, size=CELL, few=FEW, only=ONLY):
    flat = np.asarray(mesh.points, float)[:, [0, 2]]
    return (
        mesh.renderable and (not mesh.transparent or mesh.material in VEILS) and not mesh.lod_out and mesh.name.startswith(only)
        and len(mesh.triangles) >= few and np.ptp(flat, axis=0).max() > 2 * size
    )


def parted(mesh, label, shadows=None):
    tris = np.asarray(mesh.triangles, int)
    normal = mesh.normals()
    tangent = mesh.tangents(normal)
    out = []
    for k in np.unique(label):
        used, t = np.unique(tris[label == k], return_inverse=True)
        part = replace(
            mesh, name=f"{mesh.name}_{k:02d}", points=mesh.points[used], uv=mesh.uv[used], normal=normal[used], tangent=tangent[used],
            triangles=t.reshape(-1, 3), shadows=mesh.shadows if shadows is None else shadows[k],
        )
        out.append((part, used))
    return out


def pieces(mesh, size=CELL):
    middle = np.asarray(mesh.points, float)[:, [0, 2]][np.asarray(mesh.triangles, int)].mean(1)
    return parted(mesh, np.unique(np.floor(middle / size).astype(int), axis=0, return_inverse=True)[1].ravel())


def shaded(mesh, share=SHADE):
    tris = np.asarray(mesh.triangles, int)
    n = len(mesh.points)
    links = coo_matrix((np.ones(2 * len(tris)), (tris[:, [0, 1]].ravel(), tris[:, [1, 2]].ravel())), (n, n))
    card = connected_components(links, directed=False)[1][tris[:, 0]]
    casts = np.random.default_rng(zlib.crc32(mesh.name.encode())).random(card.max() + 1) < share
    return parted(mesh, np.where(casts[card], 0, 1), (True, False))


def anchored(name, point):
    return name, tuple(np.asarray(point, np.float32).tolist())


def split(folder, size=CELL, few=FEW, only=ONLY, share=SHADE):
    folder = Path(folder)
    cut = {}
    for path in sorted(folder.glob("*.kn5")):
        model = read_kn5(path)
        meshes = []
        bare = [m for m in model.meshes if m.shadows and m.name.startswith(UNSHADED)]
        for mesh in bare:
            mesh.shadows = False
        for mesh in model.meshes:
            if splits(mesh, size, few, only):
                parts = pieces(mesh, size)
            elif share < 1 and mesh.material in LEAVES and mesh.shadows and mesh.name.startswith("TREE"):
                parts = shaded(mesh, share)
            else:
                parts = []
            if parts:
                cut[anchored(mesh.name, mesh.points[0])] = len(mesh.points), parts
            meshes += [part for part, _ in parts] or [mesh]
        if bare or len(meshes) > len(model.meshes):
            model.meshes = meshes
            write_kn5(path, model)
    for path in sorted(folder.glob("*.vao-patch")):
        records = []
        for r in vao.read_patch(path):
            count, parts = cut.get(anchored(r.name, r.anchor), (0, []))
            if not parts or r.kind == vao.POINTS:
                records.append(r)
                continue
            if len(r.values) != count:
                raise ValueError(f"{path.name}: {r.name} has {len(r.values)} values for {count} points")
            records += [replace(r, name=p.name, anchor=tuple(map(float, p.points[0])), values=r.values[used]) for p, used in parts]
        with zipfile.ZipFile(path) as z:
            extra = {n: z.read(n) for n in z.namelist() if n not in ("Config.ini", vao.ENTRY)}
        vao.write_patch(path, records, extra)
    return {name: len(parts) for (name, _), (_, parts) in cut.items()}


def main():
    parser = argparse.ArgumentParser(description="コースを軽くする。長く続く物を区切り、遠くの森と一部の葉の影を省く。形は変えない")
    parser.add_argument("folder", help="コースのフォルダ")
    parser.add_argument("--size", type=float, default=CELL, help="区切る大きさ（m）")
    args = parser.parse_args()
    for name, count in split(args.folder, args.size).items():
        print(name, count)


if __name__ == "__main__":
    main()
