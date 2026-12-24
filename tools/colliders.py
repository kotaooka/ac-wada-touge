import argparse
import configparser
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from wadatouge import sideroad
from wadatouge.grid import ORIGIN
from wadatouge.kn5 import read_kn5
from wadatouge.mesh import to_track

FIELDS = ("KEY", "FRICTION", "DAMPING", "WAV", "WAV_PITCH", "FF_EFFECT", "DIRT_ADDITIVE", "IS_VALID_TRACK", "BLACK_FLAG_TIME", "SIN_HEIGHT", "SIN_LENGTH", "IS_PITLANE", "VIBRATION_GAIN", "VIBRATION_LENGTH")
SOUNDS = ("", "grass.wav", "kerb.wav", "sand.wav", "extraturf.wav", "gravel.wav", "dirt.wav", "bridge.wav", "old.wav", "water.wav", "snow.wav", "road.wav")
OPEN, WALL, STEP, VOID, BANK = range(5)
REASON = ("open", "wall", "step", "void", "bank")
STEP_M = 0.05
REACH = 15.0
FAR = 60.0
CELL = 0.25
CAP = 80.0
CLIMB = 0.25
STEEP = 0.15
RISE = 1.5
SEEDS = (20.0, 3400.0)
CLEAR = 0.8
ROOF = 1.3
NEAR = 6.0


class Scene:
    def __init__(self, meshes):
        self.meshes = meshes
        base = np.cumsum([0] + [len(m["p"]) for m in meshes[:-1]]) if meshes else []
        self.points = np.concatenate([m["p"] for m in meshes]).astype(np.float32)
        self.tris = np.concatenate([m["t"].astype(np.int32) + b for m, b in zip(meshes, base, strict=True)]).astype(np.int32)
        self.owner = np.concatenate([np.full(len(m["t"]), i, np.int32) for i, m in enumerate(meshes)])
        self.scene = rtcore_scene.EmbreeScene()
        TriangleMesh(self.scene, self.points, self.tris)

    def cast(self, origin, way, far=None):
        o = np.ascontiguousarray(origin, np.float32)
        d = np.ascontiguousarray(np.broadcast_to(way, o.shape), np.float32)
        if not len(o):
            return np.zeros(0), np.zeros(0, np.int32)
        reach = None if far is None else np.ascontiguousarray(np.broadcast_to(far, len(o)), np.float32)
        got = self.scene.run(o, d, dists=reach, output=1)
        prim = got["primID"].astype(np.int64)
        hit = prim >= 0
        t = np.where(hit, got["tfar"], np.inf)
        return t, np.where(hit, self.owner[np.clip(prim, 0, None)], -1)

    def name(self, i):
        return self.meshes[i]["name"] if i >= 0 else "-"


def family(name):
    return re.sub(r"(_-?\d+)+$", "", name)


def surfaces(path):
    ini = configparser.ConfigParser(strict=False)
    ini.optionxform = str
    ini.read(path, encoding="utf-8")
    return [dict(ini[s]) | {"section": s} for s in ini.sections()]


def key_of(name, keys):
    bare = name.lstrip("0123456789")
    if bare == name:
        return None
    for key in sorted(keys, key=len, reverse=True):
        if bare.startswith(key):
            return key
    return ""


def load(folder, layout, keys):
    ini = configparser.ConfigParser()
    ini.read(folder / f"models_{layout}.ini")
    meshes, nodes = [], []
    for section in ini.sections():
        file = ini[section]["FILE"]
        model = read_kn5(folder / file)
        nodes += model.nodes
        for m in model.meshes:
            if not len(m.triangles):
                continue
            soft = m.name.startswith(("PLANT_", "FAR")) or "leaf" in m.name.lower() or "forest" in file
            meshes.append({"name": m.name, "file": file, "p": np.asarray(m.points, np.float64), "t": np.asarray(m.triangles, np.int64), "shown": m.renderable, "key": key_of(m.name, keys), "soft": soft})
    return meshes, nodes


class Course:
    def __init__(self, path):
        road = pickle.loads(Path(path).read_bytes())
        f = np.array([0.0, 0.5, 1.0])
        xy, z = road.position(f), road.surface(f)
        p = to_track(np.concatenate([xy, z[..., None]], axis=-1), ORIGIN)
        self.right, self.centre, self.left = p[:, 0], p[:, 1], p[:, 2]
        self.s = road.s
        across = self.left[:, [0, 2]] - self.right[:, [0, 2]]
        self.width = np.linalg.norm(across, axis=1)
        self.out = across / self.width[:, None]
        self.tree = cKDTree(self.centre[:, [0, 2]])

    def where(self, flat):
        _, i = self.tree.query(np.asarray(flat, float))
        side = ((np.asarray(flat, float) - self.centre[i][:, [0, 2]]) * self.out[i]).sum(1)
        return self.s[i], np.where(side > 0, "left", "right"), abs(side) - self.width[i] / 2, i


def walk(solid, seen, path, height, limit):
    count, n = path.shape[:2]
    blank = np.full((count, n), np.nan)
    got = {"yp": blank.copy(), "yv": blank.copy(), "under": blank.copy(), "mp": np.full((count, n), -1), "mv": np.full((count, n), -1), "mu": np.full((count, n), -1)}
    h = height.astype(float).copy()
    alive = np.ones(n, bool)
    reason, at, by = np.zeros(n, int), np.full(n, count - 1), np.full(n, -1)
    fall_at, fall = np.full(n, -1), np.zeros(n)
    empty = np.zeros(n, int)
    past = [h.copy()]
    down = np.array([0.0, -1.0, 0.0])
    for k in range(1, count):
        alive &= k * STEP_M <= limit
        i = np.nonzero(alive)[0]
        if not len(i):
            break
        a, b = path[k - 1, i], path[k, i]
        span = np.linalg.norm(b - a, axis=1)
        way = np.c_[(b - a)[:, 0], np.zeros(len(i)), (b - a)[:, 1]] / np.maximum(span, 1e-9)[:, None]
        stopped = np.zeros(len(i), bool)
        for lift in (0.3, 0.6, 0.9):
            t, m = solid.cast(np.c_[a[:, 0], h[i] + lift, a[:, 1]], way, span + 0.01)
            new = np.isfinite(t) & ~stopped
            reason[i[new]], at[i[new]], by[i[new]] = WALL, k, m[new]
            stopped |= new
        t, m = solid.cast(np.c_[b[:, 0], h[i] + ROOF, b[:, 1]], down, ROOF - 0.35)
        new = np.isfinite(t) & ~stopped
        reason[i[new]], at[i[new]], by[i[new]] = STEP, k, m[new]
        stopped |= new
        alive[i[stopped]] = False
        i, b = i[~stopped], b[~stopped]
        start = np.c_[b[:, 0], h[i] + 1.0, b[:, 1]]
        t, m = solid.cast(start, down)
        yp = h[i] + 1.0 - t
        tv, mv = seen.cast(start, down)
        yv = h[i] + 1.0 - tv
        high = np.isfinite(t) & (yp > h[i] + 0.35)
        reason[i[high]], at[i[high]], by[i[high]] = STEP, k, m[high]
        alive[i[high]] = False
        i, yp, yv, m, mv, t, b = i[~high], yp[~high], yv[~high], m[~high], mv[~high], t[~high], b[~high]
        hit = np.isfinite(t)
        got["yp"][k, i], got["mp"][k, i] = np.where(hit, yp, np.nan), m
        got["yv"][k, i], got["mv"][k, i] = np.where(np.isfinite(yv), yv, np.nan), mv
        tu, mu = solid.cast(np.c_[b[:, 0], yp - 0.002, b[:, 1]][hit], down, 0.3)
        got["under"][k, i[hit]], got["mu"][k, i[hit]] = np.where(np.isfinite(tu), tu + 0.002, np.nan), mu
        empty[i] = np.where(hit, 0, empty[i] + 1)
        gone = empty[i] * STEP_M > 2.0
        reason[i[gone]], at[i[gone]] = VOID, k - empty[i[gone]]
        alive[i[gone]] = False
        drop = hit & (h[i] - yp > 1.5) & (fall_at[i] < 0)
        fall_at[i[drop]], fall[i[drop]] = k, (h[i] - yp)[drop]
        h[i] = np.where(hit, yp, np.where(np.isfinite(yv) & (yv > h[i] - 1.0), yv, h[i]))
        past.append(h.copy())
        if k >= 40:
            steep = alive & (h - past[k - 40] > 1.6)
            reason[steep], at[steep], by[steep] = BANK, k, got["mp"][k, steep]
            alive[steep] = False
    return got, reason, at, by, fall_at, fall, h


def runs(flag):
    edge = np.diff(np.r_[0, flag.astype(int), 0])
    return list(zip(np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0] - 1, strict=True))


def spans(values, gap=4.5):
    v = np.sort(np.asarray(values, float))
    if not len(v):
        return ""
    cut = np.nonzero(np.diff(v) > gap)[0]
    first, last = np.r_[v[0], v[cut + 1]], np.r_[v[cut], v[-1]]
    return " ".join(f"{a:.0f}" if b - a < 1 else f"{a:.0f}-{b:.0f}" for a, b in zip(first, last, strict=True))


def check_surfaces(folder, layouts, meshes, rows, say):
    say("\n== 1 surfaces.ini")
    keys = [r.get("KEY", "") for r in rows]
    for n, r in enumerate(rows):
        lack = [f for f in FIELDS if f not in r]
        odd = []
        if r["section"] != f"SURFACE_{n}":
            odd.append(f"section {r['section']} breaks the numbering")
        if not 0.3 <= float(r.get("FRICTION", 0)) <= 1.05:
            odd.append("friction out of range")
        if r.get("WAV", "").lower() not in SOUNDS:
            odd.append(f"sound {r.get('WAV')} is not a Kunos one")
        if r.get("WAV", "") and float(r.get("WAV_PITCH", 0)) == 0 and r["WAV"].lower() == "kerb.wav":
            odd.append("kerb sound with pitch 0")
        if float(r.get("SIN_HEIGHT", 0)) > 0 and float(r.get("SIN_LENGTH", 0)) <= 0:
            odd.append("SIN_HEIGHT without SIN_LENGTH")
        if r.get("FF_EFFECT", "NULL") not in ("NULL", "0") and float(r.get("VIBRATION_GAIN", 0)) == 0:
            odd.append("FF_EFFECT without VIBRATION_GAIN")
        used = [m for m in meshes if m["key"] == r.get("KEY")]
        text = " ".join(f"{k}={r.get(k, '?')}" for k in FIELDS[1:])
        say(f"  {r.get('KEY'):9s} {text}")
        say(f"            meshes {len(used)}, triangles {sum(len(m['t']) for m in used)}: {', '.join(sorted({family(m['name']) for m in used})[:12])}{' …' if len({family(m['name']) for m in used}) > 12 else ''}")
        for line in [f"missing {lack}"] * bool(lack) + odd:
            say(f"            PROBLEM {line}")
    say(f"  duplicate keys: {[k for k, c in Counter(keys).items() if c > 1] or 'none'}")
    say(f"  keys no mesh uses: {[k for k in keys if not any(m['key'] == k for m in meshes)] or 'none'}")
    say(f"  pit lane surfaces (IS_PITLANE=1): {[r['KEY'] for r in rows if r.get('IS_PITLANE') == '1'] or 'none'}")
    say(f"  digit-named meshes with no key: {sorted({m['name'] for m in meshes if m['key'] == ''}) or 'none'}")
    twice = sorted({family(m["name"]) for m in meshes if m["key"] and any(k != m["key"] and k in m["name"].lstrip("0123456789")[len(m["key"]):] for k in keys)})
    say(f"  physical names that also contain another key: {twice or 'none'}")
    lower = sorted({family(m["name"]) for m in meshes if m["key"] is None and any(m["name"].lstrip("0123456789").upper().startswith(k) and m["name"][:1].isdigit() for k in keys)})
    say(f"  names that match a key only without case: {lower or 'none'}")
    texts = {name: (folder / name / "data" / "surfaces.ini").read_text(encoding="utf-8") for name in layouts}
    say(f"  layouts with the same surfaces.ini: {len(set(texts.values())) == 1} ({', '.join(layouts)})")


def check_sections(course, solid, seen, every, say):
    say("\n== 2 drivable surfaces, 3/4 what stops a car beside the road (cross-sections)")
    pick = np.arange(0, len(course.s), max(1, round(every / float(np.median(np.diff(course.s))))))
    n = len(pick)
    half = course.width[pick] / 2
    count = int(np.ceil((half.max() + FAR) / STEP_M)) + 1
    k = np.arange(count)[:, None, None] * STEP_M
    centre, out = course.centre[pick][:, [0, 2]], course.out[pick]
    path = np.concatenate([centre[None] + out[None] * k, centre[None] - out[None] * k], axis=1)
    got, reason, at, by, fall_at, fall, _ = walk(solid, seen, path, np.tile(course.centre[pick, 1], 2), np.tile(half + FAR, 2))
    s = np.tile(course.s[pick], 2)
    side = np.repeat(["left", "right"], n)
    edge = np.arange(count)[:, None] * STEP_M - np.tile(half, 2)[None]
    near = edge <= NEAR
    yp, yv, mp, mv = got["yp"], got["yv"], got["mp"], got["mv"]
    keyp = np.array([m["key"] for m in solid.meshes] + [""])[mp]
    tested = near & ((mp >= 0) | (mv >= 0))
    say(f"  {n} sections every {every:g} m, both sides, a sample each {STEP_M * 100:.0f} cm to {NEAR:g} m past the edge: {int(tested.sum())} samples")
    on = edge < -0.1
    share = Counter(keyp[on & (mp >= 0)].tolist())
    say(f"  keys under the carriageway: {dict(share)}")
    bad = on & (mp >= 0) & ~np.isin(keyp, ("ROAD", "PATCH", "GRATE", "LEAF"))
    for key in sorted(set(keyp[bad].tolist())):
        w = np.nonzero((bad & (keyp == key)).any(0))[0]
        say(f"    PROBLEM {key} inside the road edges at {len(w)} sections: " + "; ".join(f"{sd} s {spans(s[w][side[w] == sd])}" for sd in ("left", "right") if (side[w] == sd).any()))
    hole = near & (mp < 0) & (np.arange(count)[:, None] < at[None]) & (np.arange(count)[:, None] > 0)
    found = []
    for w in np.nonzero(hole.any(0))[0]:
        for a, b in runs(hole[:, w]):
            found.append((s[w], side[w], edge[a, w], (b - a + 1) * STEP_M, seen.name(int(mv[a, w])), solid.name(int(mp[a - 1, w]))))
    wide = [f for f in found if f[3] > STEP_M + 1e-9]
    say(f"  places with nothing physical below: {len(found)} ({len(found) - len(wide)} are one sample, {len(wide)} wider than {STEP_M * 100:.0f} cm)")
    groups = defaultdict(list)
    for f in found:
        groups[(family(f[4]), family(f[5]), f[1], f[3] > STEP_M + 1e-9)].append(f)
    for (vis, phys, sd, big), rows in sorted(groups.items(), key=lambda g: -len(g[1])):
        say(f"    {'WIDE ' if big else 'seam '}{sd:5s} visible {vis} beside {phys}: {len(rows)} places, {min(r[2] for r in rows):+.2f}…{max(r[2] for r in rows):+.2f} m from the edge, widest {max(r[3] for r in rows):.2f} m, s {spans([r[0] for r in rows])}")
    diff = yv - yp
    both = near & (mp >= 0) & (mv >= 0)
    for label, flag in (("visible above physical by > 3 cm", both & (diff > 0.03)), ("physical above visible by > 3 cm", both & (diff < -0.03))):
        say(f"  {label}: {int(flag.sum())} samples of {int(both.sum())}")
        groups = defaultdict(list)
        for a, w in zip(*np.nonzero(flag), strict=True):
            groups[(family(seen.name(int(mv[a, w]))), family(solid.name(int(mp[a, w]))))].append((s[w], abs(diff[a, w]), edge[a, w]))
        for (vis, phys), rows in sorted(groups.items(), key=lambda g: -len(g[1]))[:25]:
            r = np.array(rows)
            say(f"    {len(rows):6d}  visible {vis} / physical {phys}: median {np.median(r[:, 1]) * 100:.0f} cm, most {r[:, 1].max() * 100:.0f} cm, {r[:, 2].min():+.1f}…{r[:, 2].max():+.1f} m from the edge, s {spans(np.unique(r[:, 0]))[:160]}")
    under, mu = got["under"], got["mu"]
    keyu = np.array([m["key"] for m in solid.meshes] + [""])[mu]
    twin = near & (mu >= 0) & (under > 0.003) & (under <= 0.10) & (keyp != "WALL") & (keyu != "WALL")
    say(f"  two drivable physical layers 0.3–10 cm apart: {int(twin.sum())} samples (about {twin.sum() * STEP_M * every:.0f} m²)")
    groups = defaultdict(list)
    for a, w in zip(*np.nonzero(twin), strict=True):
        groups[(family(solid.name(int(mp[a, w]))), family(solid.name(int(mu[a, w]))))].append((s[w], under[a, w], edge[a, w]))
    for (top, low), rows in sorted(groups.items(), key=lambda g: -len(g[1]))[:20]:
        r = np.array(rows)
        say(f"    {len(rows):6d}  {top} over {low}: median {np.median(r[:, 1]) * 100:.1f} cm, {r[:, 2].min():+.1f}…{r[:, 2].max():+.1f} m from the edge, s {spans(np.unique(r[:, 0]))[:160]}")
    lid = near & (keyp == "WALL")
    say(f"  WALL-key faces a wheel can stand on (no surface of its own): {int(lid.sum())} samples")
    tops = Counter(family(solid.name(int(m))) for m in mp[lid])
    for name, c in tops.most_common(15):
        w = np.nonzero((lid & (np.vectorize(lambda m: family(solid.name(int(m))))(mp) == name)).any(0))[0] if c else []
        e = edge[lid & np.isin(mp, [i for i, m in enumerate(solid.meshes) if family(m["name"]) == name])]
        say(f"    {c:6d}  {name}: {e.min():+.2f}…{e.max():+.2f} m from the edge, s {spans(np.unique(s[w]))[:140]}")
    say("\n  what ends each cross-section within 15 m of the edge (metres of course per side):")
    final = np.array([REASON[r] if r not in (WALL, STEP) else ("bank" if solid.meshes[b]["key"] != "WALL" else family(solid.name(int(b)))) for r, b in zip(reason, by, strict=True)])
    reach = np.array([edge[a, w] for w, a in enumerate(at)])
    free = (reason == OPEN) | (reach > REACH)
    kind = np.where(free, "open", final)
    for sd in ("left", "right"):
        c = Counter(kind[side == sd].tolist())
        say(f"    {sd}: " + ", ".join(f"{name} {v * every:.0f}" for name, v in c.most_common()))
    hard = ~free & np.isin(reason, (WALL, STEP)) & np.array([solid.meshes[b]["key"] == "WALL" for b in by])
    say(f"    wall distance from the edge: median {np.median(reach[hard]):.2f} m, 5% {np.percentile(reach[hard], 5):.2f}, 95% {np.percentile(reach[hard], 95):.2f}, inside the road at {int((reach[hard] < -0.05).sum())} sections")
    inner = hard & (reach < -0.05)
    for name in sorted(set(kind[inner].tolist())):
        w = inner & (kind == name)
        say(f"      PROBLEM {name} stands {-reach[w].min():.2f} m inside the road edge: " + "; ".join(f"{sd} s {spans(s[w & (side == sd)])}" for sd in ("left", "right") if (w & (side == sd)).any()))
    mark = np.minimum(np.round((np.tile(half, 2) + REACH) / STEP_M).astype(int), count - 1)
    level = np.array([next((v for v in yp[: mark[w] + 1, w][::-1] if np.isfinite(v)), np.nan) for w in range(len(mark))])
    lower = np.tile(course.centre[pick, 1], 2) - level
    soon = (fall_at >= 0) & (np.array([edge[max(a, 0), w] for w, a in enumerate(fall_at)]) <= REACH)
    say(f"\n  sections where no wall and no bank stops the car within 15 m of the edge, and what happens by {FAR:g} m:")
    for sd in ("left", "right"):
        w = np.nonzero(free & (side == sd))[0]
        cut = np.nonzero(np.diff(s[w]) > every * 2.5)[0]
        for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(w) - 1], strict=True):
            part = w[a : b + 1]
            ended = ", ".join(f"{name} {c}" for name, c in Counter(final[part].tolist()).most_common(3))
            gone = part[reason[part] == VOID]
            extra = f"; LEAVES THE WORLD {np.median(reach[gone]):.0f} m from the edge ({len(gone)} sections)" if len(gone) else ""
            say(f"    open  {sd:5s} s {s[part[0]]:.0f}–{s[part[-1]]:.0f}: at 15 m the ground is {np.nanmedian(lower[part]):+.1f} m below the road ({np.nanmax(lower[part]):+.1f} at most); then {ended} at {np.median(reach[part]):.0f} m{extra}")
    say("\n  sections where the car drops more than 1.5 m at once within 15 m of the edge (wall top, bank, brook):")
    for sd in ("left", "right"):
        w = np.nonzero(soon & (side == sd))[0]
        cut = np.nonzero(np.diff(s[w]) > every * 2.5)[0]
        for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(w) - 1], strict=True):
            part = w[a : b + 1]
            say(f"    falls {sd:5s} s {s[part[0]]:.0f}–{s[part[-1]]:.0f}: {np.median(fall[part]):.1f} m ({fall[part].max():.1f} at most) at {np.median(edge[fall_at[part], part]):.1f} m from the edge, off {Counter(family(solid.name(int(mp[fall_at[x] - 1, x]))) for x in part).most_common(1)[0][0]}")
    return pick


def lanes(course, solid, seen, path, say):
    say("\n== 4 side lanes and the two ends of the course (walk along the centre line)")
    jobs = []
    for row in sideroad.load(path):
        line = sideroad.middle(row)
        flat = np.c_[line[:, 0] - ORIGIN[0], -(line[:, 1] - ORIGIN[1])]
        d, _ = course.tree.query(flat[[0, -1]])
        flat = flat if d[0] <= d[1] else flat[::-1]
        _, i = course.tree.query(flat[0])
        lead = course.centre[i - 20 : i, [0, 2]] if i >= len(course.s) - 3 else course.centre[i : i + 1, [0, 2]]
        jobs.append((row["name"], np.concatenate([lead, flat])))
    for name, k, sign in (("course start (Yamanashi side)", 0, -1), ("course end", len(course.s) - 1, 1)):
        way = sign * (course.centre[min(k + 1, len(course.s) - 1), [0, 2]] - course.centre[max(k - 1, 0), [0, 2]])
        way /= np.linalg.norm(way)
        for shift in (-1.5, 0.0, 1.5):
            start = course.centre[k, [0, 2]] + course.out[k] * shift - way * 10.0
            jobs.append((f"{name} {shift:+.1f} m, from 10 m inside", start[None] + way[None] * np.arange(0, 70, 1.0)[:, None]))
    for name, line in jobs:
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = np.arange(0, along[-1], STEP_M)
        path = np.c_[np.interp(t, along, line[:, 0]), np.interp(t, along, line[:, 1])][:, None]
        _, i = course.tree.query(path[0])
        top = course.centre[i, 1] + 3.0
        d, _ = solid.cast(np.c_[path[0, :, 0], top, path[0, :, 1]], [0.0, -1.0, 0.0])
        if not np.isfinite(d[0]):
            say(f"  {name}: no physical ground at its start")
            continue
        got, reason, at, by, fall_at, fall, _ = walk(solid, seen, path, top - d, np.array([along[-1]]))
        keys = Counter(solid.meshes[m]["key"] for m in got["mp"][: at[0] + 1, 0] if m >= 0)
        spot = course.where(path[at[0]])
        say(f"  {name}: {REASON[reason[0]]} after {at[0] * STEP_M:.1f} m of {along[-1]:.0f} m by {family(solid.name(int(by[0])))} (near s {spot[0][0]:.0f}, {spot[2][0]:.1f} m from the road edge); under the wheels {dict(keys)}" + (f"; falls {fall[0]:.1f} m at {fall_at[0] * STEP_M:.1f} m" if fall_at[0] >= 0 else ""))


def through(course, solid, seen, say, chunk=20.0):
    say("\n== 2 nothing stands on the carriageway (walkers along the centre line and 0.9 m inside each edge)")
    flat = course.centre[:, [0, 2]]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat, axis=0), axis=1))]
    t = np.arange(0, chunk + 1.0, STEP_M)
    starts = np.arange(0, along[-1] - chunk - 1.0, chunk)
    found = 0
    for name, part in (("centre", 0.0), ("left", 1.0), ("right", -1.0)):
        line = flat + course.out * (part * (course.width / 2 - 0.9))[:, None]
        at = starts[None] + t[:, None]
        path = np.stack([np.interp(at, along, line[:, 0]), np.interp(at, along, line[:, 1])], -1)
        top = np.interp(starts, along, course.centre[:, 1]) + 3.0
        d, _ = solid.cast(np.c_[path[0, :, 0], top, path[0, :, 1]], [0.0, -1.0, 0.0])
        _, reason, stop, by, _, _, _ = walk(solid, seen, path, top - np.nan_to_num(d, nan=3.0), np.full(len(starts), chunk + 1.0))
        for k in np.nonzero(reason != OPEN)[0]:
            found += 1
            where = np.interp(starts[k] + stop[k] * STEP_M, along, course.s)
            say(f"    PROBLEM {name} line stopped at s {where:.1f}: {REASON[reason[k]]} by {solid.name(int(by[k])) if by[k] >= 0 else '-'}")
    say(f"  stops on the carriageway: {found}")


def lots(course, solid, seen, say):
    say("\n== 2/4 lots, pull-offs and lane surfaces: what is around their rim")
    picked = [m for m in solid.meshes if m["key"] not in ("WALL", "GROUND") and re.search("LOT|SIDE", m["name"])]
    for name in sorted({family(m["name"]) for m in picked}):
        group = [m for m in picked if family(m["name"]) == name]
        p = np.concatenate([m["p"] for m in group])
        base = np.cumsum([0] + [len(m["p"]) for m in group[:-1]])
        t = np.concatenate([m["t"] + b for m, b in zip(group, base, strict=True)])
        _, weld = np.unique(np.round(p * 500).astype(np.int64), axis=0, return_inverse=True)
        t = weld.ravel()[t]
        first = np.zeros((weld.max() + 1, 3))
        first[weld.ravel()] = p
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        third = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        code = e[:, 0] * (len(first) + 1) + e[:, 1]
        _, index, counts = np.unique(code, return_index=True, return_counts=True)
        rim = index[counts == 1]
        a, b, c = first[e[rim, 0]], first[e[rim, 1]], first[third[rim]]
        mid = (a + b) / 2
        along = (b - a)[:, [0, 2]]
        size = np.linalg.norm(along, axis=1)
        keep = size > 0.05
        mid, c, along, size = mid[keep], c[keep], along[keep], size[keep]
        out = np.c_[along[:, 1], -along[:, 0]] / size[:, None]
        out *= np.where(((c - mid)[:, [0, 2]] * out).sum(1) > 0, -1, 1)[:, None]
        order = np.argsort(np.round(mid[:, 0] / 1.0) * 1e4 + np.round(mid[:, 2] / 1.0))
        chosen = order[np.r_[True, np.diff(np.round(mid[order, 0]) * 1e4 + np.round(mid[order, 2])) != 0]]
        mid, out = mid[chosen], out[chosen]
        k = np.arange(int(FAR / STEP_M) + 4)[:, None, None] * STEP_M - 0.15
        path = mid[None][:, :, [0, 2]] + out[None] * k
        d, _ = solid.cast(np.c_[path[0, :, 0], mid[:, 1] + 1.0, path[0, :, 1]], [0.0, -1.0, 0.0])
        ok = np.isfinite(d)
        _, reason, at, by, fall_at, fall, _ = walk(solid, seen, path[:, ok], (mid[:, 1] + 1.0 - d)[ok], np.full(int(ok.sum()), FAR))
        reason = np.where((reason != VOID) & (at * STEP_M > REACH), OPEN, reason)
        kind = np.array([REASON[r] if r not in (WALL, STEP) else ("bank" if solid.meshes[b]["key"] != "WALL" else family(solid.name(int(b)))) for r, b in zip(reason, by, strict=True)])
        s, side, edge, _ = course.where(mid[ok][:, [0, 2]])
        area = 0.5 * np.linalg.norm(np.cross(first[t[:, 1]] - first[t[:, 0]], first[t[:, 2]] - first[t[:, 0]]), axis=1).sum()
        say(f"  {name}: {area:.0f} m², s {spans(np.round(s), 12)}; rim walkers {len(kind)}: " + ", ".join(f"{a} {b}" for a, b in Counter(kind.tolist()).most_common(8)))
        for label, flag in (("open", reason == OPEN), ("void", reason == VOID), ("falls", (fall_at >= 0) & (fall_at * STEP_M <= REACH) & (reason != VOID))):
            for sd in ("left", "right"):
                w = flag & (side == sd)
                if w.any():
                    extra = f", fall {np.median(fall[w]):.1f} m ({fall[w].max():.1f} at most)" if label == "falls" else (f", the world ends {np.median(at[w]) * STEP_M:.0f} m out" if label == "void" else "")
                    say(f"    {label:5s} {sd:5s} {int(w.sum())} rim points, {edge[w].min():.1f}…{edge[w].max():.1f} m from the road edge{extra}, s {spans(np.round(s[w]))[:200]}")


def flood(course, solid, path, say, keep=None):
    say(f"\n== 4 where the centre of a car can get to (flood over a {CELL:g} m grid from the road, {CAP:g} m from the centre line at most)")
    say(f"  rules: no wall or rise across a step at 0.3, 0.6 and 0.9 m, nothing physical between {CLIMB + 0.05:g} and {ROOF:g} m above the ground every 5 cm of the way, a step up of {CLIMB:g} m per cell at most, no climb steeper than {np.degrees(np.arctan(STEEP / CELL)):.0f}° for more than {RISE:g} m of height, no driving across a side slope steeper than that except downhill, any drop, {CLEAR:g} m clear of walls to each side")
    flat = course.centre[:, [0, 2]]
    low = flat.min(0) - CAP - 5
    shape = tuple(np.ceil((flat.max(0) + CAP + 5 - low) / CELL).astype(int))
    fine = np.linspace(0, len(flat) - 1, len(flat) * 8)
    dense = np.c_[np.interp(fine, np.arange(len(flat)), flat[:, 0]), np.interp(fine, np.arange(len(flat)), flat[:, 1])]
    at = ((dense - low) / CELL).astype(int)
    which = np.zeros(shape, np.int32)
    line = np.zeros(shape, bool)
    which[at[:, 0], at[:, 1]] = np.round(fine).astype(int)
    line[at[:, 0], at[:, 1]] = True
    far, (a, b) = distance_transform_edt(~line, return_indices=True)
    near = which[a, b]
    del a, b
    allowed = far * CELL <= CAP
    height = np.full(shape, np.nan, np.float32)
    seed = (np.interp(fine, np.arange(len(flat)), course.s) > SEEDS[0]) & (np.interp(fine, np.arange(len(flat)), course.s) < SEEDS[1])
    height[at[seed, 0], at[seed, 1]] = np.interp(fine, np.arange(len(flat)), course.centre[:, 1])[seed]
    climbed = np.zeros(shape, np.float32)
    front = np.argwhere(~np.isnan(height))
    hole = np.zeros(shape, bool)
    wall = np.array([m["key"] == "WALL" for m in solid.meshes] + [False])
    down = np.array([0.0, -1.0, 0.0])

    def middle(cells):
        return low + (cells + 0.5) * CELL

    while len(front):
        fresh = []
        for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            to = front + step
            ok = allowed[to[:, 0], to[:, 1]] & np.isnan(height[to[:, 0], to[:, 1]])
            f, to = front[ok], to[ok]
            if not len(f):
                continue
            h = height[f[:, 0], f[:, 1]].astype(float)
            o = middle(f)
            way = np.array([step[0], 0.0, step[1]])
            shut = np.zeros(len(f), bool)
            for lift in (0.3, 0.6, 0.9):
                t, _ = solid.cast(np.c_[o[:, 0], h + lift, o[:, 1]], way, CELL)
                shut |= np.isfinite(t)
            for part in (0.2, 0.4, 0.6, 0.8, 1.0):
                t, _ = solid.cast(np.c_[o[:, 0] + step[0] * CELL * part, h + ROOF, o[:, 1] + step[1] * CELL * part], down, ROOF - CLIMB - 0.05)
                shut |= np.isfinite(t)
            f, to, h = f[~shut], to[~shut], h[~shut]
            gained = climbed[f[:, 0], f[:, 1]]
            p = middle(to)
            t, _ = solid.cast(np.c_[p[:, 0], h + 1.0, p[:, 1]], down)
            none = ~np.isfinite(t)
            above, _ = solid.cast(np.c_[p[none, 0], h[none] + FAR, p[none, 1]], down)
            bank = np.zeros(len(f), bool)
            bank[np.nonzero(none)[0][np.isfinite(above)]] = True
            none &= ~bank
            hole[f[none, 0], f[none, 1]] = True
            y = h + 1.0 - t
            gained = np.where(y - h > STEEP, gained + (y - h), 0.0)
            go = ~none & ~bank & (y <= h + CLIMB) & (gained <= RISE)
            beside = []
            for sign in (1.0, -1.0):
                t, m = solid.cast(np.c_[p[:, 0], np.where(go, y, h) + 0.4, p[:, 1]], sign * np.array([step[1], 0.0, step[0]]), CLEAR)
                go &= ~(np.isfinite(t) & wall[m])
                t, _ = solid.cast(np.c_[p[:, 0] + sign * step[1] * CELL, np.where(go, y, h) + 1.0, p[:, 1] + sign * step[0] * CELL], down, 3.0)
                beside.append(1.0 - t)
            with np.errstate(invalid="ignore"):
                tilt = np.abs(np.nan_to_num(beside[0] - beside[1], posinf=0.0, neginf=0.0)) / (2 * CELL)
            go &= (y - h < -0.05) | (tilt <= STEEP / CELL)
            height[to[go, 0], to[go, 1]] = y[go]
            climbed[to[go, 0], to[go, 1]] = gained[go]
            fresh.append(to[go])
        front = np.concatenate(fresh) if fresh else np.zeros((0, 2), int)
    got = np.argwhere(~np.isnan(height))
    p = middle(got)
    i = near[got[:, 0], got[:, 1]]
    side = ((p - flat[i]) * course.out[i]).sum(1)
    edge = abs(side) - course.width[i] / 2
    ahead = np.gradient(flat, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    along = ((p - flat[i]) * ahead[i]).sum(1)
    say(f"  reachable {len(got) * CELL**2:.0f} m², of which {int((edge > 0).sum()) * CELL**2:.0f} m² off the carriageway and {int((edge > REACH).sum()) * CELL**2:.0f} m² more than {REACH:g} m from the edge")
    on = ~np.isnan(height[at[:, 0], at[:, 1]])
    along_s = np.interp(fine, np.arange(len(flat)), course.s)
    say(f"  flood started on the centre line between s {SEEDS[0]:g} and {SEEDS[1]:g}; centre line reached from s {along_s[on].min():.0f} to {along_s[on].max():.0f} (the course is {course.s[0]:.0f}…{course.s[-1]:.0f}); not reached: s {spans(np.round(along_s[~on]), 1.5) or 'none'}")
    for name, flag in (("before the start (Yamanashi side)", (i == 0) & (along < -0.5)), ("past the end", (i == len(flat) - 1) & (along > 0.5))):
        say(f"  {name}: {int(flag.sum()) * CELL**2:.0f} m² reachable" + (f", as far as {abs(along[flag]).max():.0f} m beyond" if flag.any() else ""))
    bins = np.floor(course.s[i] / 10).astype(int)
    for label, left in (("left", side > 0), ("right", side <= 0)):
        top = defaultdict(float)
        for k, e in zip(bins[left], edge[left], strict=True):
            top[k] = max(top[k], e)
        keys = np.array(sorted(k for k, e in top.items() if e > REACH))
        if not len(keys):
            continue
        cut = np.nonzero(np.diff(keys) > 1)[0]
        say(f"  {label}: stretches where the car gets more than {REACH:g} m from the road edge (s, farthest):")
        say("    " + "; ".join(f"{keys[a] * 10}–{keys[b] * 10 + 10} {max(top[k] for k in keys[a : b + 1]):.0f} m" for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(keys) - 1], strict=True)))
    out = hole[got[:, 0], got[:, 1]]
    say(f"  cells next to nothing physical (the car drops out of the world): {int(out.sum())}, about {int(out.sum()) * CELL:.0f} m of rim; {np.percentile(edge[out], 5) if out.any() else 0:.0f}–{np.percentile(edge[out], 95) if out.any() else 0:.0f} m from the road edge for most")
    for label, left in (("left", side > 0), ("right", side <= 0)):
        w = out & left
        if not w.any():
            continue
        keys = np.unique(bins[w])
        say(f"    {label}: world edge reachable beside s {spans(keys * 10, 15)}")
        close = np.unique(bins[w & (edge < 30)])
        cut = np.nonzero(np.diff(close) > 1)[0]
        for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(close) - 1], strict=True) if len(close) else ():
            part = w & (bins >= close[a]) & (bins <= close[b]) & (edge < 30)
            say(f"    WORLD EDGE CLOSE {label:5s} s {close[a] * 10}–{close[b] * 10 + 10}: {edge[part].min():.0f} m from the road edge, {int(part.sum()) * CELL:.0f} m of rim")
    rim = far[got[:, 0], got[:, 1]] * CELL > CAP - 2 * CELL
    say(f"  cells at the {CAP:g} m limit of this search (open ground goes on): {int(rim.sum())}, s {spans(np.unique(bins[rim]) * 10, 15)}")
    for row in sideroad.load(path):
        mid = sideroad.middle(row)
        lane = np.c_[mid[:, 0] - ORIGIN[0], -(mid[:, 1] - ORIGIN[1])]
        d, _ = course.tree.query(lane[[0, -1]])
        lane = lane if d[0] <= d[1] else lane[::-1]
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lane, axis=0), axis=1))]
        cells = ((lane - low) / CELL).astype(int)
        inside = (cells >= 0).all(1) & (cells < shape).all(1)
        hit = np.zeros(len(lane), bool)
        for dx in (-2, -1, 0, 1, 2):
            for dz in (-2, -1, 0, 1, 2):
                c = np.clip(cells + (dx, dz), 0, np.array(shape) - 1)
                hit |= inside & ~np.isnan(height[c[:, 0], c[:, 1]])
        gap = np.nonzero(~hit)[0]
        if keep:
            np.savez_compressed(keep, height=height, low=low, cell=CELL)
        say(f"  lane {row['name']}: {run[-1]:.0f} m long, reachable along {run[hit].max() if hit.any() else 0:.0f} m" + (f", first blocked at {run[gap[0]]:.0f} m" if len(gap) else ", all of it") + ("" if allowed[np.clip(cells[-1][0], 0, shape[0] - 1), np.clip(cells[-1][1], 0, shape[1] - 1)] else " (its far end is outside the search)"))


def pieces(mesh):
    p, t = mesh["p"], mesh["t"]
    _, weld = np.unique(np.round(p * 1000).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    v = weld[t]
    n = weld.max() + 1
    graph = coo_matrix((np.ones(len(v) * 2), (np.r_[v[:, 0], v[:, 1]], np.r_[v[:, 1], v[:, 2]])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    return label[v[:, 0]]


def check_objects(course, solid, meshes, say):
    say("\n== 3 visible things without a collider (taller than 0.4 m, within 4 m of a drivable surface)")
    floor = np.concatenate([m["p"] for m in solid.meshes if m["key"] not in ("WALL", "GROUND")])
    floor = floor[:: max(1, len(floor) // 600000)]
    tree = cKDTree(floor[:, [0, 2]])
    grid = np.array([[0.34, 0.33], [0.1, 0.1], [0.8, 0.1], [0.1, 0.8], [0.45, 0.45], [0.1, 0.45], [0.45, 0.1], [0.25, 0.6], [0.6, 0.25]])
    weights = np.c_[1 - grid.sum(1), grid]
    rows = []
    for m in meshes:
        if m["key"] is not None or not m["shown"] or m["soft"]:
            continue
        label = pieces(m)
        corners = m["p"][m["t"]]
        order = np.argsort(label, kind="stable")
        cut = np.nonzero(np.diff(label[order]))[0] + 1
        for part in np.split(order, cut):
            c = corners[part]
            lo, hi = c.reshape(-1, 3).min(0), c.reshape(-1, 3).max(0)
            mid = (lo + hi) / 2
            d, j = tree.query(mid[[0, 2]])
            if d > 4.0 + np.hypot(*(hi - lo)[[0, 2]]) / 2:
                continue
            level = floor[j, 1]
            if hi[1] - level < 0.4 or lo[1] - level > 1.3:
                continue
            spots = np.einsum("kj,tjc->tkc", weights, c[:: max(1, len(c) // 60)]).reshape(-1, 3)
            spots = spots[(spots[:, 1] > level + 0.15) & (spots[:, 1] < level + 1.3)]
            if not len(spots):
                continue
            d, j = tree.query(spots[:, [0, 2]])
            keep = d <= 4.0
            if keep.any():
                rows.append((m["name"], mid, hi - lo, spots[keep][:40], hi[1] - level))
    name, spot = [], []
    for k, row in enumerate(rows):
        name += [k] * len(row[3])
        spot.append(row[3])
    owner, spot = np.array(name), np.concatenate(spot)
    d, j = tree.query(spot[:, [0, 2]])
    _, i = course.tree.query(spot[:, [0, 2]])
    toward = course.centre[i][:, [0, 2]] - spot[:, [0, 2]]
    toward /= np.maximum(np.linalg.norm(toward, axis=1), 1e-6)[:, None]
    start = np.where((d >= 1.0)[:, None], floor[j][:, [0, 2]], spot[:, [0, 2]] + toward)
    way = spot[:, [0, 2]] - start
    far = np.linalg.norm(way, axis=1)
    way /= np.maximum(far, 1e-6)[:, None]
    t, by = solid.cast(np.c_[start[:, 0], spot[:, 1], start[:, 1]], np.c_[way[:, 0], np.zeros(len(way)), way[:, 1]], far + 0.35)
    hit = np.isfinite(t)
    wall = hit & np.array([solid.meshes[b]["key"] == "WALL" for b in by])
    own = wall & (far - t < 0.5)
    state = np.where(own, 0, np.where(wall, 1, np.where(hit, 2, 3)))
    summary, bare = defaultdict(Counter), []
    for k, row in enumerate(rows):
        mine = state[owner == k]
        share = np.bincount(mine, minlength=4) / len(mine)
        verdict = "none" if share[3] > 0.5 else ("own" if share[0] >= 0.5 else ("behind wall" if share[1] + share[0] >= 0.5 else "behind ground"))
        summary[family(row[0])][verdict] += 1
        if verdict == "none":
            mine = spot[owner == k][state[owner == k] == 3]
            bare.append((row, mine[np.argmin(d[owner == k][state[owner == k] == 3])]))
    say(f"  {len(rows)} pieces tested; per visible mesh: own collider / shielded by another wall / behind rising ground / NONE")
    for fam, c in sorted(summary.items(), key=lambda g: (-g[1]["none"], g[0])):
        say(f"    {fam:28s} own {c['own']:4d}  wall {c['behind wall']:4d}  ground {c['behind ground']:4d}  NONE {c['none']:4d}")
    say("  pieces with NO collider between them and the road (clustered, nearest first):")
    listed = defaultdict(list)
    for row, near in bare:
        s, side, edge, _ = course.where(near[None, [0, 2]])
        listed[(family(row[0]), round(float(s[0]) / 5), str(side[0]))].append((float(s[0]), float(edge[0]), row[2], row[4]))
    for (fam, _, side), group in sorted(listed.items(), key=lambda g: min(x[1] for x in g[1])):
        g = np.array([(x[0], x[1], max(x[2][0], x[2][2]), x[3]) for x in group])
        say(f"    {fam:28s} s {g[:, 0].mean():7.1f} {side:5s} {g[:, 1].min():+5.2f} m from the edge, {len(group)} pieces, widest {g[:, 2].max():.2f} m, top {g[:, 3].max():.2f} m above the road")


def check_cost(course, meshes, say):
    say("\n== 5 cost of the physical meshes")
    solid = [m for m in meshes if m["key"]]
    total = sum(len(m["t"]) for m in solid)
    say(f"  physical triangles {total} in {len(solid)} meshes; all triangles in the track {sum(len(m['t']) for m in meshes)}")
    per = Counter()
    for m in solid:
        per[m["key"]] += len(m["t"])
    say("  per key: " + ", ".join(f"{k} {v}" for k, v in per.most_common()))
    groups = defaultdict(list)
    for m in solid:
        groups[family(m["name"])].append(m)
    table = []
    for name, group in groups.items():
        area = small = count = away = side = 0
        thin = 0
        rim = 0.0
        for m in group:
            c = m["p"][m["t"]]
            normal = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
            size = np.linalg.norm(normal, axis=1) / 2
            area += size.sum()
            small += int((size < 1e-8).sum())
            count += len(c)
            if m["key"] == "WALL":
                mid = c.mean(1)
                d, i = course.tree.query(mid[:, [0, 2]])
                upright = (abs(normal[:, 1]) < size) & (d < course.width[i] / 2 + 6) & (size > 1e-8)
                face = ((course.centre[i][:, [0, 2]] - mid[:, [0, 2]]) * normal[:, [0, 2]]).sum(1)
                away += size[upright & (face < 0)].sum()
                side += size[upright].sum()
                _, weld = np.unique(np.round(m["p"] * 1000).astype(np.int64), axis=0, return_inverse=True)
                v = weld.ravel()[m["t"]]
                e = np.sort(np.concatenate([v[:, [0, 1]], v[:, [1, 2]], v[:, [2, 0]]]), axis=1)
                _, counts = np.unique(e[:, 0] * (weld.max() + 2) + e[:, 1], return_counts=True)
                rim += (counts == 1).sum() / max(len(counts), 1) * len(c)
                label = pieces(m)
                order = np.argsort(label, kind="stable")
                for part in np.split(order, np.nonzero(np.diff(label[order]))[0] + 1):
                    q = c[part].reshape(-1, 3)
                    span = q.max(0) - q.min(0)
                    near = d[part].min() < course.width[i[part[0]]] / 2 + 4
                    if near and span[1] > 0.3 and np.hypot(span[0], span[2]) < 0.07:
                        thin += 1
        table.append((count, name, area, small, away / side if side else np.nan, rim / count, thin, group[0]["shown"], group[0]["key"]))
    say("  largest physical meshes: triangles, m², triangles per m², shown, open-edge share, share of upright faces turned away from the road, pieces thinner than 7 cm near the road, degenerate")
    for count, name, area, small, away, rim, thin, shown, key in sorted(table, reverse=True)[:40]:
        say(f"    {count:8d} {name:24s} {area:9.0f} m² {count / max(area, 1e-9):8.1f}/m² shown={int(shown)} open={rim:4.2f} away={away:4.2f} thin={thin:4d} degenerate={small}")
    say(f"  degenerate triangles in all physical meshes: {sum(r[3] for r in table)}")
    say("  dense small-feature colliders (> 60 triangles per m², > 400 triangles): " + ", ".join(f"{r[1]} {r[0]}" for r in sorted(table, reverse=True) if r[0] / max(r[2], 1e-9) > 60 and r[0] > 400))
    say("  thin upright pieces (< 7 cm across, > 0.3 m tall, within 4 m of the road): " + ", ".join(f"{r[1]} {r[6]}" for r in sorted(table, key=lambda r: -r[6]) if r[6]))


def check_nodes(folder, layouts, keys, course, say):
    say("\n== 6 timing and pit objects")
    for name in layouts:
        meshes, nodes = load(folder, name, keys)
        solid = Scene([m for m in meshes if m["key"]])
        names = [n.name for n in nodes]
        need = ["AC_START_0", "AC_PIT_0", "AC_HOTLAP_START_0", "AC_AB_START_L", "AC_AB_START_R", "AC_AB_FINISH_L", "AC_AB_FINISH_R"]
        say(f"  {name}: {len(names)} nodes; missing {[n for n in need if n not in names] or 'none'}; AC_TIME nodes {sum(n.startswith('AC_TIME') for n in names)}; starts {sum(n.startswith('AC_START') for n in names)}, pits {sum(n.startswith('AC_PIT') for n in names)}")
        for node in nodes:
            p, ahead = node.matrix[3, :3].astype(float), node.matrix[2, :3].astype(float)
            t, by = solid.cast((p + [0, 0.5, 0])[None], [0.0, -1.0, 0.0])
            s, side, edge, i = course.where(p[None, [0, 2]])
            along = course.centre[min(i[0] + 2, len(course.s) - 1)] - course.centre[max(i[0] - 2, 0)]
            turn = np.degrees(np.arccos(np.clip(ahead[[0, 2]] @ along[[0, 2]] / np.linalg.norm(ahead[[0, 2]]) / np.linalg.norm(along[[0, 2]]), -1, 1)))
            above = t[0] - 0.5
            flag = "" if np.isfinite(above) and solid.meshes[by[0]]["key"] != "WALL" and -0.05 < above < 1.0 else "  PROBLEM"
            say(f"    {node.name:18s} s {s[0]:7.1f} {side[0]:5s} {edge[0]:+6.2f} m from the edge, {above:+.2f} m above {solid.name(int(by[0]))} [{solid.meshes[by[0]]['key'] if by[0] >= 0 else '-'}], heading {turn:5.1f}° from downhill{flag}")
        pairs = [("AC_AB_START_L", "AC_AB_START_R"), ("AC_AB_FINISH_L", "AC_AB_FINISH_R")]
        spot = {n.name: n.matrix[3, :3].astype(float) for n in nodes}
        for a, b in pairs:
            if a in spot and b in spot:
                _, _, _, i = course.where(((spot[a] + spot[b]) / 2)[None, [0, 2]])
                say(f"    {a[:-2]} gate is {np.linalg.norm(spot[a] - spot[b]):.2f} m wide, the road there {course.width[i[0]]:.2f} m")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("track", nargs="?", default=str(ROOT / "build" / "ko_wada_pass"))
    parser.add_argument("--road", default=str(ROOT / "cache" / "road.pkl"))
    parser.add_argument("--sideroads", default=str(ROOT / "data" / "sideroads.csv"))
    parser.add_argument("--every", type=float, default=2.0)
    parser.add_argument("--out")
    parser.add_argument("--grid")
    args = parser.parse_args()
    folder = Path(args.track)
    layouts = sorted(p.stem.removeprefix("models_") for p in folder.glob("models_*.ini"))
    lines = []

    def say(text):
        print(text, flush=True)
        lines.append(text)

    rows = surfaces(folder / layouts[0] / "data" / "surfaces.ini")
    keys = [*(r["KEY"] for r in rows), "WALL"]
    meshes, _ = load(folder, layouts[0], keys)
    course = Course(args.road)
    say(f"{folder} layouts {layouts}; s {course.s[0]:.1f}…{course.s[-1]:.1f}")
    check_surfaces(folder, layouts, meshes, rows, say)
    solid = Scene([m for m in meshes if m["key"]])
    seen = Scene([m for m in meshes if m["shown"] and not m["soft"] and not m["name"].startswith("TREE_")])
    check_sections(course, solid, seen, args.every, say)
    through(course, solid, seen, say)
    lots(course, solid, seen, say)
    lanes(course, solid, seen, args.sideroads, say)
    flood(course, solid, args.sideroads, say, args.grid)
    check_objects(course, solid, meshes, say)
    check_cost(course, meshes, say)
    check_nodes(folder, layouts, keys, course, say)
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
