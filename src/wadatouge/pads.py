import numpy as np

from . import roadworks, sideroad, street, summit, village
from .mesh import inside_polygon
from .roadside import outward

STOREY = 2.4
SKIRT = 0.9


def row_house(road, row, dem):
    gap, wide, deep, high = street.numbers(row, 1.5, 8.0, 5.0, 3.0)
    i = int(np.argmin(abs(road.s - row["start"])))
    edge, out, _ = outward(road, row["side"])
    centre, along = edge[i] + out[i] * (gap + deep / 2), np.array([-out[i, 1], out[i, 0]])
    shape = np.array([centre + along * a * wide / 2 + out[i] * b * deep / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    low, top = shape.min(0), shape.max(0)
    grid = np.stack(np.meshgrid(np.arange(low[0], top[0], 0.25), np.arange(low[1], top[1], 0.25)), -1).reshape(-1, 2)
    grid = np.vstack([shape, grid[inside_polygon(grid, shape)]])
    ground = dem.sample(*grid.T)
    level = float(np.nanquantile(ground[np.isfinite(ground)], 0.25))
    eave = max(float(road.heights[i].mean()) + high, level + STOREY)
    return {"name": f"house {row['start']:.0f} {row['side']}", "polygon": shape, "z": level, "base": level - SKIRT, "eave": eave, "walled": True, "fill": level - float(np.nanmin(ground))}


def prints(road, rows, dem, land=None):
    ground = village.Ground(road, land or dem)
    out = []
    for name, house in [*village.HOUSES.items(), *roadworks.houses(road).items()]:
        level, base = village.floor(ground, house)
        shape = village.world(village.outline(house))
        rim = np.vstack([np.linspace(shape[k], shape[(k + 1) % 4], 9)[:-1] for k in range(4)])
        out.append({"name": name, "polygon": shape, "z": level, "base": level + base, "walled": house["walls"] is not None or bool(house.get("pad")), "fill": level - float(np.nanmin(dem.sample(*rim.T)))})
    out += [row_house(road, row, dem) for row in rows if row["kind"] == "house"]
    return out


def cuts(road, rows, dem):
    fronts = street.wall_fronts(road, rows)
    return [{**p, "keep": fronts} for p in prints(road, rows, dem) if p["walled"]] + summit.benches(road)


def kept(sides):
    def keep(spots):
        return sideroad.covered(sides, spots, 1.0)

    return keep


def shapes(road, rows):
    made = [village.world(village.outline(house)) for house in [*village.HOUSES.values(), *roadworks.houses(road).values()] if house["walls"] is not None]
    for row in rows:
        if row["kind"] == "house":
            gap, wide, deep, _ = street.numbers(row, 1.5, 8.0, 5.0, 3.0)
            i = int(np.argmin(abs(road.s - row["start"])))
            edge, out, _ = outward(road, row["side"])
            centre, along = edge[i] + out[i] * (gap + deep / 2), np.array([-out[i, 1], out[i, 0]])
            made.append(np.array([centre + along * a * wide / 2 + out[i] * b * deep / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    return made


def beside(spots, shapes, margin=1.0):
    spots = np.asarray(spots, float)
    out = np.zeros(len(spots), bool)
    for shape in shapes:
        box = ((spots > shape.min(0) - margin) & (spots < shape.max(0) + margin)).all(1)
        if not box.any():
            continue
        way = np.roll(shape, -1, axis=0) - shape
        rel = spots[box, None] - shape[None]
        along = np.clip((rel * way).sum(-1) / (way * way).sum(-1), 0, 1)
        away = np.linalg.norm(rel - along[..., None] * way, axis=-1).min(1)
        out[box] = inside_polygon(spots[box], shape) | (away < margin)
    return out
