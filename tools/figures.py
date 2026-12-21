import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wadatouge.grid import Raster

CACHE = ROOT / "cache"
EDGE, OSM, GROUND = "#00d5ff", "#ff9d2e", "#3d4a3f"
SOURCE = "Elevation: Tokyo Digital Twin Project point cloud data (Tokyo Metropolitan Government, CC BY 4.0)"


def shade(z, cell, azimuth=315.0, altitude=45.0):
    dy, dx = np.gradient(z, cell)
    slope, aspect = np.pi / 2 - np.arctan(np.hypot(dx, dy)), np.arctan2(dy, -dx)
    a, h = np.radians(360.0 - azimuth + 90.0), np.radians(altitude)
    return np.clip(np.sin(h) * np.sin(slope) + np.cos(h) * np.cos(slope) * np.cos(a - aspect), 0, 1)


def plan(road, dem, osm, first, last, out, margin=45.0):
    k = (road.s >= first) & (road.s <= last)
    west, south = road.centre[k].min(0) - margin
    east, north = road.centre[k].max(0) + margin
    r0, c0 = (int(v) for v in dem.index(west, north))
    r1, c1 = (int(v) for v in dem.index(east, south))
    z = dem.array[r0:r1, c0:c1]
    fig, ax = plt.subplots(figsize=(11, 11 * z.shape[0] / z.shape[1]), dpi=130)
    ax.imshow(shade(np.nan_to_num(z, nan=np.nanmin(z)), dem.cell), cmap="gray", extent=(west, east, south, north), vmin=0.15, vmax=1.0)
    ax.plot(*osm.T, color=OSM, lw=1.6, ls="--", label="OpenStreetMap centre line")
    for i, side in enumerate((road.left, road.right)):
        ax.plot(*side.T, color=EDGE, lw=1.3, label="Road edges found from the elevation data" if i == 0 else None)
    ax.plot([west + 12, west + 62], [south + 12, south + 12], color="white", lw=3)
    ax.text(west + 37, south + 16, "50 m", color="white", ha="center", fontsize=11)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_axis_off()
    ax.legend(loc="upper right", framealpha=0.85, fontsize=10)
    ax.set_title("0.25 m elevation grid (hillshade) with the road taken from it", fontsize=12)
    fig.text(0.5, 0.012, SOURCE + ". © OpenStreetMap contributors (ODbL)", ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def sections(road, dem, spots, out, reach=9.0):
    fig, axes = plt.subplots(len(spots), 1, figsize=(10, 3.1 * len(spots)), dpi=130)
    across = np.arange(-reach, reach + 0.01, 0.125)
    span = np.linspace(0, 1, road.heights.shape[1])
    for ax, s in zip(np.atleast_1d(axes), spots):
        i = int(np.argmin(abs(road.s - s)))
        left, right, centre = road.left[i], road.right[i], road.centre[i]
        way = (left - right) / np.hypot(*(left - right))
        points = centre + across[:, None] * way
        ground = dem.sample(points[:, 0], points[:, 1])
        base = float(np.interp(0.5, span, road.heights[i]))
        a, b = float((right - centre) @ way), float((left - centre) @ way)
        ax.fill_between(across, ground - base, -4, color=GROUND, alpha=0.25)
        ax.plot(across, ground - base, color=GROUND, lw=1.4, label="Elevation data (0.25 m grid)")
        ax.plot(a + (b - a) * span, road.heights[i] - base, color=EDGE, lw=3, label="Road surface in the track")
        for x in (a, b):
            ax.axvline(x, color=EDGE, lw=0.9, ls=":")
        ax.text((a + b) / 2, 0.45, f"{b - a:.1f} m", ha="center", color="#007a94", fontsize=11, weight="bold")
        ax.set_title(f"{road.s[i]:.0f} m from the pass (looking downhill)", fontsize=10, loc="left")
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlim(-reach, reach)
        ax.set_aspect("equal")
        ax.set_ylabel("height (m)")
        ax.grid(color="#ccc", lw=0.5)
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
    np.atleast_1d(axes)[-1].set_xlabel("distance across the road (m): right ← → left")
    fig.text(0.5, 0.006, SOURCE, ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="README に載せる、標高データと路面を比べた図を作る")
    parser.add_argument("--out", default=str(ROOT / "docs" / "images"))
    parser.add_argument("--span", nargs=2, type=float, default=(120.0, 720.0))
    parser.add_argument("--sections", nargs="+", type=float, default=(206.0, 1068.0, 2400.0))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "road.pkl", "rb") as file:
        road = pickle.load(file)
    d = np.load(CACHE / "dem.npz")
    dem = Raster(d["a"], d["b"][0], d["b"][3], 0.25)
    plan(road, dem, np.load(CACHE / "osm_line.npy"), *args.span, out / "elevation-and-road.jpg")
    sections(road, dem, args.sections, out / "cross-sections.png")
    print(out)


if __name__ == "__main__":
    main()
