"""Egyszerű térképes ábra: városok + körút (matplotlib, külső adat nélkül).

Országhatárok opcionálisan: GeoJSON fájl (pl. Natural Earth admin-0) megadásával,
külön csomag (geopandas) nélkül:
    python src/plot_map.py data/cities_tr14.csv results/tr14_optimum.png [--borders data/borders.geojson]
A körút a Held–Karp optimum.
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from distances import dist_matrix, load_cities, tour_length
from held_karp import held_karp_np


def _draw_geojson(ax, path):
    with open(path, encoding="utf-8") as fh:
        gj = json.load(fh)

    def rings(geom):
        if geom["type"] == "Polygon":
            yield from geom["coordinates"]
        elif geom["type"] == "MultiPolygon":
            for poly in geom["coordinates"]:
                yield from poly

    for feat in gj.get("features", [gj]):
        for ring in rings(feat["geometry"]):
            ax.plot([p[0] for p in ring], [p[1] for p in ring], color="0.55", lw=0.8, zorder=1)


def plot_tour(names, coords, tour, title, out, borders=None):
    fig, ax = plt.subplots(figsize=(9, 7))
    if borders:
        _draw_geojson(ax, borders)
    xs = [coords[i][1] for i in tour] + [coords[tour[0]][1]]
    ys = [coords[i][0] for i in tour] + [coords[tour[0]][0]]
    ax.plot(xs, ys, "-", color="tab:blue", lw=1.8, zorder=2, label="körút")
    ax.scatter([c[1] for c in coords], [c[0] for c in coords], s=40, color="tab:red", zorder=3)
    ax.scatter(*([coords[tour[0]][1]], [coords[tour[0]][0]]), s=110, facecolors="none",
               edgecolors="k", zorder=4, label="start")
    for nm, (lat, lon) in zip(names, coords):
        ax.annotate(nm, (lon, lat), textcoords="offset points", xytext=(5, 4), fontsize=8)
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    padx = max(0.3, 0.08 * (max(lons) - min(lons)))
    pady = max(0.2, 0.08 * (max(lats) - min(lats)))
    ax.set_xlim(min(lons) - padx, max(lons) + padx)
    ax.set_ylim(min(lats) - pady, max(lats) + pady)
    ax.set_aspect(1 / math.cos(math.radians(sum(lats) / len(lats))))  # hossz/szélesség arány
    ax.set_xlabel("Hosszúság [°]")
    ax.set_ylabel("Szélesség [°]")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    csv_path, out = sys.argv[1], sys.argv[2]
    borders = sys.argv[sys.argv.index("--borders") + 1] if "--borders" in sys.argv else None
    names, coords = load_cities(csv_path)
    D = dist_matrix(coords)
    L, tour = held_karp_np(D)
    plot_tour(names, coords, tour, f"Held–Karp optimum: {L:.1f} km ({len(names)} város)", out, borders)
    print("mentve:", out, f"({L:.1f} km)")
