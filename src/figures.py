"""Draw the README figures from the processed data.

Run ``python src/figures.py`` after ``sites.py`` and ``landscape.py``.
"""

from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from sites import PROCESSED_DIR, ROOT  # noqa: E402

FIG_DIR = ROOT / "reports" / "figures"
LAND = "#f2f0eb"
BORDER = "#b5b1a8"
TEXT = "#222222"
MUTED = "#666666"
SETTLEMENT = "#257de0"
CITY = "#f47230"
# One-hue blue ramp without its near-white end, so low values stay visible
# against the white page.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues_visible", plt.get_cmap("Blues")(np.linspace(0.18, 1.0, 256))
)
SOURCE_NOTE = "Source: Pleiades (CC BY), Copernicus DEM GLO-90, HydroRIVERS, Itiner-e (CC BY), Natural Earth."

LABELLED = {
    "Athenae": "Athens",
    "Sparta": "Sparta",
    "Ephesus/Arsinoe(ia)": "Ephesus",
    "Pergamum": "Pergamum",
    "Byzantium": "Byzantium",
    "Thessalonica": "Thessalonica",
    "Knosos/Col. Iulia Nobilis Cnosos": "Knossos",
    "Sagalassos": "Sagalassos",
}


def _style(ax, title: str) -> None:
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)


def settlements_map(settlements: gpd.GeoDataFrame, area: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    area.plot(ax=ax, color=LAND, edgecolor=BORDER, linewidth=0.5)
    other = settlements[~settlements["is_major"]]
    major = settlements[settlements["is_major"]]
    ax.scatter(other.x, other.y, s=8, color=SETTLEMENT, alpha=0.55, linewidths=0,
               label=f"Other settlements ({len(other):,})")
    ax.scatter(major.x, major.y, s=26, color=CITY, edgecolors="white", linewidths=0.6,
               label=f"Major cities ({len(major):,})")
    for title, label in LABELLED.items():
        row = settlements[settlements["title"] == title]
        if not row.empty:
            ax.annotate(label, (row.x.iloc[0], row.y.iloc[0]), xytext=(5, 4),
                        textcoords="offset points", fontsize=8.5, color="#333333")
    _style(ax, "")
    ax.set_title("Greek and Roman settlements in Pleiades, Greece and western Anatolia",
                 loc="left", fontsize=13, color=TEXT)
    ax.text(0, -0.02, "Archaic to Late Antique, located settlements only. "
            "Source: Pleiades (CC BY), Natural Earth.", transform=ax.transAxes,
            fontsize=8.5, color=MUTED)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_settlements_map.png", dpi=150)
    plt.close(fig)


def layer_maps(grid: pd.DataFrame) -> None:
    """Four landscape layers on the 1 km grid."""
    land = grid[~grid["sea_cell"]]
    rows, cols = int(grid["row"].max()) + 1, int(grid["col"].max()) + 1
    extent = (grid["x"].min() - 500, grid["x"].max() + 500,
              grid["y"].min() - 500, grid["y"].max() + 500)
    row0, col0 = grid["row"].min(), grid["col"].min()

    def raster(column: str) -> np.ndarray:
        img = np.full((rows - row0, cols - col0), np.nan)
        img[land["row"] - row0, land["col"] - col0] = land[column]
        return img

    panels = [
        ("elevation", "Elevation (m)", (0, 2000)),
        ("dist_sea_km", "Distance to the sea (km)", (0, 150)),
        ("dist_river_km", "Distance to a permanent river (km)", (0, 20)),
        ("dist_road_km", "Distance to a Roman road (km)", (0, 20)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (column, title, (vmin, vmax)) in zip(axes.ravel(), panels):
        # Near is dark for distances, high is dark for elevation.
        cmap = SEQUENTIAL if column == "elevation" else SEQUENTIAL.reversed()
        img = ax.imshow(raster(column), extent=extent, cmap=cmap,
                        vmin=vmin, vmax=vmax, interpolation="nearest")
        _style(ax, title)
        bar = fig.colorbar(img, ax=ax, fraction=0.035, pad=0.01)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, colors=MUTED)
    fig.suptitle("Landscape layers on the 1 km grid", x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.text(0.02, 0.01, SOURCE_NOTE, fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(FIG_DIR / "02_landscape_layers.png", dpi=130)
    plt.close(fig)


def city_vs_land(grid: pd.DataFrame) -> None:
    """Where cities sit compared with the land around them."""
    land = grid[~grid["sea_cell"] | (grid["n_settlements"] > 0)]
    cities = grid[grid["n_cities"] > 0]
    panels = [
        ("elevation", "Elevation (m)", np.arange(0, 2001, 100)),
        ("slope", "Mean slope (degrees)", np.arange(0, 31, 1.5)),
        ("dist_sea_km", "Distance to the sea (km)", np.arange(0, 201, 10)),
        ("dist_river_km", "Distance to a permanent river (km)", np.arange(0, 26, 1.25)),
        ("dist_road_km", "Distance to a Roman road (km)", np.arange(0, 26, 1.25)),
        ("prominence", "Hill prominence (m above surroundings)", np.arange(-100, 401, 25)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (column, title, bins) in zip(axes.ravel(), panels):
        clipped_land = land[column].clip(bins[0], bins[-1])
        clipped_city = cities[column].clip(bins[0], bins[-1])
        ax.hist(clipped_land, bins=bins, density=True, color=SETTLEMENT, alpha=0.35,
                label="All land cells")
        ax.hist(clipped_city, bins=bins, density=True, histtype="step", linewidth=2,
                color=CITY, label="Cells with a major city")
        ax.axvline(land[column].median(), color=SETTLEMENT, linewidth=1, linestyle="--")
        ax.axvline(cities[column].median(), color=CITY, linewidth=1, linestyle="--")
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(BORDER)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Where the 302 major cities sit, compared with all land in the study area",
                 x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.text(0.02, 0.01, "Dashed lines: medians. Values beyond the axis are counted in the last bin. "
             + SOURCE_NOTE, fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG_DIR / "03_cities_vs_land.png", dpi=130)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    settlements = gpd.read_parquet(PROCESSED_DIR / "settlements.parquet")
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet")
    grid = pd.read_parquet(PROCESSED_DIR / "grid.parquet")
    settlements_map(settlements, area)
    layer_maps(grid)
    city_vs_land(grid)


if __name__ == "__main__":
    main()
