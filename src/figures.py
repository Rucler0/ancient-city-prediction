"""Draw the README figures from the processed data.

Run ``python src/figures.py`` after ``sites.py`` and ``landscape.py``.
"""

from __future__ import annotations

import json

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402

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


FEATURE_LABELS = {
    "elevation": "Elevation",
    "elevation_range": "Relief inside the cell",
    "slope": "Slope",
    "flat_share": "Share of flat land",
    "prominence": "Hill prominence",
    "dist_sea_km": "Distance to the sea",
    "dist_stream_km": "Distance to any stream",
    "dist_river_km": "Distance to a permanent river",
    "dist_big_river_km": "Distance to a big river",
}


def _clean_axes(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT, labelsize=10)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def model_results(results: pd.DataFrame) -> None:
    """Held-out AUC per model, spatial-block CV."""
    block = results[results["cv"] == "block"].copy()
    block["label"] = block["model"].str.replace("lightgbm", "LightGBM").str.replace(
        "logistic", "Logistic regression") + ", " + block["features"]
    block = block.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    colors = [SETTLEMENT if f == "landscape" else "#9fb6d1" for f in block["features"]]
    ax.barh(block["label"], block["auc"] - 0.5, left=0.5, height=0.55, color=colors,
            xerr=block["auc_sd"], error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 3})
    for y, (auc, sd, cap) in enumerate(zip(block["auc"], block["auc_sd"], block["capture10"])):
        ax.text(auc + sd + 0.012, y, f"AUC {auc:.2f}  |  {cap:.0%} of cities in top 10% of land",
                va="center", fontsize=9, color=TEXT)
    ax.axvline(0.5, color=MUTED, linewidth=1)
    ax.set_xlim(0.5, 1.3)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    _clean_axes(ax)
    ax.set_title("Held-out score on unseen 100 km blocks (5 folds x 3 repeats, mean and SD)",
                 loc="left", fontsize=11.5, color=TEXT)
    fig.text(0.01, 0.01, "The axis starts at 0.5, a random guess. Pale bars use Roman-road distance, "
             "which is partly circular evidence (roads were mapped by joining known cities).",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "04_model_results.png", dpi=140)
    plt.close(fig)


def importance(imp: pd.DataFrame) -> None:
    imp = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [FEATURE_LABELS.get(f, f) for f in imp.index]
    ax.barh(labels, imp["mean"], height=0.55, color=SETTLEMENT,
            xerr=imp["std"], error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 3})
    ax.axvline(0, color=MUTED, linewidth=1)
    _clean_axes(ax)
    ax.set_xlabel("Drop in held-out AUC when the feature is shuffled", fontsize=9.5, color=MUTED)
    ax.set_title("What the landscape model relies on in regions it has not seen",
                 loc="left", fontsize=11.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_feature_importance.png", dpi=140)
    plt.close(fig)


COARSE = 10  # cells per side of the published map (10 km)


def suitability_map(suit: pd.DataFrame, candidates: pd.DataFrame,
                    settlements: gpd.GeoDataFrame, column: str = "suitability",
                    candidate_label: str = "10 km square with top-1% land and no known place within 5 km",
                    note: str = "LightGBM on terrain and water only (no roads).",
                    filename: str = "06_suitability_map.png",
                    title: str = "Where the landscape model would look for cities "
                                 "(mean suitability per 10 km square)") -> None:
    """Suitability averaged over 10 km squares. Deliberately coarse."""
    suit = suit.rename(columns={column: "suitability"})
    land = suit[suit["suitability"].notna()].copy()
    land["R"], land["C"] = land["row"] // COARSE, land["col"] // COARSE
    coarse = land.groupby(["R", "C"])["suitability"].mean()
    R0, C0 = land["R"].min(), land["C"].min()
    img = np.full((land["R"].max() - R0 + 1, land["C"].max() - C0 + 1), np.nan)
    img[coarse.index.get_level_values(0) - R0, coarse.index.get_level_values(1) - C0] = coarse.values
    size = COARSE * 1000
    x0 = land["x"].min() - 500 - (land["col"].min() % COARSE) * 1000
    y1 = land["y"].max() + 500 + (land["row"].min() % COARSE) * 1000
    extent = (x0, x0 + img.shape[1] * size, y1 - img.shape[0] * size, y1)

    fig, ax = plt.subplots(figsize=(11, 8.5))
    shown = ax.imshow(img, extent=extent, cmap=SEQUENTIAL, vmin=0, vmax=100,
                      interpolation="nearest")
    cities = settlements[settlements["is_major"]]
    ax.scatter(cities.x, cities.y, s=7, color="white", edgecolors=TEXT, linewidths=0.4,
               label="Known major city")
    cand = candidates.assign(R=candidates["row"] // COARSE, C=candidates["col"] // COARSE)
    squares = cand.groupby(["R", "C"]).size()
    sx = x0 + (squares.index.get_level_values(1) - C0 + 0.5) * size
    sy = y1 - (squares.index.get_level_values(0) - R0 + 0.5) * size
    ax.scatter(sx, sy, s=60, marker="s", facecolors="none", edgecolors=CITY, linewidths=1.4,
               label=candidate_label)
    _style(ax, "")
    ax.set_title(title, loc="left", fontsize=12.5, color=TEXT)
    bar = fig.colorbar(shown, ax=ax, fraction=0.03, pad=0.01)
    bar.set_label("Suitability percentile (100 = best land)", color=MUTED, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.text(0, -0.02, note + " Published at 10 km on purpose: see Responsible use.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)


BACKGROUND_LABELS = {
    "random": "Random land",
    "density": "Density of known places",
    "target_group": "Known non-city places",
}
TEST_COLORS = {"random land": SETTLEMENT, "known non-city places": "#00b894"}


def bias_results(folds: pd.DataFrame) -> None:
    """AUC of each training background against both kinds of test cells."""
    summary = folds.groupby(["train_background", "test_against"])["auc"].agg(["mean", "std"])
    order = ["random", "density", "target_group"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    height = 0.36
    for i, (test_name, color) in enumerate(TEST_COLORS.items()):
        ys = np.arange(len(order)) + (0.2 if i == 0 else -0.2)
        means = [summary.loc[(b, test_name), "mean"] for b in order]
        sds = [summary.loc[(b, test_name), "std"] for b in order]
        ax.barh(ys, np.array(means) - 0.5, left=0.5, height=height, color=color,
                xerr=sds, error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 3},
                label=f"Held-out cities vs. {test_name}")
        for y, m, sd in zip(ys, means, sds):
            ax.text(m + sd + 0.006, y, f"{m:.2f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([BACKGROUND_LABELS[b] for b in order])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.82)
    ax.axvline(0.5, color=MUTED, linewidth=1)
    _clean_axes(ax)
    ax.set_ylabel("Trained against", fontsize=9.5, color=MUTED)
    ax.set_xlabel("AUC on held-out 100 km blocks (0.5 = random guess)", fontsize=9.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Telling a city from random land is easy; telling it from other known sites is hard",
                 loc="left", fontsize=11.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_survey_bias.png", dpi=140)
    plt.close(fig)


def lost_places_test(test: pd.DataFrame) -> None:
    """Share of hidden stations reached after searching a given area."""
    methods = {
        "route + settlement model": (SETTLEMENT, "Road book + landscape model"),
        "straight line": (CITY, "Straight line between neighbours"),
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    grid_km2 = np.logspace(0, 4, 200)
    for method, (color, label) in methods.items():
        area = test.loc[test["method"] == method, "search_km2"].to_numpy()
        share = [(area <= g).mean() * 100 for g in grid_km2]
        ax.plot(grid_km2, share, color=color, linewidth=2,
                label=f"{label} (half found within {np.median(area):.0f} km\u00b2)")
    ax.axhline(50, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlim(1, 10_000)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 10, 100, 1_000, 10_000])
    ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    _clean_axes(ax)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_xlabel("Area searched, best place first (km\u00b2, log scale)", fontsize=9.5, color=MUTED)
    ax.set_ylabel("Hidden stations found (%)", fontsize=9.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    n = test["place"].nunique()
    ax.set_title(f"Finding {n} known road stations after hiding them", loc="left",
                 fontsize=11.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_hidden_stations_test.png", dpi=140)
    plt.close(fig)


def lost_places_maps(lost: pd.DataFrame, squares: pd.DataFrame, area: gpd.GeoDataFrame) -> None:
    """10 km probability squares for lost stations whose miles make sense."""
    shown = lost[lost["miles_ok"]].head(6)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.6))
    half = 34_000
    for ax, row in zip(axes.ravel(), shown.itertuples()):
        anchors = json.loads(row.anchors)
        names = [part.strip() for part in row.neighbours.split(";")]
        cx, cy = np.mean([a[0] for a in anchors]), np.mean([a[1] for a in anchors])
        area.plot(ax=ax, color=LAND, edgecolor=BORDER, linewidth=0.5)
        sq = squares[(squares["name"] == row.name) & (squares["prob"] >= 0.01)]
        for s in sq.itertuples():
            ax.add_patch(plt.Rectangle((s.col * 10_000, s.row * 10_000), 10_000, 10_000,
                                       color=SEQUENTIAL(min(s.prob / 0.5, 1.0)), linewidth=0))
            if s.prob >= 0.10:
                ax.text(s.col * 10_000 + 500, (s.row + 1) * 10_000 - 500, f"{s.prob:.0%}", ha="left",
                        va="top", fontsize=8.5, color="white" if s.prob > 0.22 else TEXT)
        for (x, y, _), name in zip(anchors, names):
            ax.scatter(x, y, s=34, color=CITY, edgecolors="white", linewidths=0.8, zorder=5)
            ax.annotate(name, (x, y), xytext=(0, 8 if y >= cy else -15), ha="center",
                        textcoords="offset points", fontsize=8.5, color=TEXT, zorder=6,
                        path_effects=[withStroke(linewidth=3, foreground="white")])
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        _style(ax, row.name)
    for ax in axes.ravel()[len(shown):]:
        ax.set_visible(False)
    fig.suptitle("Where six lost road stations most likely stood", x=0.02, ha="left",
                 fontsize=13, color=TEXT)
    fig.text(0.02, 0.01, "Each square is 10 km wide and shows its share of the probability. Orange: "
             "located neighbours, with the miles given in the ancient text.\nSource: Roman Itineraries "
             "(CC BY-SA 4.0), Pleiades, Copernicus DEM, HydroRIVERS, Natural Earth.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIG_DIR / "10_lost_stations.png", dpi=140)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    settlements = gpd.read_parquet(PROCESSED_DIR / "settlements.parquet")
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet")
    grid = pd.read_parquet(PROCESSED_DIR / "grid.parquet")
    settlements_map(settlements, area)
    layer_maps(grid)
    city_vs_land(grid)
    results_file = PROCESSED_DIR / "model_results.csv"
    if results_file.exists():
        model_results(pd.read_csv(results_file))
        importance(pd.read_csv(PROCESSED_DIR / "importance.csv", index_col=0))
        suitability_map(pd.read_parquet(PROCESSED_DIR / "suitability.parquet"),
                        pd.read_parquet(PROCESSED_DIR / "candidates.parquet"), settlements)
    bias_file = PROCESSED_DIR / "bias_folds.csv"
    if bias_file.exists():
        bias_results(pd.read_csv(bias_file))
        suitability_map(
            pd.read_parquet(PROCESSED_DIR / "suitability_by_background.parquet"),
            pd.read_parquet(PROCESSED_DIR / "robust_candidates.parquet"),
            settlements,
            column="suit_density",
            candidate_label="10 km square with a candidate cell that all three backgrounds agree on",
            note="LightGBM on terrain and water, trained against the density of known places.",
            filename="08_suitability_bias_corrected.png",
            title="After survey-bias correction: where cities would most likely be "
                  "(per 10 km square)",
        )
    lost_file = PROCESSED_DIR / "lost_places.csv"
    if lost_file.exists():
        lost_places_test(pd.read_csv(PROCESSED_DIR / "lost_places_test.csv"))
        lost_places_maps(pd.read_csv(lost_file),
                         pd.read_parquet(PROCESSED_DIR / "lost_places_squares.parquet"), area)


if __name__ == "__main__":
    main()
