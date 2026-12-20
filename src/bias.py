"""Correct the city model for survey bias with a target-group background.

The first model compared cities with *random* land. But known cities sit
where archaeologists have worked, so part of what it learned is "where
people have looked" (lowland coasts, near modern towns), not "where
ancient people chose to build".

The standard remedy (Phillips et al. 2009) is a *target-group background*:
draw the comparison cells from places that were found by the same kind of
research, here every other located Pleiades place (villages, sanctuaries,
forts, farms...). Both sides of the comparison then carry the same survey
bias, and what is left is what makes a city site different.

Three training backgrounds are compared:

* ``random``        - uniform random land cells (the first model)
* ``target_group``  - every land cell holding a known non-city place
* ``density``       - random cells drawn in proportion to the smoothed
                      density of known places (a softer version)

and every model is scored against two kinds of held-out comparison cells:

* random land                 - "can it find cities in a landscape?"
* known non-city places       - "can it tell a city site from other sites
                                 that archaeologists also found?" A model
                                 that only learned survey effort scores 0.5.

Run ``python src/bias.py`` after ``model.py``.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

import landscape as L
import model as M
from sites import PROCESSED_DIR

DENSITY_SIGMA_KM = 10
N_FOLDS = M.N_FOLDS
SEEDS = (42, 7, 2026)
FEATURES = M.FEATURE_SETS["landscape"]


# --------------------------------------------------------------------------
# Backgrounds
# --------------------------------------------------------------------------


def known_counts(grid: pd.DataFrame, known_xy: np.ndarray, raster: L.RasterGrid) -> np.ndarray:
    """Number of known Pleiades places in every grid row."""
    counts = L.count_in_cells(raster, known_xy[:, 0], known_xy[:, 1])
    return counts[grid["row"].to_numpy(), grid["col"].to_numpy()]


def smoothed_density(
    grid: pd.DataFrame, counts: np.ndarray, sigma_cells: float
) -> np.ndarray:
    """Gaussian-smoothed count of known places around each grid row."""
    rows, cols = grid["row"].to_numpy(), grid["col"].to_numpy()
    image = np.zeros((rows.max() + 1, cols.max() + 1))
    np.add.at(image, (rows, cols), counts)
    smooth = ndimage.gaussian_filter(image, sigma=sigma_cells, mode="constant")
    return smooth[rows, cols]


def backgrounds(grid: pd.DataFrame, seed: int = M.SEED) -> dict[str, pd.Index]:
    """Index of the grid rows used as background, for each scheme."""
    pool = grid[(grid["n_cities"] == 0) & ~grid["sea_cell"]]
    rng = np.random.default_rng(seed)
    n = min(M.N_BACKGROUND, len(pool))

    weights = pool["known_density"].to_numpy() + 1e-9
    density_idx = rng.choice(pool.index.to_numpy(), size=n, replace=False, p=weights / weights.sum())
    return {
        "random": pool.sample(n=n, random_state=seed).index,
        "target_group": pool.index[pool["n_known"].to_numpy() > 0],
        "density": pd.Index(density_idx),
    }


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def block_folds(grid: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Fold number of every grid row; all rows of a 100 km block share one."""
    blocks = M.spatial_blocks(grid["x"], grid["y"])
    unique = np.unique(blocks)
    rng = np.random.default_rng(seed)
    fold_of_block = dict(zip(unique, rng.permutation(len(unique)) % n_folds))
    return np.array([fold_of_block[b] for b in blocks])


def evaluate(
    grid: pd.DataFrame,
    train_backgrounds: dict[str, pd.Index],
    test_backgrounds: dict[str, pd.Index],
    model,
    seeds: tuple[int, ...] = SEEDS,
) -> pd.DataFrame:
    """Train on cities + one background, test held-out cities against
    every test background. Same block folds for all, so scores compare."""
    cities = grid.index[grid["n_cities"] > 0]
    rows = []
    for seed in seeds:
        fold = pd.Series(block_folds(grid, N_FOLDS, seed), index=grid.index)
        for k in range(N_FOLDS):
            test_cities = cities[fold[cities].to_numpy() == k]
            train_cities = cities[fold[cities].to_numpy() != k]
            if len(test_cities) == 0:
                continue
            for train_name, bg in train_backgrounds.items():
                train_bg = bg[fold[bg].to_numpy() != k]
                train = pd.concat(
                    [grid.loc[train_cities].assign(label=1), grid.loc[train_bg].assign(label=0)]
                )
                fitted = clone(model).fit(train, train["label"])
                for test_name, test_bg_all in test_backgrounds.items():
                    test_bg = test_bg_all[fold[test_bg_all].to_numpy() == k]
                    test = pd.concat(
                        [grid.loc[test_cities].assign(label=1), grid.loc[test_bg].assign(label=0)]
                    )
                    score = fitted.predict_proba(test)[:, 1]
                    rows.append(
                        {
                            "seed": seed,
                            "fold": k,
                            "train_background": train_name,
                            "test_against": test_name,
                            "auc": roc_auc_score(test["label"], score),
                            "capture10": M.top_share_capture(test["label"].to_numpy(), score),
                        }
                    )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    grid = M.load_grid()
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet").geometry
    raster = L.RasterGrid.around(tuple(area.total_bounds))
    known = M.known_places_xy()
    grid["n_known"] = known_counts(grid, known, raster)
    grid["known_density"] = smoothed_density(grid, grid["n_known"].to_numpy(), DENSITY_SIGMA_KM)

    train_bg = backgrounds(grid)
    for name, idx in train_bg.items():
        print(f"background {name:13s} {len(idx):>6,} cells")

    test_bg = {"random land": train_bg["random"], "known non-city places": train_bg["target_group"]}
    model = M.make_models(FEATURES)["lightgbm"]
    folds = evaluate(grid, train_bg, test_bg, model)
    summary = (
        folds.groupby(["train_background", "test_against"])[["auc", "capture10"]]
        .agg(["mean", "std"])
        .round(3)
    )
    print(summary)
    folds.to_csv(PROCESSED_DIR / "bias_folds.csv", index=False)

    # Suitability under each background, and the cells all of them agree on.
    land = grid[~grid["sea_cell"] | (grid["n_cities"] > 0)]
    cities = grid.index[grid["n_cities"] > 0]
    out = grid[["row", "col", "x", "y", "sea_cell", "n_cities", "n_settlements", "n_known"]].copy()
    for name, idx in train_bg.items():
        train = pd.concat([grid.loc[cities].assign(label=1), grid.loc[idx].assign(label=0)])
        fitted = clone(model).fit(train, train["label"])
        raw = pd.Series(fitted.predict_proba(land)[:, 1], index=land.index)
        out[f"suit_{name}"] = raw.rank(pct=True) * 100
    out.to_parquet(PROCESSED_DIR / "suitability_by_background.parquet")

    cols = [f"suit_{n}" for n in train_bg]
    print("rank correlation of suitability maps:")
    print(out[cols].corr(method="spearman").round(2))

    robust = {}
    for name in train_bg:
        grid_view = out.rename(columns={f"suit_{name}": "suitability"}).dropna(subset=["suitability"])
        cand = M.candidate_cells(grid_view, known)
        robust[name] = set(zip(cand["row"], cand["col"]))
        print(f"candidates with {name:13s} background: {len(cand):>4}")
    agreed = set.intersection(*robust.values())
    print(f"candidate cells shared by all three: {len(agreed)}")
    shared = out.set_index(["row", "col"]).loc[sorted(agreed)].reset_index()
    shared.to_parquet(PROCESSED_DIR / "robust_candidates.parquet")


if __name__ == "__main__":
    main()
