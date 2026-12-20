"""Presence-background model of where major Greek and Roman cities lie.

We only know where cities *are*, not where they certainly are not: an empty
cell may hold a city nobody has found. So the model compares the 302 city
cells with a random sample of land cells (the "background"), the standard
set-up of species distribution and archaeological predictive models. Its
output is a relative suitability score, not a probability of a city.

Validation holds out whole 100 km blocks of the map, so the model is always
tested on a region it has never seen. Two scores:

* AUC: how often a held-out city cell outranks a held-out background cell
  (0.5 = random, 1 = perfect).
* top-10% capture: the share of held-out cities that fall in the 10% of
  held-out land the model rates highest (random = 10%).

Run ``python src/model.py`` for the experiments and the suitability map.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from sites import PROCESSED_DIR

TERRAIN = ["elevation", "elevation_range", "slope", "flat_share", "prominence"]
WATER = ["dist_sea_km", "dist_stream_km", "dist_river_km", "dist_big_river_km"]
ROADS = ["dist_road_km", "dist_main_road_km"]
DISTANCES = WATER + ROADS

FEATURE_SETS = {
    "landscape": TERRAIN + WATER,
    "landscape + roads": TERRAIN + WATER + ROADS,
}

BLOCK_KM = 100
N_FOLDS = 5
N_BACKGROUND = 20_000
SEED = 42


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load_grid() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "grid.parquet")


def training_table(
    grid: pd.DataFrame, n_background: int = N_BACKGROUND, seed: int = SEED
) -> pd.DataFrame:
    """City cells (label 1) plus a random sample of other land cells (label 0)."""
    presence = grid[grid["n_cities"] > 0].assign(label=1)
    pool = grid[(grid["n_cities"] == 0) & ~grid["sea_cell"]]
    background = pool.sample(n=min(n_background, len(pool)), random_state=seed).assign(label=0)
    return pd.concat([presence, background], ignore_index=True)


def spatial_blocks(x: np.ndarray, y: np.ndarray, block_km: float = BLOCK_KM) -> np.ndarray:
    """Id of the ``block_km`` square each point falls in."""
    size = block_km * 1000
    bx = np.floor(np.asarray(x) / size).astype("int64")
    by = np.floor(np.asarray(y) / size).astype("int64")
    return bx * 100_000 + by


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def _log_distances(columns: list[str]):
    """log(1 + km) for distance columns: the first km matters most."""
    distance_idx = [i for i, c in enumerate(columns) if c in DISTANCES]

    def transform(X):
        X = np.asarray(X, dtype="float64").copy()
        X[:, distance_idx] = np.log1p(X[:, distance_idx])
        return X

    return FunctionTransformer(transform)


def make_models(features: list[str]) -> dict[str, object]:
    logistic = make_pipeline(
        ColumnTransformer([("all", "passthrough", features)]),
        _log_distances(features),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2_000),
    )
    lightgbm = make_pipeline(
        ColumnTransformer([("all", "passthrough", features)]),
        LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=SEED,
            verbose=-1,
        ),
    )
    return {"logistic": logistic, "lightgbm": lightgbm}


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------


def top_share_capture(y_true: np.ndarray, score: np.ndarray, share: float = 0.10) -> float:
    """Share of presences scoring above the (1 - share) quantile of background."""
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    threshold = np.quantile(score[y_true == 0], 1 - share)
    return float((score[y_true == 1] > threshold).mean())


@dataclass
class FoldScore:
    auc: float
    capture10: float
    n_presence: int


def cross_validate(
    model, data: pd.DataFrame, scheme: str = "block", n_folds: int = N_FOLDS, seed: int = SEED
) -> pd.DataFrame:
    """Out-of-fold scores with spatial-block or plain random folds."""
    y = data["label"].to_numpy()
    if scheme == "block":
        groups = spatial_blocks(data["x"], data["y"])
        splits = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(
            data, y, groups
        )
    elif scheme == "random":
        splits = KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(data)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    rows = []
    for train_idx, test_idx in splits:
        fitted = clone(model).fit(data.iloc[train_idx], y[train_idx])
        score = fitted.predict_proba(data.iloc[test_idx])[:, 1]
        y_test = y[test_idx]
        if y_test.min() == y_test.max():
            continue
        rows.append(
            FoldScore(
                auc=roc_auc_score(y_test, score),
                capture10=top_share_capture(y_test, score),
                n_presence=int(y_test.sum()),
            ).__dict__
        )
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame) -> dict[str, float]:
    return {
        "auc": round(float(folds["auc"].mean()), 3),
        "auc_sd": round(float(folds["auc"].std()), 3),
        "capture10": round(float(folds["capture10"].mean()), 3),
        "folds": len(folds),
    }


def run_experiments(data: pd.DataFrame, seeds: tuple[int, ...] = (42, 7, 2026)) -> pd.DataFrame:
    """Every feature set x model x CV scheme, folds pooled over ``seeds``."""
    rows = []
    for set_name, features in FEATURE_SETS.items():
        for model_name, model in make_models(features).items():
            for scheme in ("block", "random"):
                folds = pd.concat(
                    [cross_validate(model, data, scheme, seed=seed) for seed in seeds],
                    ignore_index=True,
                )
                summary = summarise(folds)
                rows.append({"features": set_name, "model": model_name, "cv": scheme, **summary})
                print(rows[-1])
    return pd.DataFrame(rows)


def block_permutation_importance(
    model, data: pd.DataFrame, features: list[str], seed: int = SEED
) -> pd.DataFrame:
    """Drop in held-out AUC when one feature is shuffled, per spatial fold.

    Measured on held-out blocks, so it shows what the model relies on for
    regions it has not seen, not what it memorised.
    """
    rng = np.random.default_rng(seed)
    y = data["label"].to_numpy()
    groups = spatial_blocks(data["x"], data["y"])
    folds = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    rows = []
    for fold, (train_idx, test_idx) in enumerate(folds.split(data, y, groups)):
        fitted = clone(model).fit(data.iloc[train_idx], y[train_idx])
        test = data.iloc[test_idx]
        base = roc_auc_score(y[test_idx], fitted.predict_proba(test)[:, 1])
        for feature in features:
            shuffled = test.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            auc = roc_auc_score(y[test_idx], fitted.predict_proba(shuffled)[:, 1])
            rows.append({"fold": fold, "feature": feature, "auc_drop": base - auc})
    return (
        pd.DataFrame(rows)
        .groupby("feature")["auc_drop"]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=False)
    )


# --------------------------------------------------------------------------
# Suitability map
# --------------------------------------------------------------------------


def suitability(model, data: pd.DataFrame, grid: pd.DataFrame) -> pd.Series:
    """Fit on all training rows; return each land cell's percentile rank
    (100 = the most suitable 1% of land is >= 99)."""
    fitted = clone(model).fit(data, data["label"])
    land = grid[~grid["sea_cell"] | (grid["n_cities"] > 0)]
    raw = pd.Series(fitted.predict_proba(land)[:, 1], index=land.index)
    return raw.rank(pct=True) * 100


def candidate_cells(
    grid: pd.DataFrame,
    known_xy: np.ndarray,
    min_percentile: float = 99.0,
    min_distance_km: float = 5.0,
) -> pd.DataFrame:
    """Highly suitable cells with no known ancient place nearby."""
    from scipy.spatial import cKDTree

    top = grid[grid["suitability"] >= min_percentile]
    distance, _ = cKDTree(known_xy).query(top[["x", "y"]].to_numpy())
    return top.assign(dist_known_km=distance / 1000).query("dist_known_km >= @min_distance_km")


def known_places_xy() -> np.ndarray:
    """Projected coordinates of every located Pleiades place (any type,
    any period) in the study area: anything already on the map."""
    import geopandas as gpd

    from sites import AEGEAN_CRS, WGS84, load_places

    places = load_places()
    places = places[places["reprLat"].notna() & places["locationPrecision"].ne("unlocated")]
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet").geometry.iloc[0]
    points = gpd.GeoSeries(
        gpd.points_from_xy(places["reprLong"], places["reprLat"]), crs=WGS84
    ).to_crs(AEGEAN_CRS)
    points = points[points.within(area.buffer(10_000))]
    return np.column_stack([points.x, points.y])


def main() -> None:
    grid = load_grid()
    data = training_table(grid)
    print(f"training rows: {int(data['label'].sum())} cities, {int((data['label'] == 0).sum())} background")
    results = run_experiments(data)
    results.to_csv(PROCESSED_DIR / "model_results.csv", index=False)

    final = make_models(FEATURE_SETS["landscape"])["lightgbm"]
    grid["suitability"] = suitability(final, data, grid)
    grid[["row", "col", "x", "y", "sea_cell", "suitability", "n_cities", "n_settlements"]].to_parquet(
        PROCESSED_DIR / "suitability.parquet"
    )
    importance = block_permutation_importance(final, data, FEATURE_SETS["landscape"])
    importance.to_csv(PROCESSED_DIR / "importance.csv")
    print(importance.round(4))

    known = known_places_xy()
    candidates = candidate_cells(grid.dropna(subset=["suitability"]), known)
    candidates[["row", "col", "x", "y", "suitability", "dist_known_km"]].to_parquet(
        PROCESSED_DIR / "candidates.parquet"
    )
    top1 = grid["suitability"] >= 99
    print(f"known places: {len(known):,}; top-1% cells: {int(top1.sum()):,}; "
          f"of which >= 5 km from any known place: {len(candidates):,}")
    # The smaller settlements were never labels, so they are an outside check.
    others = grid[(grid["n_settlements"] > 0) & (grid["n_cities"] == 0)]
    print("share of smaller settlements in the top 10% of land:",
          round(float((others["suitability"] >= 90).mean()), 3))
    (PROCESSED_DIR / "model_results.json").write_text(
        json.dumps(results.to_dict(orient="records"), indent=2)
    )


if __name__ == "__main__":
    main()
