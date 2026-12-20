import numpy as np
import pandas as pd
import pytest

import model as M
from road_bias import lift


def _grid(n=3_000, seed=0):
    """Synthetic grid: 'cities' prefer low elevation, near the sea."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame(
        {
            "x": rng.uniform(0, 800_000, n),
            "y": rng.uniform(0, 800_000, n),
            "sea_cell": False,
            "elevation": rng.uniform(0, 2_000, n),
            "elevation_range": rng.uniform(0, 300, n),
            "slope": rng.uniform(0, 30, n),
            "flat_share": rng.uniform(0, 1, n),
            "prominence": rng.normal(0, 50, n),
            "dist_sea_km": rng.uniform(0, 150, n),
            "dist_stream_km": rng.uniform(0, 10, n),
            "dist_river_km": rng.uniform(0, 30, n),
            "dist_big_river_km": rng.uniform(0, 80, n),
            "dist_road_km": rng.uniform(0, 20, n),
            "dist_main_road_km": rng.uniform(0, 40, n),
        }
    )
    signal = -g["elevation"] / 400 - g["dist_sea_km"] / 30
    p = 1 / (1 + np.exp(-(signal + 1.5)))
    g["n_cities"] = (rng.uniform(size=n) < p * 0.2).astype(int)
    return g


def test_spatial_blocks_groups_points_by_square():
    x = np.array([10_000, 90_000, 110_000, 10_000])
    y = np.array([10_000, 90_000, 10_000, 150_000])
    blocks = M.spatial_blocks(x, y, block_km=100)
    assert blocks[0] == blocks[1]
    assert len(set(blocks)) == 3


def test_top_share_capture():
    y = np.array([0] * 100 + [1, 1, 1, 1])
    score = np.concatenate([np.arange(100), [200, 200, 50, 0]])
    # background 90th percentile is 89.1: two of four presences beat it
    assert M.top_share_capture(y, score, share=0.10) == 0.5


def test_training_table_labels_and_sea_cells():
    g = _grid()
    g.loc[:9, "sea_cell"] = True
    g.loc[:9, "n_cities"] = 0
    data = M.training_table(g, n_background=500)
    assert data["label"].sum() == (g["n_cities"] > 0).sum()
    assert (data["label"] == 0).sum() == 500
    background = data[data["label"] == 0]
    assert not background["sea_cell"].any()


@pytest.mark.parametrize("scheme", ["block", "random"])
def test_cross_validate_learns_a_real_signal(scheme):
    data = M.training_table(_grid(), n_background=1_500)
    model = M.make_models(M.FEATURE_SETS["landscape"])["logistic"]
    folds = M.cross_validate(model, data, scheme=scheme, n_folds=3)
    assert len(folds) == 3
    assert folds["auc"].mean() > 0.7


def test_cross_validate_rejects_unknown_scheme():
    data = M.training_table(_grid(), n_background=500)
    model = M.make_models(M.FEATURE_SETS["landscape"])["logistic"]
    with pytest.raises(ValueError):
        M.cross_validate(model, data, scheme="time")


def test_candidate_cells_skips_known_places():
    grid = pd.DataFrame(
        {"x": [0.0, 20_000.0, 50_000.0], "y": [0.0, 0.0, 0.0], "suitability": [99.5, 99.9, 50.0]}
    )
    known = np.array([[1_000.0, 0.0]])
    out = M.candidate_cells(grid, known, min_percentile=99, min_distance_km=5)
    assert out["x"].tolist() == [20_000.0]
    assert out["dist_known_km"].iloc[0] == pytest.approx(19.0)


def test_lift():
    assert lift(np.array([True, True, False, False]), np.array([True] + [False] * 9)) == 5.0
