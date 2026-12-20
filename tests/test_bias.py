import numpy as np
import pandas as pd

import bias as B
import model as M
from test_model import _grid


def _with_known(g, seed=1):
    rng = np.random.default_rng(seed)
    g = g.copy()
    g["row"] = (g["y"] // 50_000).astype(int)
    g["col"] = (g["x"] // 50_000).astype(int)
    g["n_known"] = (rng.uniform(size=len(g)) < 0.3).astype(int)
    g["known_density"] = rng.uniform(size=len(g))
    return g


def test_smoothed_density_spreads_counts_and_keeps_total():
    grid = pd.DataFrame({"row": [0, 0, 0, 1, 1, 1, 2, 2, 2], "col": [0, 1, 2] * 3})
    counts = np.array([0, 0, 0, 0, 9, 0, 0, 0, 0])
    dens = B.smoothed_density(grid, counts, sigma_cells=1)
    assert dens[4] == dens.max()
    assert dens[0] > 0
    assert dens[1] > dens[0]  # side neighbours get more than corners


def test_block_folds_keep_a_block_together():
    g = pd.DataFrame({"x": [10_000.0, 20_000.0, 150_000.0], "y": [10_000.0, 30_000.0, 10_000.0]})
    folds = B.block_folds(g, n_folds=5, seed=0)
    assert folds[0] == folds[1]
    assert set(folds) <= set(range(5))


def test_backgrounds_exclude_city_and_sea_cells():
    g = _with_known(_grid())
    g.loc[:20, "sea_cell"] = True
    bgs = B.backgrounds(g)
    for idx in bgs.values():
        chosen = g.loc[idx]
        assert (chosen["n_cities"] == 0).all()
        assert not chosen["sea_cell"].any()
    assert (g.loc[bgs["target_group"], "n_known"] > 0).all()
    assert len(set(bgs["density"])) == len(bgs["density"])


def test_evaluate_returns_one_row_per_fold_and_pair():
    g = _with_known(_grid())
    bgs = B.backgrounds(g)
    model = M.make_models(M.FEATURE_SETS["landscape"])["logistic"]
    test_bgs = {"random land": bgs["random"]}
    out = B.evaluate(g, {"random": bgs["random"]}, test_bgs, model, seeds=(0,))
    assert set(out.columns) >= {"auc", "capture10", "train_background", "test_against"}
    assert len(out) <= B.N_FOLDS
    assert out["auc"].between(0, 1).all()
