import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

import landscape as L
from sites import AEGEAN_CRS


def test_block_reduce_mean_and_max():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert L.block_reduce(a, 2).tolist() == [[2.5, 4.5], [10.5, 12.5]]
    assert L.block_reduce(a, 2, np.max).tolist() == [[5, 7], [13, 15]]
    assert L.block_reduce(a, 2, np.min).tolist() == [[0, 2], [8, 10]]


def test_slope_of_a_tilted_plane():
    # rises 100 m per 100 m pixel to the east: 45 degrees everywhere
    plane = np.tile(np.arange(10) * 100.0, (10, 1))
    assert np.allclose(L.slope_degrees(plane, 100.0), 45.0)
    assert np.allclose(L.slope_degrees(np.zeros((5, 5)), 100.0), 0.0)


def test_prominence_is_positive_on_a_hill_and_zero_on_flat_land():
    flat = np.full((21, 21), 300.0, dtype="float32")
    assert np.allclose(L.prominence(flat, 3), 0.0, atol=1e-4)

    hill = flat.copy()
    hill[10, 10] = 500.0
    prom = L.prominence(hill, 3)
    assert prom[10, 10] > 150
    assert prom[10, 13] < 0  # the foot of the hill sits below its surroundings


def test_distance_to():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 0] = True
    dist = L.distance_to(mask, 200.0)
    assert dist[0, 0] == 0
    assert dist[0, 3] == pytest.approx(600.0)
    assert dist[3, 4] == pytest.approx(200.0 * 5.0)
    assert np.isinf(L.distance_to(np.zeros((2, 2), dtype=bool), 200.0)).all()


def test_raster_grid_is_aligned_to_whole_cells():
    grid = L.RasterGrid.around((1_234.0, 5_678.0, 45_678.0, 25_432.0))
    assert grid.xmin % L.CELL_M == 0 and grid.ymax % L.CELL_M == 0
    assert grid.width % L.BLOCK == 0 and grid.height % L.BLOCK == 0
    assert grid.xmin <= 1_234 - L.MARGIN_M
    assert grid.xmin + grid.width * L.PIXEL_M >= 45_678 + L.MARGIN_M


def test_cell_index_and_counts():
    grid = L.RasterGrid(xmin=0.0, ymax=3_000.0, width=15, height=15)  # 3 x 3 cells
    x = np.array([500.0, 1_500.0, 1_999.0, 9_999.0])
    y = np.array([2_500.0, 1_500.0, 1_001.0, 500.0])
    rows, cols = grid.cell_index(x, y)
    assert rows[:3].tolist() == [0, 1, 1]
    assert cols[:3].tolist() == [0, 1, 1]
    counts = L.count_in_cells(grid, x, y)  # the last point is outside
    assert counts.sum() == 3
    assert counts[1, 1] == 2


def test_cell_centres():
    grid = L.RasterGrid(xmin=0.0, ymax=2_000.0, width=10, height=10)
    cx, cy = grid.cell_centres()
    assert cx.tolist() == [[500.0, 1_500.0], [500.0, 1_500.0]]
    assert cy.tolist() == [[1_500.0, 1_500.0], [500.0, 500.0]]


def test_lines_mask_burns_a_line():
    grid = L.RasterGrid(xmin=0.0, ymax=2_000.0, width=10, height=10)
    line = gpd.GeoSeries([LineString([(100, 1_900), (1_900, 1_900)])], crs=AEGEAN_CRS)
    mask = L.lines_mask(grid, line)
    assert mask[0].all() and not mask[5].any()
    assert not L.lines_mask(grid, gpd.GeoSeries([], crs=AEGEAN_CRS)).any()
