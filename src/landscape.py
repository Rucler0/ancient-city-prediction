"""Build a 1 km grid over the study area and describe every cell's landscape.

Pipeline:
1. A 200 m working raster in the Aegean equal-area projection. The 1 km grid
   is aligned with it, so every grid cell is exactly 5 x 5 raster pixels.
2. Layers on the working raster: elevation (Copernicus GLO-90), slope, local
   prominence, land/sea mask, and distance to the sea, rivers and roads.
3. Each 1 km cell gets block statistics of those layers, plus how many
   settlements and major cities fall inside it.

Run ``python src/landscape.py`` to write ``data/processed/grid.parquet``.
"""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import ndimage
from shapely.geometry import box

from sites import AEGEAN_CRS, PROCESSED_DIR, RAW_DIR, WGS84

PIXEL_M = 200  # working raster resolution
CELL_M = 1_000  # grid cell size
BLOCK = CELL_M // PIXEL_M  # pixels per cell side
MARGIN_M = 30_000  # raster margin around the study area, so the sea and
# roads just outside the border still count for distances

PROMINENCE_RADIUS_M = 2_500  # neighbourhood for "is this a hill?"
FLAT_SLOPE_DEG = 5.0  # land flatter than this counts as easy farmland
RIVER_MIN_DISCHARGE = 1.0  # m3/s, long-term average: a permanent river
BIG_RIVER_MIN_DISCHARGE = 10.0  # m3/s


@dataclass(frozen=True)
class RasterGrid:
    """A north-up raster in AEGEAN_CRS whose origin is aligned to CELL_M."""

    xmin: float
    ymax: float
    width: int  # pixels
    height: int  # pixels

    @classmethod
    def around(cls, bounds: tuple[float, float, float, float]) -> "RasterGrid":
        minx, miny, maxx, maxy = bounds
        xmin = np.floor((minx - MARGIN_M) / CELL_M) * CELL_M
        ymin = np.floor((miny - MARGIN_M) / CELL_M) * CELL_M
        xmax = np.ceil((maxx + MARGIN_M) / CELL_M) * CELL_M
        ymax = np.ceil((maxy + MARGIN_M) / CELL_M) * CELL_M
        return cls(
            xmin=float(xmin),
            ymax=float(ymax),
            width=int((xmax - xmin) // PIXEL_M),
            height=int((ymax - ymin) // PIXEL_M),
        )

    @property
    def transform(self):
        return from_origin(self.xmin, self.ymax, PIXEL_M, PIXEL_M)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def cells_shape(self) -> tuple[int, int]:
        return (self.height // BLOCK, self.width // BLOCK)

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self.cells_shape
        x = self.xmin + (np.arange(cols) + 0.5) * CELL_M
        y = self.ymax - (np.arange(rows) + 0.5) * CELL_M
        return np.meshgrid(x, y)

    def cell_index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(row, col) of the 1 km cell that contains each point."""
        col = np.floor((np.asarray(x) - self.xmin) / CELL_M).astype(int)
        row = np.floor((self.ymax - np.asarray(y)) / CELL_M).astype(int)
        return row, col


# --------------------------------------------------------------------------
# Raster helpers (pure numpy, unit tested)
# --------------------------------------------------------------------------


def block_reduce(array: np.ndarray, block: int, func=np.mean) -> np.ndarray:
    """Reduce non-overlapping ``block`` x ``block`` windows with ``func``."""
    h, w = array.shape
    trimmed = array[: h - h % block, : w - w % block]
    windows = trimmed.reshape(h // block, block, w // block, block)
    return func(windows, axis=(1, 3))


def slope_degrees(elevation: np.ndarray, pixel_m: float) -> np.ndarray:
    """Slope of a DEM in degrees (central differences)."""
    dz_dy, dz_dx = np.gradient(elevation, pixel_m)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def prominence(elevation: np.ndarray, radius_px: int) -> np.ndarray:
    """Elevation minus the mean elevation of a disc around each pixel.

    Positive on hills and ridges (a natural acropolis), negative in valleys.
    Also called the topographic position index (TPI).
    """
    yy, xx = np.mgrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    disc = (xx**2 + yy**2 <= radius_px**2).astype("float32")
    disc /= disc.sum()
    return elevation - ndimage.convolve(elevation, disc, mode="nearest")


def distance_to(mask: np.ndarray, pixel_m: float) -> np.ndarray:
    """Distance in metres from every pixel to the nearest True pixel."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype="float32")
    return (ndimage.distance_transform_edt(~mask) * pixel_m).astype("float32")


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------


def elevation_layer(grid: RasterGrid, dem_dir: Path) -> np.ndarray:
    """Mosaic all DEM tiles straight into the working raster.

    Pixels with no tile (open sea) stay at 0 m.
    """
    out = np.zeros(grid.shape, dtype="float32")
    for tile in sorted(dem_dir.glob("*.tif")):
        with rasterio.open(tile) as src:
            part = np.full(grid.shape, np.nan, dtype="float32")
            reproject(
                source=rasterio.band(src, 1),
                destination=part,
                dst_transform=grid.transform,
                dst_crs=AEGEAN_CRS,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
        covered = ~np.isnan(part)
        out[covered] = part[covered]
    return out


def land_mask(grid: RasterGrid, countries_zip: Path) -> np.ndarray:
    """True on land (any country, not just the study area)."""
    countries = gpd.read_file(f"zip://{countries_zip}").to_crs(AEGEAN_CRS)
    return geometry_mask(
        countries.geometry, out_shape=grid.shape, transform=grid.transform, invert=True
    )


def lines_mask(grid: RasterGrid, lines: gpd.GeoSeries) -> np.ndarray:
    """True on every pixel a line passes through."""
    lines = lines[~lines.is_empty & lines.notna()]
    if lines.empty:
        return np.zeros(grid.shape, dtype=bool)
    burned = rasterize(
        ((geom, 1) for geom in lines),
        out_shape=grid.shape,
        transform=grid.transform,
        all_touched=True,
        dtype="uint8",
    )
    return burned.astype(bool)


def _bbox_mask(bbox_wgs84: tuple[float, float, float, float]) -> gpd.GeoSeries:
    # A GeoSeries mask is reprojected to the file's own CRS by geopandas
    # (Itiner-e is stored in World Mercator, not in degrees).
    return gpd.GeoSeries([box(*bbox_wgs84)], crs=WGS84)


def load_rivers(path: Path, bbox_wgs84: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """HydroRIVERS reaches inside the bounding box."""
    shp = next(n for n in zipfile.ZipFile(path).namelist() if n.endswith(".shp"))
    rivers = gpd.read_file(f"zip://{path}!{shp}", mask=_bbox_mask(bbox_wgs84))
    return rivers.to_crs(AEGEAN_CRS)


def load_roads(path: Path, bbox_wgs84: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    """Itiner-e road sections inside the bounding box."""
    roads = gpd.read_file(path, mask=_bbox_mask(bbox_wgs84))
    return roads.to_crs(AEGEAN_CRS)


# --------------------------------------------------------------------------
# Grid table
# --------------------------------------------------------------------------


def count_in_cells(grid: RasterGrid, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rows, cols = grid.cells_shape
    r, c = grid.cell_index(x, y)
    ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
    counts = np.zeros((rows, cols), dtype="int32")
    np.add.at(counts, (r[ok], c[ok]), 1)
    return counts


def build() -> dict[str, float]:
    started = time.time()
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet").geometry
    settlements = gpd.read_parquet(PROCESSED_DIR / "settlements.parquet")
    grid = RasterGrid.around(tuple(area.total_bounds))
    bbox = tuple(
        gpd.GeoSeries([area.iloc[0].envelope.buffer(MARGIN_M)], crs=AEGEAN_CRS)
        .to_crs(WGS84)
        .total_bounds
    )
    print(f"raster {grid.width} x {grid.height} px, cells {grid.cells_shape}")

    elevation = elevation_layer(grid, RAW_DIR / "dem")
    land = land_mask(grid, RAW_DIR / "ne_10m_admin_0_countries.zip")
    elevation[~land] = np.minimum(elevation[~land], 0)
    print(f"elevation + land  {time.time() - started:5.0f} s")

    slope = slope_degrees(elevation, PIXEL_M)
    prom = prominence(elevation, PROMINENCE_RADIUS_M // PIXEL_M)
    dist_sea = distance_to(~land, PIXEL_M)
    print(f"terrain           {time.time() - started:5.0f} s")

    rivers = load_rivers(RAW_DIR / "HydroRIVERS_v10_eu_shp.zip", bbox)
    dist_river = distance_to(
        lines_mask(grid, rivers.geometry[rivers["DIS_AV_CMS"] >= RIVER_MIN_DISCHARGE]), PIXEL_M
    )
    # Every HydroRIVERS reach (catchment >= 10 km2), including the seasonal
    # streams that matter in the dry south-east Aegean.
    dist_stream = distance_to(lines_mask(grid, rivers.geometry), PIXEL_M)
    dist_big_river = distance_to(
        lines_mask(grid, rivers.geometry[rivers["DIS_AV_CMS"] >= BIG_RIVER_MIN_DISCHARGE]),
        PIXEL_M,
    )
    roads = load_roads(RAW_DIR / "itinere_roads.gpkg", bbox)
    is_main = roads["Type"].str.contains("Main", case=False, na=False)
    dist_road = distance_to(lines_mask(grid, roads.geometry), PIXEL_M)
    dist_main_road = distance_to(lines_mask(grid, roads.geometry[is_main]), PIXEL_M)
    print(f"rivers + roads    {time.time() - started:5.0f} s")

    cx, cy = grid.cell_centres()
    cells = {
        "x": cx,
        "y": cy,
        "land_share": block_reduce(land.astype("float32"), BLOCK),
        "elevation": block_reduce(elevation, BLOCK),
        "elevation_range": block_reduce(elevation, BLOCK, np.max)
        - block_reduce(elevation, BLOCK, np.min),
        "slope": block_reduce(slope, BLOCK),
        "flat_share": block_reduce((slope < FLAT_SLOPE_DEG).astype("float32"), BLOCK),
        "prominence": block_reduce(prom, BLOCK, np.max),
        "dist_sea_km": block_reduce(dist_sea, BLOCK, np.min) / 1000,
        "dist_river_km": block_reduce(dist_river, BLOCK, np.min) / 1000,
        "dist_stream_km": block_reduce(dist_stream, BLOCK, np.min) / 1000,
        "dist_big_river_km": block_reduce(dist_big_river, BLOCK, np.min) / 1000,
        "dist_road_km": block_reduce(dist_road, BLOCK, np.min) / 1000,
        "dist_main_road_km": block_reduce(dist_main_road, BLOCK, np.min) / 1000,
        "n_settlements": count_in_cells(grid, settlements["x"].values, settlements["y"].values),
        "n_cities": count_in_cells(
            grid,
            settlements.loc[settlements["is_major"], "x"].values,
            settlements.loc[settlements["is_major"], "y"].values,
        ),
    }
    table = pd.DataFrame({name: values.ravel() for name, values in cells.items()})
    row_idx, col_idx = np.indices(grid.cells_shape)
    table.insert(0, "row", row_idx.ravel())
    table.insert(1, "col", col_idx.ravel())

    # Keep cells whose centre is in the study area. Coastal sites can sit
    # in a cell whose centre is just offshore, so also keep any cell that
    # holds a settlement.
    centres = gpd.GeoSeries(gpd.points_from_xy(table["x"], table["y"]), crs=AEGEAN_CRS)
    zone = area.buffer(2_000).iloc[0]
    candidate = centres.within(zone.envelope).values
    inside = np.zeros(len(table), dtype=bool)
    inside[candidate] = centres[candidate].within(area.iloc[0]).values
    keep = inside | (table["n_settlements"] > 0).values
    table = table[keep].reset_index(drop=True)
    table["sea_cell"] = ~inside[keep]

    table.to_parquet(PROCESSED_DIR / "grid.parquet")
    report = {
        "cells": len(table),
        "cells_with_settlement": int((table["n_settlements"] > 0).sum()),
        "cells_with_city": int((table["n_cities"] > 0).sum()),
        "settlements_counted": int(table["n_settlements"].sum()),
        "cities_counted": int(table["n_cities"].sum()),
        "seconds": round(time.time() - started),
    }
    (PROCESSED_DIR / "grid_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    for key, value in build().items():
        print(f"{key:25s} {value:>10,}")
