"""How strongly do known cities cluster along each kind of Roman road?

Itiner-e marks every road section as Certain (archaeologically attested),
Conjectured or Hypothetical. If roads were a clean signal of where ancient
people chose to settle, cities should sit near both kinds alike. "Lift" is
the share of city cells within ``km`` of a road divided by the same share
for all land cells: 1 means no attraction.

Run ``python src/road_bias.py`` after ``landscape.py``.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

import landscape as L
from sites import PROCESSED_DIR


def lift(near_road_target: np.ndarray, near_road_land: np.ndarray) -> float:
    """Share of target cells near a road over share of land cells near one."""
    return float(np.mean(near_road_target) / np.mean(near_road_land))


def main() -> pd.DataFrame:
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet").geometry
    grid = L.RasterGrid.around(tuple(area.total_bounds))
    bbox = (19.0, 34.0, 31.5, 42.5)
    roads = L.load_roads(L.RAW_DIR / "itinere_roads.gpkg", bbox)
    cells = pd.read_parquet(PROCESSED_DIR / "grid.parquet")
    land = cells[~cells["sea_cell"]]
    cities = cells[cells["n_cities"] > 0]
    others = cells[(cells["n_settlements"] > 0) & (cells["n_cities"] == 0)]

    rows = []
    for status in ("Certain", "Conjectured"):
        subset = roads[roads["Segment_s"] == status]
        dist = L.distance_to(L.lines_mask(grid, subset.geometry), L.PIXEL_M)
        cell_km = L.block_reduce(dist, L.BLOCK, np.min) / 1000

        def near(t: pd.DataFrame, km: float = 1.0) -> np.ndarray:
            return cell_km[t["row"], t["col"]] <= km

        rows.append(
            {
                "road_status": status,
                "km_of_road": round(subset.geometry.length.sum() / 1000),
                "land_within_1km": round(float(near(land).mean()), 3),
                "cities_within_1km": round(float(near(cities).mean()), 3),
                "city_lift": round(lift(near(cities), near(land)), 1),
                "smaller_settlement_lift": round(lift(near(others), near(land)), 1),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(PROCESSED_DIR / "road_bias.csv", index=False)
    return table


if __name__ == "__main__":
    print(main().to_string(index=False))
