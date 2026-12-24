"""Export the data behind the interactive map (docs/index.html).

Everything predicted is written as 10 km squares only, never as points, so
the public file cannot be used to find an unexcavated site. Known places are
already public in Pleiades and keep their coordinates.

Run ``python src/web_map.py`` after ``bias.py`` and ``lost_places.py``.
"""

from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
from pyproj import Transformer

from landscape import CELL_M
from sites import AEGEAN_CRS, PROCESSED_DIR, ROOT, WGS84

OUT_FILE = ROOT / "docs" / "data.json"
SQUARE_CELLS = 10  # cells per side of a published square
SQUARE_M = SQUARE_CELLS * CELL_M
MIN_SQUARE_PROB = 0.01
TO_LONLAT = Transformer.from_crs(AEGEAN_CRS, WGS84, always_xy=True)


def lat_lon(x: float, y: float) -> list[float]:
    lon, lat = TO_LONLAT.transform(x, y)
    return [round(lat, 4), round(lon, 4)]


def square_corners(xmin: float, ymin: float) -> list[list[float]]:
    """Corners of a 10 km square as [lat, lon]."""
    xmax, ymax = xmin + SQUARE_M, ymin + SQUARE_M
    return [lat_lon(xmin, ymin), lat_lon(xmax, ymin), lat_lon(xmax, ymax), lat_lon(xmin, ymax)]


def suitability_squares(suit: pd.DataFrame, candidates: pd.DataFrame, column: str) -> list[dict]:
    """Mean suitability per square, and whether it holds a candidate cell."""
    land = suit[suit[column].notna()].copy()
    land["R"], land["C"] = land["row"] // SQUARE_CELLS, land["col"] // SQUARE_CELLS
    # Map coordinates of cell (row 0, col 0)'s outer corner.
    x0 = (land["x"] - (land["col"] + 0.5) * CELL_M).iloc[0]
    y0 = (land["y"] + (land["row"] + 0.5) * CELL_M).iloc[0]
    marked = set(zip(candidates["row"] // SQUARE_CELLS, candidates["col"] // SQUARE_CELLS))
    return [
        {"p": square_corners(x0 + c * SQUARE_M, y0 - (r + 1) * SQUARE_M),
         "s": round(float(value)), "c": int((r, c) in marked)}
        for (r, c), value in land.groupby(["R", "C"])[column].mean().items()
    ]


def known_sites(settlements: pd.DataFrame) -> list[list]:
    """[lat, lon, name, Pleiades id, is major city]"""
    return [
        [round(s.lat, 4), round(s.lon, 4), s.title, int(s.pleiades_id), int(s.is_major)]
        for s in settlements.itertuples()
    ]


def lost_stations(lost: pd.DataFrame, squares: pd.DataFrame) -> list[dict]:
    """Stations whose miles make sense, most certain first."""
    out = []
    for row in lost[lost["miles_ok"]].sort_values("best_square", ascending=False).itertuples():
        own = squares[(squares["name"] == row.name) & (squares["prob"] >= MIN_SQUARE_PROB)]
        neighbours = [part.strip() for part in row.neighbours.split(";")]
        out.append({
            "name": row.name, "book": row.book,
            "area50": int(row.area_50), "area90": int(row.area_90),
            "squares": [{"p": square_corners(s.col * SQUARE_M, s.row * SQUARE_M),
                         "prob": round(float(s.prob), 3)} for s in own.itertuples()],
            "neighbours": [[*lat_lon(x, y), name]
                           for (x, y, _), name in zip(json.loads(row.anchors), neighbours)],
        })
    return out


def main() -> None:
    suit = pd.read_parquet(PROCESSED_DIR / "suitability_by_background.parquet")
    data = {
        "squares": suitability_squares(
            suit, pd.read_parquet(PROCESSED_DIR / "robust_candidates.parquet"), "suit_density"),
        "sites": known_sites(gpd.read_parquet(PROCESSED_DIR / "settlements.parquet")),
        "stations": lost_stations(
            pd.read_csv(PROCESSED_DIR / "lost_places.csv"),
            pd.read_parquet(PROCESSED_DIR / "lost_places_squares.parquet")),
    }
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(data['squares']):,} squares ({sum(s['c'] for s in data['squares'])} with a candidate), "
          f"{len(data['sites']):,} sites, {len(data['stations'])} stations, "
          f"{OUT_FILE.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
