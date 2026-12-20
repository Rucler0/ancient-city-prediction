"""Turn the raw Pleiades gazetteer into a clean table of ancient settlements
in the study area.

Study design (decided at the start of the project):
* period  - Greek and Roman: Archaic to Late Antique (about 750 BC - AD 640)
* region  - pilot area: Greece plus western Anatolia (Turkey west of 31 E)
* places  - settlements only, with a known location

Pleiades has no "city" flag. It does carry the DARE tag ``dare:major=1``,
which marks the larger towns drawn with a bigger symbol in the Barrington
Atlas. We keep every settlement and flag those as ``is_major``, so the model
can be trained on either definition.

Run ``python src/sites.py`` to write ``data/processed/settlements.parquet``.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Equal-area projection centred on the Aegean, so distances and areas in
# metres are accurate across the whole study area.
AEGEAN_CRS = "+proj=laea +lat_0=38 +lon_0=25 +datum=WGS84 +units=m +no_defs"
WGS84 = "EPSG:4326"

COUNTRIES = ("Greece", "Turkey")
EAST_LIMIT_LON = 31.0
# Coastal sites often sit just outside a 1:10m coastline.
COAST_TOLERANCE_M = 2_000

# "precise" points come from a surveyed feature; "related" points are derived
# from the place's own sub-features (Athens = Acropolis, Agora, ...). Both are
# good enough for a 1 km grid. "rough" and "unlocated" are not.
USABLE_PRECISION = ("precise", "related")

# Pleiades period keys for Archaic .. Late Antique, including the regional
# variants (e.g. "roman-middle-east", "hellenistic-roman-early-empire").
GRECO_ROMAN_PERIODS = re.compile(r"archaic|classical|hellenistic|roman|late-antique")


def split_list(value: object) -> list[str]:
    """Split a Pleiades comma separated field into clean tokens."""
    if not isinstance(value, str):
        return []
    return [token.strip() for token in value.split(",") if token.strip()]


def is_settlement(feature_types: object) -> bool:
    """True if ``settlement`` is one of the feature types.

    ``settlement-modern`` alone does not count: it marks a modern town.
    """
    return "settlement" in split_list(feature_types)


def is_greco_roman(period_keys: object) -> bool:
    """True if any attested period falls in Archaic .. Late Antique."""
    return any(GRECO_ROMAN_PERIODS.search(key) for key in split_list(period_keys))


def is_major(tags: object) -> bool:
    """True for places tagged as a major settlement by DARE / Barrington."""
    return "dare:major=1" in split_list(tags)


def period_flags(period_keys: object) -> dict[str, bool]:
    """Which broad periods a place is attested in."""
    keys = split_list(period_keys)
    return {
        "archaic": any(k.startswith("archaic") for k in keys),
        "classical": any(k.startswith("classical") for k in keys),
        "hellenistic": any("hellenistic" in k for k in keys),
        "roman": any(k.startswith("roman") or "-roman" in k for k in keys),
        "late_antique": any("late-antique" in k for k in keys),
    }


def load_places(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or RAW_DIR / "pleiades-places.csv.gz", low_memory=False)


def load_study_area(path: Path | None = None) -> gpd.GeoSeries:
    """Greece plus Turkey west of ``EAST_LIMIT_LON`` as one polygon (WGS84)."""
    path = path or RAW_DIR / "ne_10m_admin_0_countries.zip"
    countries = gpd.read_file(f"zip://{path}")
    selected = countries[countries["ADMIN"].isin(COUNTRIES)]
    clip = box(-180, -90, EAST_LIMIT_LON, 90)
    area = selected.geometry.union_all().intersection(clip)
    return gpd.GeoSeries([area], crs=WGS84)


def select_settlements(places: pd.DataFrame) -> pd.DataFrame:
    """Greek/Roman settlements with a usable location (any region)."""
    mask = (
        places["featureTypes"].map(is_settlement)
        & places["timePeriodsKeys"].map(is_greco_roman)
        & places["locationPrecision"].isin(USABLE_PRECISION)
        & places["reprLat"].notna()
        & places["reprLong"].notna()
    )
    return places.loc[mask]


def tidy(places: pd.DataFrame) -> pd.DataFrame:
    """Keep the useful columns with readable names."""
    out = pd.DataFrame(
        {
            "pleiades_id": places["id"].astype("int64"),
            "title": places["title"],
            "lat": places["reprLat"].astype("float64"),
            "lon": places["reprLong"].astype("float64"),
            "is_major": places["tags"].map(is_major),
            "location_precision": places["locationPrecision"],
            "feature_types": places["featureTypes"],
            "min_date": places["minDate"],
            "max_date": places["maxDate"],
            "description": places["description"],
        },
        index=places.index,
    )
    flags = pd.DataFrame(
        places["timePeriodsKeys"].map(period_flags).tolist(), index=places.index
    )
    return pd.concat([out, flags], axis=1).reset_index(drop=True)


def clip_to_area(
    df: pd.DataFrame, area: gpd.GeoSeries, tolerance_m: float = COAST_TOLERANCE_M
) -> gpd.GeoDataFrame:
    """Keep points inside ``area`` (or within ``tolerance_m`` of it)."""
    points = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs=WGS84
    ).to_crs(AEGEAN_CRS)
    zone = area.to_crs(AEGEAN_CRS).buffer(tolerance_m).iloc[0]
    inside = points[points.within(zone)].copy()
    inside["x"] = inside.geometry.x
    inside["y"] = inside.geometry.y
    return inside.reset_index(drop=True)


def build() -> dict[str, int]:
    places = load_places()
    area = load_study_area()

    settlements = select_settlements(places)
    in_area = clip_to_area(tidy(settlements), area)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    in_area.to_parquet(PROCESSED_DIR / "settlements.parquet")
    area.to_crs(AEGEAN_CRS).to_frame("geometry").to_parquet(PROCESSED_DIR / "study_area.parquet")

    report = {
        "pleiades_places": len(places),
        "greco_roman_located_settlements_worldwide": len(settlements),
        "settlements_in_study_area": len(in_area),
        "major_settlements_in_study_area": int(in_area["is_major"].sum()),
        "study_area_km2": round(area.to_crs(AEGEAN_CRS).area.iloc[0] / 1e6),
    }
    (PROCESSED_DIR / "sites_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    for key, value in build().items():
        print(f"{key:45s} {value:>10,}")
