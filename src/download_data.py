"""Download the raw data used by the project.

Sources (all open, see the README for full credits):
* Pleiades gazetteer of ancient places (CC BY 3.0), one pinned daily dump
* Natural Earth 1:10m country borders (public domain)
* Copernicus DEM GLO-90 elevation tiles (free, attribution required)
* HydroRIVERS v1.0 river network, Europe and Middle East region (CC BY 4.0)
* Itiner-e static version 2024, roads of the Roman Empire (CC BY 4.0)
* Roman Itineraries, stops and miles of the ancient road books (CC BY-SA 4.0),
  one pinned commit

Usage:
    python src/download_data.py            # download missing files
    python src/download_data.py --force    # download everything again
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

PLEIADES_DATE = "20261220"
PLEIADES_URL = "https://atlantides.org/downloads/pleiades/dumps/pleiades-{table}-{date}.csv.gz"
PLEIADES_TABLES = ("places", "locations", "names")

NATURAL_EARTH_URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
HYDRORIVERS_URL = "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_eu_shp.zip"
ITINERE_URL = "https://zenodo.org/api/records/17122148/files/itinere_roads.gpkg/content"

ITINERARIES_URL = (
    "https://raw.githubusercontent.com/winchesterrtt-sudo/Roman_Itineraries/"
    "0b6218f16d7c43e1d4b7a86e1bbcbcdbe6b17fed/data/itineraries.json"
)

# Copernicus GLO-90 is published as 1 x 1 degree tiles named after their
# south-west corner. Tiles that are all sea do not exist (HTTP 404).
DEM_URL = (
    "https://copernicus-dem-90m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_30_{lat}_00_{lon}_00_DEM/Copernicus_DSM_COG_30_{lat}_00_{lon}_00_DEM.tif"
)
# Study area bounding box (Greece + Turkey west of 31 E), whole degrees.
DEM_LAT_RANGE = range(34, 42)  # tiles N34 .. N41 cover 34 - 42 N
DEM_LON_RANGE = range(19, 31)  # tiles E019 .. E030 cover 19 - 31 E

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def pleiades_files(date: str = PLEIADES_DATE) -> dict[str, str]:
    """Map local file name -> download URL for the pinned Pleiades snapshot."""
    return {
        f"pleiades-{table}.csv.gz": PLEIADES_URL.format(table=table, date=date)
        for table in PLEIADES_TABLES
    }


def dem_tile_name(lat: int, lon: int) -> tuple[str, str]:
    """Copernicus tile codes for the tile whose south-west corner is (lat, lon)."""
    lat_code = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
    lon_code = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
    return lat_code, lon_code


def dem_files() -> dict[str, str]:
    files = {}
    for lat in DEM_LAT_RANGE:
        for lon in DEM_LON_RANGE:
            lat_code, lon_code = dem_tile_name(lat, lon)
            files[f"dem/{lat_code}_{lon_code}.tif"] = DEM_URL.format(lat=lat_code, lon=lon_code)
    return files


def all_files() -> dict[str, str]:
    """Every raw file the project needs: local path (under data/raw) -> URL."""
    files = pleiades_files()
    files["ne_10m_admin_0_countries.zip"] = NATURAL_EARTH_URL
    files["HydroRIVERS_v10_eu_shp.zip"] = HYDRORIVERS_URL
    files["itinere_roads.gpkg"] = ITINERE_URL
    files["itineraries.json"] = ITINERARIES_URL
    files.update(dem_files())
    return files


def download(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` via a temporary file, so a broken
    download never leaves a half-written file behind."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ancient-city-prediction"})
    with urllib.request.urlopen(request, timeout=300) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 16):
            out.write(chunk)
    tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download files that already exist")
    args = parser.parse_args(argv)

    # Sea-only DEM tiles are remembered so later runs do not ask again.
    sea_tiles_file = RAW_DIR / "dem" / "sea_tiles.txt"
    sea_tiles = set(sea_tiles_file.read_text().split()) if sea_tiles_file.exists() else set()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in all_files().items():
        target = RAW_DIR / name
        if (target.exists() or name in sea_tiles) and not args.force:
            continue
        try:
            download(url, target)
        except urllib.error.HTTPError as exc:
            if name.startswith("dem/") and exc.code in (403, 404):
                sea_tiles.add(name)
                continue
            raise
        print(f"saved  {name} ({target.stat().st_size / 1e6:.1f} MB)")

    if sea_tiles:
        sea_tiles_file.parent.mkdir(parents=True, exist_ok=True)
        sea_tiles_file.write_text("\n".join(sorted(sea_tiles)) + "\n")
    print(f"done   ({len(sea_tiles)} DEM tiles are sea only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
