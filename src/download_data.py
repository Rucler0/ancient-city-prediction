"""Download the raw data used by the project.

Pleiades (https://pleiades.stoa.org) publishes daily CSV dumps of its
gazetteer of ancient places under CC BY 3.0. We pin one dated snapshot so
the analysis is reproducible. Country borders come from Natural Earth.

Usage:
    python src/download_data.py            # download missing files
    python src/download_data.py --force    # download everything again
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

PLEIADES_DATE = "20261220"
PLEIADES_URL = "https://atlantides.org/downloads/pleiades/dumps/pleiades-{table}-{date}.csv.gz"
PLEIADES_TABLES = ("places", "locations", "names")

# Natural Earth 1:10m country borders (public domain), used to cut the study area.
NATURAL_EARTH_URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def pleiades_files(date: str = PLEIADES_DATE) -> dict[str, str]:
    """Map local file name -> download URL for the pinned Pleiades snapshot."""
    return {
        f"pleiades-{table}.csv.gz": PLEIADES_URL.format(table=table, date=date)
        for table in PLEIADES_TABLES
    }


def all_files() -> dict[str, str]:
    """Every raw file the project needs: local file name -> URL."""
    files = pleiades_files()
    files["ne_10m_admin_0_countries.zip"] = NATURAL_EARTH_URL
    return files


def download(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` via a temporary file, so a broken
    download never leaves a half-written file behind."""
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ancient-city-prediction"})
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 16):
            out.write(chunk)
    tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download files that already exist")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in all_files().items():
        target = RAW_DIR / name
        if target.exists() and not args.force:
            print(f"skip   {name} (already downloaded)")
            continue
        print(f"fetch  {name} <- {url}")
        download(url, target)
        print(f"saved  {name} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
