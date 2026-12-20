import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import sites


@pytest.mark.parametrize(
    "value, expected",
    [
        ("settlement", True),
        ("settlement, port", True),
        ("temple-2, settlement", True),
        ("settlement-modern", False),
        ("fort", False),
        (np.nan, False),
    ],
)
def test_is_settlement(value, expected):
    assert sites.is_settlement(value) is expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ("archaic,classical", True),
        ("roman-middle-east", True),
        ("hellenistic-roman-early-empire", True),
        ("late-antique", True),
        ("neolithic-eastern-med,2nd-millenium-bce", False),
        ("mediaeval-byzantine,modern", False),
        (None, False),
    ],
)
def test_is_greco_roman(value, expected):
    assert sites.is_greco_roman(value) is expected


def test_is_major_reads_dare_tag():
    assert sites.is_major("dare:ancient=1, dare:major=1")
    assert not sites.is_major("dare:major=0, dare:ancient=1")
    assert not sites.is_major(np.nan)


def test_period_flags():
    flags = sites.period_flags("classical,hellenistic-republican,roman-middle-east")
    assert flags == {
        "archaic": False,
        "classical": True,
        "hellenistic": True,
        "roman": True,
        "late_antique": False,
    }


def _places(**overrides):
    row = {
        "id": 1,
        "title": "Testopolis",
        "featureTypes": "settlement",
        "timePeriodsKeys": "classical,roman",
        "locationPrecision": "precise",
        "reprLat": 38.0,
        "reprLong": 25.0,
        "tags": "dare:major=1",
        "minDate": -480.0,
        "maxDate": 300.0,
        "description": "A test city.",
    }
    row.update(overrides)
    return pd.DataFrame([row])


@pytest.mark.parametrize(
    "overrides, kept",
    [
        ({}, True),
        ({"locationPrecision": "related"}, True),
        ({"locationPrecision": "rough"}, False),
        ({"locationPrecision": "unlocated", "reprLat": np.nan, "reprLong": np.nan}, False),
        ({"featureTypes": "sanctuary"}, False),
        ({"timePeriodsKeys": "mediaeval-byzantine"}, False),
    ],
)
def test_select_settlements(overrides, kept):
    assert len(sites.select_settlements(_places(**overrides))) == int(kept)


def test_tidy_columns_and_flags():
    out = sites.tidy(_places())
    assert out.loc[0, "pleiades_id"] == 1
    assert bool(out.loc[0, "is_major"]) is True
    assert bool(out.loc[0, "classical"]) is True
    assert bool(out.loc[0, "archaic"]) is False


def test_clip_to_area_keeps_points_near_the_coast():
    area = gpd.GeoSeries([box(24.0, 37.0, 26.0, 39.0)], crs=sites.WGS84)
    df = pd.DataFrame(
        {
            "title": ["inside", "just offshore", "far away"],
            # 26.01 E is about 0.9 km east of the box edge at 38 N
            "lon": [25.0, 26.01, 28.0],
            "lat": [38.0, 38.0, 38.0],
        }
    )
    kept = sites.clip_to_area(df, area, tolerance_m=2_000)
    assert kept["title"].tolist() == ["inside", "just offshore"]
    assert {"x", "y"} <= set(kept.columns)
