import json

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod

import web_map as W

GEOD = Geod(ellps="WGS84")


def _side_km(corners):
    (lat1, lon1), (lat2, lon2) = corners[0], corners[1]
    return GEOD.inv(lon1, lat1, lon2, lat2)[2] / 1000


def test_suitability_squares_average_and_mark():
    # Two 10 km squares side by side, one cell row deep.
    col = np.arange(20)
    suit = pd.DataFrame({"row": 0, "col": col, "x": (col + 0.5) * 1000, "y": -500.0,
                         "score": [20.0] * 10 + [80.0] * 10})
    candidates = pd.DataFrame({"row": [0], "col": [13]})
    squares = W.suitability_squares(suit, candidates, "score")
    assert [(q["s"], q["c"]) for q in squares] == [(20, 0), (80, 1)]
    assert squares[0]["p"][1] == squares[1]["p"][0]  # they share an edge
    assert _side_km(squares[0]["p"]) == pytest.approx(10, abs=0.2)


def test_lost_stations_skip_bad_miles_and_sort():
    lost = pd.DataFrame({
        "name": ["A", "B", "C"], "book": "x", "neighbours": "P 5 mi; Q 6 mi; R 9 mi",
        "miles_ok": [True, True, False], "area_50": 1, "area_90": 2,
        "best_square": [0.2, 0.6, 0.9], "anchors": "[[0, 0, 5], [9000, 0, 6]]"})
    squares = pd.DataFrame({"name": ["A", "B", "B"], "row": 0, "col": [0, 1, 2],
                            "prob": [0.2, 0.6, 0.001]})
    out = W.lost_stations(lost, squares)
    assert [s["name"] for s in out] == ["B", "A"]
    assert len(out[0]["squares"]) == 1  # the 0.1% square is dropped
    assert [n[2] for n in out[0]["neighbours"]] == ["P 5 mi", "Q 6 mi"]


def test_published_predictions_are_never_finer_than_10_km():
    data = json.loads(W.OUT_FILE.read_text(encoding="utf-8"))
    assert set(data) == {"squares", "sites", "stations"}
    for q in data["squares"]:
        assert set(q) == {"p", "s", "c"}
    for station in data["stations"]:
        assert set(station) == {"name", "book", "area50", "area90", "squares", "neighbours"}
        for q in station["squares"]:
            assert set(q) == {"p", "prob"}
    shapes = data["squares"] + [q for s in data["stations"] for q in s["squares"]]
    assert min(_side_km(q["p"]) for q in shapes) > 9.5
