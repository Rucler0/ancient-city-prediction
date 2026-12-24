"""Where could the lost stations of the Roman road books be?

The Antonine and Bordeaux Itineraries and the Peutinger Map list road
stations with the miles between them. Some stations have never been located,
but their neighbours have. For such a station every 1 km land cell gets a
score made of two parts (Bayes' rule):

* route evidence    - roads run roughly straight between neighbours, so the
  station should be near the straight line, at the point the miles give. How
  far real stations stray from that point is learned from known stations
  OUTSIDE the study area, so nothing is fitted on the test stations.
  (A simpler version that only compares distances is kept for comparison.)
* landscape prior   - the terrain-and-water model, always fitted without the
  100 km block being scored.

Roman roads from Itiner-e are not used on purpose: they were drawn through
the known stations, so they would leak the answer into the test.

The method is tested by hiding stations whose place is known. The main score
is the *search area*: how many km2 would you walk, best cell first, before
reaching the true place?

Run ``python src/lost_places.py`` after ``model.py``.
"""

from __future__ import annotations

import heapq
import json
import re
import unicodedata
from collections import defaultdict
from statistics import median

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import stats
from sklearn.base import clone

import model as M
from bias import block_folds
from sites import AEGEAN_CRS, PROCESSED_DIR, RAW_DIR, WGS84, load_places

ROMAN_MILE_KM = 1.48
ANTONINE_LAND, BORDEAUX, PEUTINGER = 0, 3, 4
BOOKS = {ANTONINE_LAND: "Antonine Itinerary", BORDEAUX: "Bordeaux Itinerary",
         PEUTINGER: "Peutinger Map"}
UNIT_MILES = 1
PLACED, DOUBTFUL, NOT_PLACED = 0, 1, 2
FINAL_METHOD = "route + settlement model"  # road stations were mostly small places
# Entries that name a river crossing or a district, not a town.
NOT_TOWNS = {"Achelou fluvium", "Euenno", "Strymon", "Phocide"}
# Same stop under different spellings: the same place in the road order, about
# the same miles from Brendice. This grouping is my reading, not a source's.
SPELLINGS = {"Micolito": "Milolito", "Melalico": "Milolito"}
PUBLISH_KM = 10  # published maps show 10 km squares only
MAX_MILES = 80  # farther anchors say little about a 1 km cell
OUTLIER_SHARE = 0.05  # chance that a copied number is simply wrong


# --------------------------------------------------------------------------
# Itineraries as a graph
# --------------------------------------------------------------------------


def fold_name(name: str) -> str:
    """Lower-case ASCII letters only, with Latin u/v and i/j merged."""
    text = unicodedata.normalize("NFD", str(name).lower())
    return re.sub(r"[^a-z]", "", text).replace("v", "u").replace("j", "i")


def _miles(value: object) -> float | None:
    try:
        miles = float(value)
    except (TypeError, ValueError):
        return None
    return miles if miles > 0 else None


def build_graph(stops: list, links: list) -> dict[int, list[tuple[int, float]]]:
    """Stop index -> [(neighbour index, miles)] for the three road books."""
    graph: dict[int, list[tuple[int, float]]] = defaultdict(list)

    def add(a: int, b: int, value: object) -> None:
        miles = _miles(value)
        if miles is not None:
            graph[a].append((b, miles))
            graph[b].append((a, miles))

    for i in range(1, len(stops)):
        before, stop = stops[i - 1], stops[i]
        same_road = before[0] == stop[0] and before[1] == stop[1]
        if stop[0] in (ANTONINE_LAND, BORDEAUX) and same_road and stop[6] == UNIT_MILES:
            add(i - 1, i, stop[5])
    for a, b, miles, *_ in links:
        add(a, b, miles)
    return graph


def find_anchors(
    start: int, graph: dict, stops: list, hidden_place: int | None = None
) -> dict[int, float]:
    """Nearest located stations along the road: place index -> miles.

    Walks through unlocated (or hidden) stops, adding up the miles, and
    stops at the first located station in each direction.
    """
    found: dict[int, float] = {}
    done = set()
    queue = [(0.0, start)]
    while queue:
        miles, node = heapq.heappop(queue)
        if node in done or miles > MAX_MILES:
            continue
        done.add(node)
        place = stops[node][8]
        located = stops[node][7] == PLACED and place is not None and place != hidden_place
        if node != start and located:
            found.setdefault(place, miles)
            continue
        for neighbour, step in graph.get(node, []):
            if neighbour not in done:
                heapq.heappush(queue, (miles + step, neighbour))
    return found


def merge_anchors(anchor_sets: list[dict[int, float]]) -> dict[int, float]:
    """One value per anchor. The books copy each other, so the same leg in
    two books is one piece of evidence, not two."""
    values = defaultdict(list)
    for anchors in anchor_sets:
        for place, miles in anchors.items():
            values[place].append(miles)
    return {place: median(miles) for place, miles in values.items()}


# --------------------------------------------------------------------------
# Distance evidence
# --------------------------------------------------------------------------


def fit_ratio(log_ratio: np.ndarray) -> tuple[float, float, float]:
    """Student t for log(straight-line km / text km)."""
    df, loc, scale = stats.t.fit(log_ratio)
    return float(df), float(loc), float(scale)


def distance_loglik(
    cell_xy: np.ndarray, anchors: list[tuple[float, float, float]], ratio: tuple
) -> np.ndarray:
    """Log-likelihood of the text miles for a station at each cell."""
    df, loc, scale = ratio
    total = np.zeros(len(cell_xy))
    for x, y, miles in anchors:
        km = np.hypot(cell_xy[:, 0] - x, cell_xy[:, 1] - y) / 1000
        log_ratio = np.log(np.maximum(km, 0.5) / (miles * ROMAN_MILE_KM))
        good = stats.t.pdf(log_ratio, df, loc, scale)
        # A wrong numeral could be anything over about two e-folds.
        total += np.log((1 - OUTLIER_SHARE) * good + OUTLIER_SHARE * 0.25)
    return total


def posterior(log_score: np.ndarray) -> np.ndarray:
    p = np.exp(log_score - log_score.max())
    return p / p.sum()


def search_area(score: np.ndarray, true_cell: int) -> float:
    """km2 (= cells) visited best-first until the true cell; ties count half."""
    truth = score[true_cell]
    return float((score > truth).sum() + ((score == truth).sum() + 1) / 2)


def credible_mask(prob: np.ndarray, share: float) -> np.ndarray:
    """Smallest set of cells holding ``share`` of the probability."""
    order = np.argsort(-prob)
    n = int(np.searchsorted(np.cumsum(prob[order]), share)) + 1
    mask = np.zeros(len(prob), dtype=bool)
    mask[order[:n]] = True
    return mask


def route_frame(anchors: list[tuple[float, float, float]]) -> tuple:
    """Expected point, unit vector along the road and length scale (metres).

    The scale is that of a Brownian bridge: a road can stray most halfway
    between two fixed points and hardly at all next to one of them.
    """
    (x1, y1, m1), (x2, y2, m2) = sorted(anchors, key=lambda a: a[2])[:2]
    along = np.array([x2 - x1, y2 - y1])
    length = np.hypot(*along)
    along = along / length if length > 0 else np.array([1.0, 0.0])
    t = m1 / (m1 + m2)
    scale = (m1 + m2) * ROMAN_MILE_KM * 1000 * np.sqrt(t * (1 - t))
    return straight_line_guess(anchors), along, scale


def route_residual(xy: np.ndarray, anchors: list) -> tuple[np.ndarray, np.ndarray]:
    """Offsets along and across the road, in units of the route scale."""
    guess, along, scale = route_frame(anchors)
    delta = np.atleast_2d(xy) - guess
    return delta @ along / scale, delta @ np.array([-along[1], along[0]]) / scale


def fit_route(cases: list[dict]) -> tuple[tuple, tuple]:
    """Student t (centred on 0) for the offsets along and across the road."""
    res = np.array([np.ravel(route_residual(c["truth"], c["anchors"])) for c in cases])
    return tuple(tuple(map(float, stats.t.fit(res[:, i], floc=0))) for i in (0, 1))


def route_loglik(cell_xy: np.ndarray, anchors: list, shape: tuple, ratio: tuple) -> np.ndarray:
    """Log-likelihood of each cell: route shape from the two nearest anchors,
    plain distance evidence from any further ones."""
    a, b = route_residual(cell_xy, anchors)
    total = stats.t.logpdf(a, *shape[0]) + stats.t.logpdf(b, *shape[1])
    further = sorted(anchors, key=lambda x: x[2])[2:]
    return total + distance_loglik(cell_xy, further, ratio) if further else total


def straight_line_guess(anchors: list[tuple[float, float, float]]) -> np.ndarray:
    """Baseline: go along the straight line between the two nearest anchors
    in proportion to the miles."""
    (x1, y1, m1), (x2, y2, m2) = sorted(anchors, key=lambda a: a[2])[:2]
    t = m1 / (m1 + m2)
    return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])


# --------------------------------------------------------------------------
# Landscape prior
# --------------------------------------------------------------------------


def out_of_block_prior(grid: pd.DataFrame, target: str, seed: int = M.SEED) -> np.ndarray:
    """Log density ratio (sites : land) per cell, from a model that never saw
    the cell's own 100 km block."""
    folds = block_folds(grid, M.N_FOLDS, seed)
    is_site = (grid[target] > 0).to_numpy()
    rng = np.random.default_rng(seed)
    land = np.flatnonzero(~is_site & ~grid["sea_cell"].to_numpy())
    background = rng.choice(land, size=min(M.N_BACKGROUND, len(land)), replace=False)
    model = M.make_models(M.FEATURE_SETS["landscape"])["lightgbm"]
    out = np.zeros(len(grid))
    for k in range(M.N_FOLDS):
        rows = np.concatenate([np.flatnonzero(is_site), background])
        rows = rows[folds[rows] != k]
        fitted = clone(model).fit(grid.iloc[rows], is_site[rows].astype(int))
        test = folds == k
        p = np.clip(fitted.predict_proba(grid.iloc[np.flatnonzero(test)])[:, 1], 1e-4, 1 - 1e-4)
        out[test] = np.log(p / (1 - p))  # classes are balanced, so odds = density ratio
    return out


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------


class Atlas:
    """The itineraries, their graph and projected place coordinates."""

    def __init__(self, data: dict):
        self.stops, self.places = data["stops"], data["places"]
        self.graph = build_graph(self.stops, data["links"])
        to_xy = Transformer.from_crs(WGS84, AEGEAN_CRS, always_xy=True)
        x, y = to_xy.transform([p[5] for p in self.places], [p[4] for p in self.places])
        self.xy = np.column_stack([x, y])
        self.precise = np.array([p[7] in ("High", "Medium") for p in self.places])

    def anchor_points(self, anchors: dict[int, float]) -> list[tuple[float, float, float]]:
        return [(*self.xy[p], miles) for p, miles in anchors.items() if self.precise[p]]

    def ratio_pairs(self) -> pd.DataFrame:
        """Known neighbours: text miles and straight-line km (true geodesic)."""
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
        seen = defaultdict(list)
        for a, edges in self.graph.items():
            for b, miles in edges:
                sa, sb = self.stops[a], self.stops[b]
                if a < b and sa[7] == sb[7] == PLACED and sa[8] != sb[8]:
                    if self.precise[sa[8]] and self.precise[sb[8]]:
                        seen[tuple(sorted((sa[8], sb[8])))].append(miles)
        rows = []
        for (p, q), miles in seen.items():
            P, Q = self.places[p], self.places[q]
            km = geod.inv(P[5], P[4], Q[5], Q[4])[2] / 1000
            rows.append({"p": p, "q": q, "miles": median(miles), "km": max(km, 0.5)})
        pairs = pd.DataFrame(rows)
        pairs["log_ratio"] = np.log(pairs["km"] / (pairs["miles"] * ROMAN_MILE_KM))
        return pairs


def hidden_station_cases(
    atlas: Atlas, inside: np.ndarray, near: np.ndarray | None = None
) -> list[dict]:
    """Known stations in ``inside`` with at least two located anchors, none
    of them in ``near``."""
    by_place = defaultdict(list)
    for i, stop in enumerate(atlas.stops):
        if stop[0] in BOOKS and stop[7] == PLACED and i in atlas.graph and inside[stop[8]]:
            by_place[stop[8]].append(i)
    cases = []
    for place, nodes in by_place.items():
        if not atlas.precise[place]:
            continue
        anchors = merge_anchors(
            [find_anchors(i, atlas.graph, atlas.stops, hidden_place=place) for i in nodes]
        )
        anchors = {p: m for p, m in anchors.items() if atlas.precise[p]}
        if near is not None and any(near[p] for p in anchors):
            continue
        if len(anchors) >= 2:
            cases.append({"place": place, "name": atlas.places[place][0],
                          "anchor_places": anchors, "anchors": atlas.anchor_points(anchors),
                          "truth": atlas.xy[place]})
    return cases


def lost_station_cases(atlas: Atlas, inside: np.ndarray) -> list[dict]:
    """Unlocated stations whose located anchors include two in the area."""
    found = defaultdict(list)
    for i, stop in enumerate(atlas.stops):
        if stop[0] not in BOOKS or stop[7] != NOT_PLACED or i not in atlas.graph \
                or stop[3] in NOT_TOWNS:
            continue
        anchors = find_anchors(i, atlas.graph, atlas.stops)
        anchors = {p: m for p, m in anchors.items() if atlas.precise[p]}
        if sum(inside[p] for p in anchors) >= 2:
            found[SPELLINGS.get(stop[3], stop[3])].append((BOOKS[stop[0]], anchors))
    cases = []
    for name, entries in found.items():
        anchors = merge_anchors([a for _, a in entries])
        anchors = dict(sorted(anchors.items(), key=lambda item: item[1]))
        cases.append({
            "name": name, "book": " + ".join(sorted({b for b, _ in entries})),
            "anchors": atlas.anchor_points(anchors),
            "anchor_names": "; ".join(
                f"{atlas.places[p][0] or atlas.places[p][1]} {m:g} mi" for p, m in anchors.items()),
        })
    return cases


def pleiades_matches(cases: list[dict]) -> pd.DataFrame:
    """Located Pleiades places that carry exactly the same (folded) name and
    lie within the length of the road section (at least 50 km)."""
    names = pd.read_csv(RAW_DIR / "pleiades-names.csv.gz", low_memory=False)
    places = load_places()
    places = places[places["reprLat"].notna()].set_index("id")
    names["place"] = names["pid"].astype(str).str.extract(r"(\d+)$")[0].astype("int64")
    names = names[names["place"].isin(places.index)]
    spelled = pd.concat([names.set_index("place")[c] for c in ("nameTransliterated", "title")])
    spelled = spelled.dropna().str.split(r"[/,]").explode().map(fold_name)
    to_xy = Transformer.from_crs(WGS84, AEGEAN_CRS, always_xy=True)
    rows = []
    for case in cases:
        ids = sorted(set(spelled.index[spelled == fold_name(case["name"])]))
        guess = straight_line_guess(case["anchors"])
        reach = max(50.0, sum(sorted(a[2] for a in case["anchors"])[:2]) * ROMAN_MILE_KM)
        for i in ids:
            place = places.loc[i]
            x, y = to_xy.transform(place["reprLong"], place["reprLat"])
            if np.hypot(x - guess[0], y - guess[1]) / 1000 <= reach:
                rows.append({"name": case["name"], "pleiades_id": i, "title": place["title"],
                             "precision": place["locationPrecision"], "x": x, "y": y})
    return pd.DataFrame(rows, columns=["name", "pleiades_id", "title", "precision", "x", "y"])


def miles_fit(anchors: list[tuple[float, float, float]]) -> float:
    """Straight line between the two nearest anchors / miles in the text."""
    (x1, y1, m1), (x2, y2, m2) = sorted(anchors, key=lambda a: a[2])[:2]
    return float(np.hypot(x2 - x1, y2 - y1) / 1000 / ((m1 + m2) * ROMAN_MILE_KM))


def outside_cases(atlas: Atlas, inside: np.ndarray) -> list[dict]:
    """The same hidden-station cases, for the rest of the Empire. Each one
    is moved to a local flat map in metres (the Aegean projection would
    distort Britain or Spain)."""
    cases = hidden_station_cases(atlas, ~inside, near=inside)
    for case in cases:
        lon0, lat0 = atlas.places[case["place"]][5], atlas.places[case["place"]][4]
        points = []
        for p, miles in case["anchor_places"].items():
            lon, lat = atlas.places[p][5], atlas.places[p][4]
            points.append(((lon - lon0) * 111_320 * np.cos(np.radians(lat0)),
                           (lat - lat0) * 111_000, miles))
        case["anchors"], case["truth"] = points, np.zeros(2)
    return cases


def score_methods(case: dict, cell_xy: np.ndarray, ratio: tuple, shape: tuple,
                  priors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    guess = straight_line_guess(case["anchors"])
    route = route_loglik(cell_xy, case["anchors"], shape, ratio)
    scores = {
        "straight line": -np.hypot(*(cell_xy - guess).T),
        "miles only": distance_loglik(cell_xy, case["anchors"], ratio),
        "route": route,
    }
    for name, prior in priors.items():
        scores[f"route + {name}"] = route + prior
    return scores


def block_bootstrap_ci(values: np.ndarray, blocks: np.ndarray, n: int = 4000,
                       seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, resampling whole map blocks (neighbouring
    stations share anchors and terrain, so they are not independent)."""
    rng = np.random.default_rng(seed)
    _, block = np.unique(blocks, return_inverse=True)
    totals, counts = np.bincount(block, values), np.bincount(block)
    pick = rng.integers(0, len(counts), size=(n, len(counts)))
    draws = totals[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def main() -> None:
    atlas = Atlas(json.loads((RAW_DIR / "itineraries.json").read_text(encoding="utf-8")))
    grid = M.load_grid()
    # Offshore cells are in the grid only because a known site sits in them, so
    # offering them as candidates would give the answer away.
    land = ~grid["sea_cell"].to_numpy()
    cell_xy = grid.loc[land, ["x", "y"]].to_numpy()
    area = gpd.read_parquet(PROCESSED_DIR / "study_area.parquet").geometry.iloc[0].buffer(2_000)
    inside = gpd.GeoSeries(gpd.points_from_xy(*atlas.xy.T), crs=AEGEAN_CRS).within(area).to_numpy()

    pairs = atlas.ratio_pairs()
    is_in = inside[pairs["p"]] | inside[pairs["q"]]
    ratio = fit_ratio(pairs.loc[~is_in, "log_ratio"].to_numpy())
    print(f"pairs outside {int((~is_in).sum())}, inside {int(is_in.sum())}; "
          f"median ratio {np.exp(pairs.loc[~is_in, 'log_ratio'].median()):.2f} outside, "
          f"{np.exp(pairs.loc[is_in, 'log_ratio'].median()):.2f} inside; t-fit {np.round(ratio, 3)}")

    outside = outside_cases(atlas, inside)
    shape = fit_route(outside)
    print(f"route shape from {len(outside)} stations outside the area: "
          f"along {np.round(shape[0], 3)}, across {np.round(shape[1], 3)}")

    priors = {"city model": out_of_block_prior(grid, "n_cities")[land],
              "settlement model": out_of_block_prior(grid, "n_settlements")[land]}

    low_fit, high_fit = np.quantile([miles_fit(c["anchors"]) for c in outside], [0.1, 0.9])
    print(f"usual line/text ratio between neighbours: {low_fit:.2f}-{high_fit:.2f}")

    # 1) Hide stations whose place is known.
    rows = []
    from scipy.spatial import cKDTree

    tree = cKDTree(cell_xy)
    cities = grid.loc[grid["n_cities"] > 0, ["x", "y"]].to_numpy()
    near_city = cKDTree(cities).query(cell_xy)[0] <= 3_000

    def place_cell(xy: np.ndarray) -> int:
        return int(tree.query(xy)[1])

    for case in hidden_station_cases(atlas, inside):
        gap = np.hypot(*(cell_xy - case["truth"]).T)
        true_cell = int(gap.argmin())
        for method, score in score_methods(case, cell_xy, ratio, shape, priors).items():
            row = {"place": case["place"], "name": case["name"], "method": method,
                   "miles_fit": miles_fit(case["anchors"]),
                   "big_city": bool(near_city[place_cell(case["truth"])]),
                   "search_km2": search_area(score, true_cell),
                   "error_km": gap[score.argmax()] / 1000}
            if method != "straight line":
                p = posterior(score)
                for share in (0.5, 0.9):
                    mask = credible_mask(p, share)
                    row[f"in_{share:.0%}"] = bool(mask[true_cell])
                    row[f"area_{share:.0%}"] = int(mask.sum())
            rows.append(row)
    test = pd.DataFrame(rows)
    test.to_csv(PROCESSED_DIR / "lost_places_test.csv", index=False)
    pd.set_option("display.width", 160, "display.max_columns", 20)
    print(test.groupby("method").agg(
        n=("place", "size"), search=("search_km2", "median"), error=("error_km", "median"),
        in50=("in_50%", "mean"), in90=("in_90%", "mean"),
        area50=("area_50%", "median"), area90=("area_90%", "median")).round(2))
    wide = np.log(test.pivot(index="place", columns="method", values="search_km2"))
    blocks = M.spatial_blocks(*atlas.xy[wide.index].T)
    for method in wide.columns.drop("straight line"):
        diff = (wide[method] - wide["straight line"]).to_numpy()
        low, high = block_bootstrap_ci(diff, blocks)
        print(f"{method:25s} search area vs straight line: x{np.exp(diff.mean()):.2f} "
              f"(95% CI {np.exp(low):.2f}-{np.exp(high):.2f}), better in {np.mean(diff < 0):.0%}")


    fits = test["miles_fit"].between(low_fit, high_fit)
    final = test["method"].isin(["straight line", FINAL_METHOD])
    print("median search area by group:")
    print(test[final].groupby([fits.map({True: "miles fit", False: "miles do not fit"}), "method"])
          ["search_km2"].agg(["size", "median"]).round(0))
    print(test[final].groupby(["big_city", "method"])["search_km2"].agg(["size", "median"]).round(0))

    # 2) Stations the itinerary data could not place but Pleiades has.
    cases = lost_station_cases(atlas, inside)
    matches = pleiades_matches(cases)
    rows = []
    for match in matches[matches["precision"] == "precise"].itertuples():
        case = next(c for c in cases if c["name"] == match.name)
        cell = place_cell((match.x, match.y))
        scores = score_methods(case, cell_xy, ratio, shape, priors)
        final_score = scores[FINAL_METHOD]
        rows.append({
            "name": match.name, "pleiades": match.title, "miles_fit": round(miles_fit(case["anchors"]), 2),
            "straight_line_km2": search_area(scores["straight line"], cell),
            "final_km2": search_area(final_score, cell),
            "in_50%": bool(credible_mask(posterior(final_score), 0.5)[cell]),
            "in_90%": bool(credible_mask(posterior(final_score), 0.9)[cell])})
    external = pd.DataFrame(rows)
    external.to_csv(PROCESSED_DIR / "lost_places_external.csv", index=False)
    print(external)

    # 3) The stations that are still lost.
    maps, table = [], []
    for case in cases:
        if case["name"] in set(matches["name"]):
            continue
        prob = posterior(score_methods(case, cell_xy, ratio, shape, priors)[FINAL_METHOD])
        fit = miles_fit(case["anchors"])
        square = pd.DataFrame({"col": np.floor(cell_xy[:, 0] / (PUBLISH_KM * 1000)).astype(int),
                               "row": np.floor(cell_xy[:, 1] / (PUBLISH_KM * 1000)).astype(int),
                               "prob": prob}).groupby(["row", "col"], as_index=False)["prob"].sum()
        maps.append(square.assign(name=case["name"]))
        table.append({"name": case["name"], "book": case["book"], "neighbours": case["anchor_names"],
                      "miles_fit": round(fit, 2), "miles_ok": bool(low_fit <= fit <= high_fit),
                      "area_50": int(credible_mask(prob, 0.5).sum()),
                      "area_90": int(credible_mask(prob, 0.9).sum()),
                      "best_square": round(square["prob"].max(), 2),
                      "anchors": json.dumps([list(map(float, a)) for a in case["anchors"][:2]])})
    lost = pd.DataFrame(table)
    lost.to_csv(PROCESSED_DIR / "lost_places.csv", index=False)
    pd.concat(maps).to_parquet(PROCESSED_DIR / "lost_places_squares.parquet")
    print(lost.drop(columns="anchors").to_string(index=False))


if __name__ == "__main__":
    main()
