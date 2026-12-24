import numpy as np
import pytest

import lost_places as Q

RATIO = (5.0, 0.0, 0.2)
SHAPE = ((3.0, 0.0, 0.2), (3.0, 0.0, 0.2))


def _stop(book, road, name, miles, status, place):
    return [book, road, 0, name, "", miles, 1, status, place]


def _road():
    """A(0) -10- X(lost) -5- Y(lost) -20- B(1), then a new road from C(2)."""
    return [
        _stop(0, 0, "A", "", Q.PLACED, 0),
        _stop(0, 0, "X", "10", Q.NOT_PLACED, None),
        _stop(0, 0, "Y", "5", Q.NOT_PLACED, None),
        _stop(0, 0, "B", "20", Q.PLACED, 1),
        _stop(0, 1, "C", "7", Q.PLACED, 2),
    ]


def test_fold_name_merges_spellings():
    assert Q.fold_name("Evamtria") == Q.fold_name("EUAMTRIA")
    assert Q.fold_name("Ad Vicum") == "aduicum"


def test_anchors_add_up_miles_through_lost_stops():
    stops = _road()
    graph = Q.build_graph(stops, [])
    assert Q.find_anchors(1, graph, stops) == {0: 10, 1: 25}
    assert Q.find_anchors(2, graph, stops) == {1: 20, 0: 15}
    assert 4 not in graph  # different roads are not joined


def test_hidden_place_is_never_its_own_anchor():
    stops = _road()
    stops.append(_stop(4, 0, "A again", "", Q.PLACED, 0))
    graph = Q.build_graph(stops, [[5, 0, "3", 0]])
    assert 0 not in Q.find_anchors(0, graph, stops, hidden_place=0)


def test_doubtful_places_are_not_anchors():
    stops = _road()
    stops[0][7] = Q.DOUBTFUL
    assert Q.find_anchors(1, Q.build_graph(stops, []), stops) == {1: 25}


def test_merge_anchors_counts_a_leg_once():
    assert Q.merge_anchors([{0: 10.0}, {0: 12.0, 1: 5.0}]) == {0: 11.0, 1: 5.0}


def test_straight_line_guess_follows_the_miles():
    guess = Q.straight_line_guess([(0.0, 0.0, 10), (40_000.0, 0.0, 30)])
    assert guess == pytest.approx([10_000, 0])


def test_route_likelihood_peaks_at_the_expected_point():
    x = np.arange(0, 41_000, 1_000.0)
    cells = np.array([(a, b) for a in x for b in (-10_000.0, 0.0, 10_000.0)])
    anchors = [(0.0, 0.0, 10), (40_000.0, 0.0, 30)]
    best = cells[Q.route_loglik(cells, anchors, SHAPE, RATIO).argmax()]
    assert best == pytest.approx([10_000, 0])


def test_distance_likelihood_survives_a_wrong_numeral():
    cells = np.array([[10_000.0, 0.0], [500_000.0, 0.0]])
    good = [(0.0, 0.0, 10_000 / 1480), (20_000.0, 0.0, 10_000 / 1480)]
    score = Q.distance_loglik(cells, good + [(0.0, 5_000.0, 75.0)], RATIO)
    assert np.isfinite(score).all() and score[0] > score[1]


def test_search_area_and_credible_mask():
    score = np.array([5.0, 4.0, 4.0, 1.0])
    assert Q.search_area(score, 0) == 1
    assert Q.search_area(score, 1) == 2.5  # tie shared
    assert Q.search_area(score, 3) == 4
    mask = Q.credible_mask(np.array([0.1, 0.6, 0.3]), 0.8)
    assert mask.tolist() == [False, True, True]


def test_miles_fit_flags_impossible_numbers():
    ten_miles_each = [(0.0, 0.0, 10), (29_600.0, 0.0, 10)]
    assert Q.miles_fit(ten_miles_each) == pytest.approx(1.0)
