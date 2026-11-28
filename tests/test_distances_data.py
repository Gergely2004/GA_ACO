import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from distances import dist_matrix, haversine, load_cities, tour_length
from held_karp import held_karp_np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


# ---------- haversine / mátrix ----------
def test_haversine_zero_and_symmetry():
    assert haversine(47.5, 19.0, 47.5, 19.0) == 0.0
    a = haversine(47.4979, 19.0402, 47.5316, 21.6273)
    b = haversine(47.5316, 21.6273, 47.4979, 19.0402)
    assert a == pytest.approx(b)


def test_haversine_known_distances():
    # Budapest–Debrecen légvonal ~194 km; 1 fok szélesség ~111,2 km
    assert haversine(47.4979, 19.0402, 47.5316, 21.6273) == pytest.approx(194, abs=3)
    assert haversine(0, 0, 1, 0) == pytest.approx(111.19, abs=0.1)


def test_dist_matrix_properties():
    pts = [(46.77, 23.62), (45.64, 25.59), (47.05, 21.92), (45.80, 24.13)]
    D = dist_matrix(pts)
    n = len(pts)
    for i in range(n):
        assert D[i][i] == 0.0
        for j in range(n):
            assert D[i][j] == pytest.approx(D[j][i])
            for k in range(n):                     # háromszög-egyenlőtlenség
                assert D[i][j] <= D[i][k] + D[k][j] + 1e-9


# ---------- adatfájlok ----------
@pytest.mark.parametrize("fname,n", [("cities_tr14.csv", 14), ("cities_kp16.csv", 16),
                                     ("cities_hu20.csv", 20), ("subset10.csv", 10)])
def test_city_files(fname, n):
    names, coords = load_cities(os.path.join(DATA, fname))
    assert len(names) == n
    assert len(set(names)) == n                   # nincs duplikált város
    assert len(set(coords)) == n
    for lat, lon in coords:                       # Kárpát-medence + környéke
        assert 44.0 <= lat <= 49.5 and 15.5 <= lon <= 27.5


def test_optimum_is_not_worse_than_input_order_tour():
    names, coords = load_cities(os.path.join(DATA, "cities_tr14.csv"))
    D = dist_matrix(coords)
    assert held_karp_np(D)[0] <= tour_length(list(range(len(coords))), D) + 1e-9
