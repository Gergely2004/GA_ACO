import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from distances import load_cities, dist_matrix
from held_karp import held_karp_np
from common import is_valid_tour
from mmas import run_mmas

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def test_mmas_valid_tour_and_reproducibility():
    _, coords = load_cities(os.path.join(DATA_DIR, "subset10.csv"))
    D = dist_matrix(coords)
    n = len(D)

    res1 = run_mmas(D, seed=42, max_evals=500, use_2opt=False)
    res2 = run_mmas(D, seed=42, max_evals=500, use_2opt=False)

    assert is_valid_tour(res1["best_tour"], n)
    assert res1["best_tour"][0] == 0
    assert res1["evals"] <= 500
    assert res1["best_len"] == res2["best_len"]
    assert res1["best_tour"] == res2["best_tour"]


def test_mmas_history_monotonic_and_2opt():
    _, coords = load_cities(os.path.join(DATA_DIR, "subset10.csv"))
    D = dist_matrix(coords)

    res = run_mmas(D, seed=7, max_evals=300, use_2opt=True)
    assert res["ls_evals"] > 0

    bests = [row[1] for row in res["history"]]
    assert len(bests) > 0
    for i in range(1, len(bests)):
        assert bests[i] <= bests[i - 1] + 1e-12


def test_mmas_reaches_optimum_on_subset10():
    _, coords = load_cities(os.path.join(DATA_DIR, "subset10.csv"))
    D = dist_matrix(coords)
    opt_len, _ = held_karp_np(D)

    found = False
    for seed in range(5):
        res = run_mmas(D, seed=seed, max_evals=2000, use_2opt=True)
        if abs(res["best_len"] - opt_len) <= 1e-6:
            found = True
            break

    assert found, f"MMAS did not reach Held-Karp optimum ({opt_len:.4f} km) on seeds 0..4"