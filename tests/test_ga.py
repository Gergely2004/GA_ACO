import os
import sys
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from distances import load_cities, dist_matrix
from held_karp import held_karp_np
from common import is_valid_tour
from ga import ox, inversion, run_ga

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def test_ga_operators():
    rng = random.Random(10)
    p1 = [0, 1, 2, 3, 4, 5, 6, 7]
    p2 = [7, 5, 3, 1, 0, 2, 4, 6]
    c = ox(p1, p2, rng)
    assert is_valid_tour(c, 8)
    inv = inversion(p1, rng)
    assert is_valid_tour(inv, 8)


def test_ga_reproducibility_and_monotonic_history():
    _, coords = load_cities(os.path.join(DATA_DIR, "subset10.csv"))
    D = dist_matrix(coords)

    res1 = run_ga(D, seed=11, max_evals=600, use_2opt=False)
    res2 = run_ga(D, seed=11, max_evals=600, use_2opt=False)

    assert is_valid_tour(res1["best_tour"], len(D))
    assert res1["best_tour"][0] == 0
    assert res1["best_len"] == res2["best_len"]
    assert res1["best_tour"] == res2["best_tour"]

    bests = [row[1] for row in res1["history"]]
    assert len(bests) > 0
    for i in range(1, len(bests)):
        assert bests[i] <= bests[i - 1] + 1e-12


def test_ga_reaches_optimum_on_subset10():
    _, coords = load_cities(os.path.join(DATA_DIR, "subset10.csv"))
    D = dist_matrix(coords)
    opt_len, _ = held_karp_np(D)

    found = False
    for seed in range(5):
        res = run_ga(D, seed=seed, max_evals=3000, use_2opt=True)
        if abs(res["best_len"] - opt_len) <= 1e-6:
            found = True
            break

    assert found, f"GA did not reach Held-Karp optimum ({opt_len:.4f} km) on seeds 0..4"