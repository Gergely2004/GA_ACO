import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from distances import tour_length
from common import Tracker
from held_karp import held_karp


def test_handcheck_4_cities():
    # Kézzel kiszámolt szimmetrikus 4x4-es távolságmátrix (km):
    # Városok: 0, 1, 2, 3
    # D[0][1]=10, D[1][2]=15, D[2][3]=20, D[3][0]=25 -> körút [0, 1, 2, 3] hossza = 10 + 15 + 20 + 25 = 70
    # Átlók: D[0][2]=30, D[1][3]=35 -> körút [0, 2, 1, 3] hossza = 30 + 15 + 35 + 25 = 105
    # Harmadik körút: [0, 1, 3, 2] hossza = 10 + 35 + 20 + 30 = 95
    # Kézi egzakt optimum: 70.0 km ([0, 1, 2, 3])
    D = [
        [0.0, 10.0, 30.0, 25.0],
        [10.0, 0.0, 15.0, 35.0],
        [30.0, 15.0, 0.0, 20.0],
        [25.0, 35.0, 20.0, 0.0],
    ]

    assert tour_length([0, 1, 2, 3], D) == 70.0
    assert tour_length([0, 2, 1, 3], D) == 105.0
    assert tour_length([0, 1, 3, 2], D) == 95.0

    tr = Tracker(D, max_evals=10)
    assert tr.evaluate([0, 2, 1, 3]) == 105.0
    assert tr.evaluate([0, 1, 2, 3]) == 70.0
    res = tr.result()
    assert res["best_len"] == 70.0
    assert res["best_tour"] == [0, 1, 2, 3]

    opt_len, opt_tour = held_karp(D)
    assert opt_len == 70.0
    assert tour_length(opt_tour, D) == 70.0