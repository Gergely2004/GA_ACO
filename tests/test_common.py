import os
import sys
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from common import Tracker, tour_diversity, is_valid_tour


def test_is_valid_tour():
    assert is_valid_tour([0, 2, 1, 3], 4)
    assert not is_valid_tour([0, 1, 1, 3], 4)
    assert not is_valid_tour([0, 1, 2], 4)


def test_tour_diversity():
    rng = random.Random(0)
    assert tour_diversity([], rng) == 0.0
    assert tour_diversity([[0, 1, 2, 3]], rng) == 0.0
    assert tour_diversity([[0, 1, 2, 3], [0, 1, 2, 3]], rng) == 0.0
    div = tour_diversity([[0, 1, 2, 3, 4], [0, 2, 4, 1, 3]], rng, pairs=10)
    assert abs(div - 1.0) < 1e-12


def test_tracker_counting_and_rotation():
    D = [
        [0.0, 1.0, 5.0, 2.0],
        [1.0, 0.0, 2.0, 5.0],
        [5.0, 2.0, 0.0, 1.0],
        [2.0, 5.0, 1.0, 0.0],
    ]
    tr = Tracker(D, max_evals=3)
    assert not tr.done

    l1 = tr.evaluate([0, 2, 1, 3])
    assert l1 == 14.0
    assert tr.evals == 1
    assert tr.evals_to_best == 1

    l2 = tr.evaluate([2, 3, 0, 1])
    assert l2 == 6.0
    assert tr.evals == 2
    assert tr.evals_to_best == 2

    tr.add_ls_evals(15)
    tr.log(mean_len=10.0, diversity=0.5)
    tr.evaluate([0, 1, 3, 2])
    assert tr.done

    res = tr.result(params={"test": 1})
    assert res["best_len"] == 6.0
    assert res["best_tour"] == [0, 1, 2, 3]
    assert res["evals"] == 3
    assert res["evals_to_best"] == 2
    assert res["ls_evals"] == 15
    assert len(res["history"]) == 1
    assert res["params"] == {"test": 1}