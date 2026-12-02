import os
import sys
import math

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from distances import tour_length
from common import is_valid_tour
from local_search import two_opt


def test_two_opt_fixes_bowtie_square():
    pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    D = [[math.hypot(p1[0] - p2[0], p1[1] - p2[1]) for p2 in pts] for p1 in pts]

    orig = [0, 2, 1, 3]
    orig_copy = list(orig)

    opt_tour, evals = two_opt(orig, D)

    assert orig == orig_copy
    assert is_valid_tour(opt_tour, 4)
    assert evals > 0
    assert abs(tour_length(opt_tour, D) - 4.0) < 1e-9

    opt_tour2, _ = two_opt(opt_tour, D)
    assert abs(tour_length(opt_tour2, D) - 4.0) < 1e-9