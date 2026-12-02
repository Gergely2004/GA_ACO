import csv
import os
import sys
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from distances import dist_matrix
from held_karp import held_karp
from run_experiments import run_batch, CSV_HEADER


def test_run_experiments_smoke(tmp_path):
    rng = random.Random(123)
    coords = [(46.0 + rng.random(), 20.0 + rng.random()) for _ in range(10)]
    D = dist_matrix(coords)
    opt_len, _ = held_karp(D)

    out_csv = str(tmp_path / "all_runs.csv")
    hist_dir = str(tmp_path / "histories")

    run_batch(
        instances=["rand10"],
        algos=["random", "nn"],
        ls_list=[0, 1],
        seeds=[0, 1],
        max_evals=200,
        max_evals_ls=200,
        jobs=1,
        out_csv=out_csv,
        hist_dir=hist_dir,
        custom_D={"rand10": D},
        custom_ref={"rand10": opt_len},
    )

    assert os.path.exists(out_csv)
    with open(out_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))

    assert rows[0] == CSV_HEADER
    assert len(rows) == 5
    for r in rows[1:]:
        assert float(r[5]) >= -1e-6