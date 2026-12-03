import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from analyze import mann_whitney, write_expected_vs_actual


def test_expected_vs_actual_covers_validation_criteria(tmp_path):
    instances = ["tr14", "kp16", "hu20"]
    configs = [("ga", 0), ("ga", 1), ("mmas", 0), ("mmas", 1), ("random", 0), ("nn", 0)]
    runs = []
    summary_rows = []

    for instance in instances:
        for algo, ls in configs:
            median = {"ga": 0.1, "mmas": 0.2, "random": 10.0, "nn": 0.5}[algo]
            summary_rows.append({
                "instance": instance,
                "algo": algo,
                "ls": ls,
                "median": median,
            })
            for seed in range(30):
                runs.append({
                    "instance": instance,
                    "algo": algo,
                    "ls": ls,
                    "seed": seed,
                    "best_len": 100.0,
                    "evals": 5000,
                })

    mw_rows = [
        {"instance": instance, "p": "1", "p_holm": "1"}
        for instance in instances
        for _ in range(8)
    ]
    refs = {
        instance: {"computed_km": 100.0}
        for instance in instances
    }
    report_path = tmp_path / "expected_vs_actual.md"

    write_expected_vs_actual(str(report_path), runs, summary_rows, mw_rows, refs)

    report = report_path.read_text(encoding="utf-8")
    assert "Ismert optimumú kis példány" in report
    assert "30–30 futás/config, 540 összes futás" in report
    assert "24/24 érvényes Mann–Whitney összehasonlítás" in report
    assert "TR14 hivatalos optimum" in report
    assert "Nem összevethető (referenciaeltérés)" in report
    assert "kiértékelésszámok: [5000], [5000], [5000]" in report


def test_mann_whitney_handles_identical_samples():
    statistic, p_value = mann_whitney([1.0, 1.0], [1.0, 1.0], "two-sided")

    assert statistic == 2.0
    assert p_value == 1.0
