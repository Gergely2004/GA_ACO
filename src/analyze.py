import argparse
import csv
import json
import os
import numpy as np
from scipy.stats import mannwhitneyu


def load_runs(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "instance": r["instance"],
                "algo": r["algo"],
                "ls": int(r["ls"]),
                "seed": int(r["seed"]),
                "best_len": float(r["best_len"]),
                "dev_pct": float(r["dev_pct"]),
                "evals": int(r["evals"]),
                "evals_to_best": int(r["evals_to_best"]),
                "ls_evals": int(r["ls_evals"]),
                "time_s": float(r["time_s"]),
            })
    return rows


def load_refs(data_dir="data"):
    path = os.path.join(data_dir, "opt_values.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def holm_bonferroni(p_vals):
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_idx] = val
        prev = val
    return adj


def mann_whitney(x, y, alternative):
    pooled = np.asarray([*x, *y], dtype=float)
    if np.all(pooled == pooled[0]):
        return len(x) * len(y) / 2, 1.0
    return mannwhitneyu(x, y, alternative=alternative, method="asymptotic")


def write_expected_vs_actual(path, runs, summary_rows, mw_rows, refs):
    instances = ["tr14", "kp16", "hu20"]
    configs = [("ga", 0), ("ga", 1), ("mmas", 0), ("mmas", 1), ("random", 0), ("nn", 0)]
    grouped = {}
    for run in runs:
        key = (run["instance"], run["algo"], run["ls"])
        grouped.setdefault(key, []).append(run)

    summaries = {
        (row["instance"], row["algo"], row["ls"]): row
        for row in summary_rows
    }

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Elvárt vs. kapott eredmények\n\n")
        fh.write("Az eredmények az elemzéshez megadott `all_runs.csv` alapján készültek. ")
        fh.write("A százalékos eltéréseknél a kisebb érték a jobb.\n\n")
        fh.write("| Követelmény | Elvárt | Kapott | Teljesül-e |\n")
        fh.write("|---|---|---|---|\n")

        test_paths = [
            "tests/test_held_karp.py",
            "tests/test_ga.py",
            "tests/test_mmas.py",
        ]
        tests_exist = all(os.path.isfile(os.path.join(os.path.dirname(__file__), "..", p)) for p in test_paths)
        test_status = "Tesztkód megvan; futtatási állapot nincs a CSV-ben" if tests_exist else "Nem"
        test_actual = (
            "Held–Karp brute-force teszt; GA és MMAS optimumteszt a `subset10` példányon"
            if tests_exist
            else "A szükséges automatizált tesztfájlok hiányoznak"
        )
        fh.write(
            f"| Ismert optimumú kis példány | Held–Karp optimum; GA és MMAS érje el | "
            f"{test_actual} | {test_status} |\n"
        )

        for inst in instances:
            for algo in ("ga", "mmas"):
                algorithm_summary = summaries.get((inst, algo, 0))
                random_summary = summaries.get((inst, "random", 0))
                nn_summary = summaries.get((inst, "nn", 0))
                if not all((algorithm_summary, random_summary, nn_summary)):
                    continue
                beats_random = algorithm_summary["median"] < random_summary["median"]
                beats_nn = algorithm_summary["median"] < nn_summary["median"]
                eval_schedules = [
                    {
                        run["seed"]: run["evals"]
                        for run in grouped.get((inst, compared_algo, 0), [])
                    }
                    for compared_algo in (algo, "random", "nn")
                ]
                same_eval_schedule = eval_schedules[0] == eval_schedules[1] == eval_schedules[2]
                algorithm_evals = set(eval_schedules[0].values())
                random_evals = set(eval_schedules[1].values())
                nn_evals = set(eval_schedules[2].values())
                actual = (
                    f"{algo.upper()} medián eltérése {algorithm_summary['median']:.4f}%; "
                    f"Random {random_summary['median']:.4f}%; NN {nn_summary['median']:.4f}%; "
                    f"kiértékelésszámok: {sorted(algorithm_evals)}, "
                    f"{sorted(random_evals)}, {sorted(nn_evals)}"
                )
                if not same_eval_schedule:
                    status = "Nem igazolható (seedenként eltérő kiértékelésszám)"
                else:
                    status = "Igen" if beats_random and beats_nn else "Nem"
                fh.write(
                    f"| {inst.upper()} {algo.upper()} veri mindkét alapvonalat (medián) | "
                    f"Kisebb eltérés, mint Random és NN | {actual} | {status} |\n"
                )

        required_groups = [(inst, algo, ls) for inst in instances for algo, ls in configs]
        counts = [len(grouped.get(key, [])) for key in required_groups]
        minimum_runs = min(counts, default=0)
        complete_run_count = len(counts) == len(instances) * len(configs) and minimum_runs >= 30
        fh.write(
            f"| Legalább 30 futás minden konfigurációban | 30 seed/config | "
            f"{minimum_runs}–{max(counts, default=0)} futás/config, "
            f"{len(runs)} összes futás | {'Igen' if complete_run_count else 'Nem'} |\n"
        )
        observed_evals = sorted({run["evals"] for run in runs})
        uniform_budget = len(observed_evals) <= 1
        fh.write(
            f"| Egységes kiértékelésszám az összes futásban | Egy közös kiértékelésszám | "
            f"{', '.join(map(str, observed_evals)) or 'nincs adat'} | "
            f"{'Igen' if uniform_budget else 'Nem (vegyes kiértékelésszám)'} |\n"
        )

        expected_tests = len(instances) * 8
        test_coverage = len(mw_rows) >= expected_tests and all(
            np.isfinite(float(row["p"])) and np.isfinite(float(row["p_holm"]))
            for row in mw_rows
        )
        stats_ready = complete_run_count and len(summary_rows) == len(required_groups) and test_coverage
        stats_actual = (
            f"{len(summary_rows)} konfiguráció összesítése mediánnal és Q1–Q3-mal; "
            f"{len(mw_rows)}/{expected_tests} érvényes Mann–Whitney összehasonlítás"
        )
        fh.write(
            f"| Medián, IQR és statisztikai összehasonlítás | 30 futásból számítva | "
            f"{stats_actual} | {'Igen' if stats_ready else 'Nem'} |\n"
        )

        for algo in ("ga", "mmas"):
            ablation_counts = [
                (len(grouped.get((inst, algo, 0), [])), len(grouped.get((inst, algo, 1), [])))
                for inst in instances
            ]
            ablation_ready = all(off >= 30 and on >= 30 for off, on in ablation_counts)
            actual = ", ".join(
                f"{inst.upper()}: ls=0 {off}, ls=1 {on}"
                for inst, (off, on) in zip(instances, ablation_counts)
            )
            fh.write(
                f"| {algo.upper()} 2-opt ablation | 2-opt ki/be összehasonlítása | "
                f"{actual} futás | {'Igen' if ablation_ready else 'Nem'} |\n"
            )

        for inst, target in (("tr14", 1071.4), ("hu20", 1281.6)):
            ref_info = refs.get(inst, {})
            computed = ref_info.get("computed_km") if isinstance(ref_info, dict) else None
            best_rows = [
                run for run in runs
                if run["instance"] == inst and run["algo"] in ("ga", "mmas")
            ]
            best_len = min((run["best_len"] for run in best_rows), default=None)
            target_matches_data = computed is not None and abs(computed - target) <= 0.1
            if best_len is None:
                actual = "Nincs GA/MMAS futási adat"
                status = "Nem"
            elif not target_matches_data:
                actual = (
                    f"Legjobb út {best_len:.2f} km; adatreferencia "
                    f"{computed:.2f} km, hivatalos cél {target:.1f} km"
                    if computed is not None
                    else f"Legjobb út {best_len:.2f} km; adatreferencia nem található"
                )
                status = "Nem összevethető (referenciaeltérés)"
            else:
                actual = f"Legjobb GA/MMAS út: {best_len:.2f} km"
                status = "Igen" if best_len <= target + 0.05 else "Nem"
            fh.write(
                f"| {inst.upper()} hivatalos optimum | Legfeljebb {target:.1f} km | "
                f"{actual} | {status} |\n"
            )


def analyze(runs_csv, out_dir="results", data_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    runs = load_runs(runs_csv)
    refs = load_refs(data_dir)

    instances = ["tr14", "kp16", "hu20"]
    configs = [("ga", 0), ("ga", 1), ("mmas", 0), ("mmas", 1), ("random", 0), ("nn", 0)]

    summary_rows = []
    for inst in instances:
        ref_info = refs.get(inst, {})
        ref_km = ref_info.get("computed_km") if isinstance(ref_info, dict) else None

        for algo, ls in configs:
            sub = [r for r in runs if r["instance"] == inst and r["algo"] == algo and r["ls"] == ls]
            if not sub:
                continue
            devs = np.array([r["dev_pct"] for r in sub])
            lens = np.array([r["best_len"] for r in sub])
            etb = np.array([r["evals_to_best"] for r in sub])
            times = np.array([r["time_s"] for r in sub])

            if ref_km is not None:
                hits = int(np.sum(lens <= ref_km + 0.05))
            else:
                hits = int(np.sum(devs <= 0.01))

            summary_rows.append({
                "instance": inst,
                "algo": algo,
                "ls": ls,
                "n": len(sub),
                "best": float(np.min(devs)),
                "mean": float(np.mean(devs)),
                "std": float(np.std(devs, ddof=1)) if len(sub) > 1 else 0.0,
                "median": float(np.median(devs)),
                "q1": float(np.percentile(devs, 25)),
                "q3": float(np.percentile(devs, 75)),
                "worst": float(np.max(devs)),
                "success_rate": 100.0 * hits / len(sub),
                "med_evals_to_best": float(np.median(etb)),
                "med_time_s": float(np.median(times)),
                "best_km": float(np.min(lens)),
            })

    sum_csv = os.path.join(out_dir, "summary.csv")
    fields = [
        "instance", "algo", "ls", "n", "best", "mean", "std",
        "median", "q1", "q3", "worst", "success_rate",
        "med_evals_to_best", "med_time_s"
    ]
    with open(sum_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})

    mw_rows = []
    comparisons = [
        ("GA vs MMAS (ls=0)", ("ga", 0), ("mmas", 0), "two-sided"),
        ("GA vs MMAS (ls=1)", ("ga", 1), ("mmas", 1), "two-sided"),
        ("GA+2opt vs GA", ("ga", 1), ("ga", 0), "less"),
        ("MMAS+2opt vs MMAS", ("mmas", 1), ("mmas", 0), "less"),
        ("GA vs Random (ls=0)", ("ga", 0), ("random", 0), "less"),
        ("GA vs NN (ls=0)", ("ga", 0), ("nn", 0), "less"),
        ("MMAS vs Random (ls=0)", ("mmas", 0), ("random", 0), "less"),
        ("MMAS vs NN (ls=0)", ("mmas", 0), ("nn", 0), "less"),
    ]

    for inst in instances:
        inst_tests = []
        for label, (a1, l1), (a2, l2), alt in comparisons:
            x = [r["dev_pct"] for r in runs if r["instance"] == inst and r["algo"] == a1 and r["ls"] == l1]
            y = [r["dev_pct"] for r in runs if r["instance"] == inst and r["algo"] == a2 and r["ls"] == l2]
            if len(x) < 2 or len(y) < 2:
                continue
            stat, p = mann_whitney(x, y, alternative=alt)
            r_rb = 1.0 - (2.0 * stat) / (len(x) * len(y))
            inst_tests.append((label, stat, p, r_rb))

        if inst_tests:
            p_adj = holm_bonferroni([t[2] for t in inst_tests])
            for (label, stat, p, r_rb), ph in zip(inst_tests, p_adj):
                mw_rows.append({
                    "instance": inst,
                    "comparison": label,
                    "U": f"{stat:.2f}",
                    "p": f"{p:.6g}",
                    "p_holm": f"{ph:.6g}",
                    "r": f"{r_rb:.4f}",
                    "significant": "igen" if ph < 0.05 else "nem",
                })

    mw_csv = os.path.join(out_dir, "tests_mannwhitney.csv")
    with open(mw_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["instance", "comparison", "U", "p", "p_holm", "r", "significant"])
        w.writeheader()
        w.writerows(mw_rows)

    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("# Összesített eredmények (eltérés az optimumtól, %)\n\n")
        fh.write("| Példány | Alg. | 2-opt | Legjobb (%) | Átlag (%) | Szórás | Medián (%) | IQR (Q1–Q3) | Siker (%) | Med. evals | Med. idő (s) |\n")
        fh.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in summary_rows:
            iqr = r["q3"] - r["q1"]
            fh.write(
                f"| {r['instance'].upper()} | {r['algo']} | {r['ls']} | "
                f"{r['best']:.2f} | {r['mean']:.2f} | {r['std']:.2f} | "
                f"{r['median']:.2f} | {iqr:.2f} | {r['success_rate']:.1f} | "
                f"{int(r['med_evals_to_best'])} | {r['med_time_s']:.2f} |\n"
            )

    eva_path = os.path.join(out_dir, "expected_vs_actual.md")
    write_expected_vs_actual(eva_path, runs, summary_rows, mw_rows, refs)

    print(f"Elemzés elkészült: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Kísérleti adatok statisztikai kiértékelése")
    parser.add_argument("--runs", default="results/all_runs.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    analyze(args.runs, out_dir=args.out, data_dir=args.data_dir)


if __name__ == "__main__":
    main()