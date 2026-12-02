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
            stat, p = mannwhitneyu(x, y, alternative=alt)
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
    with open(eva_path, "w", encoding="utf-8") as fh:
        fh.write("# Elvárt vs. kapott eredmények\n\n")
        fh.write("| Követelmény | Elvárt | Kapott | Teljesül-e |\n")
        fh.write("|---|---|---|---|\n")

        tr_ga = next((r["best_km"] for r in summary_rows if r["instance"] == "tr14" and r["algo"] == "ga" and r["ls"] == 1), None)
        tr_mm = next((r["best_km"] for r in summary_rows if r["instance"] == "tr14" and r["algo"] == "mmas" and r["ls"] == 1), None)
        if tr_ga is not None and tr_mm is not None:
            ok = abs(tr_ga - 1071.4) <= 0.1 and abs(tr_mm - 1071.4) <= 0.1
            fh.write(f"| TR-14 GA és MMAS legjobb futás | 1071,4 km | GA: {tr_ga:.2f} km, MMAS: {tr_mm:.2f} km | {'Igen' if ok else 'Nem'} |\n")

        hu_best = min([r["best_km"] for r in summary_rows if r["instance"] == "hu20" and r["algo"] in ("ga", "mmas")], default=None)
        if hu_best is not None:
            ok_hu = abs(hu_best - 1281.6) <= 0.1
            fh.write(f"| HU-20 legalább egyik eléri az optimumot | 1281,6 km | {hu_best:.2f} km | {'Igen' if ok_hu else 'Nem'} |\n")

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