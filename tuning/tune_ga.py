import argparse
import csv
import itertools
import json
import os
import statistics
import sys
import time
from typing import Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from distances import dist_matrix, load_cities
from ga import run_ga


def load_ref(instance: str, data_dir: str) -> float:
    path = os.path.join(data_dir, "opt_values.json")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    ent = data[instance]
    return float(ent.get("computed_km") or ent.get("target_km"))


def build_grid() -> List[Dict[str, float]]:
    mus = [80, 100, 140]
    pm_invs = [0.20, 0.30]
    ks = [3, 5]
    elites = [1, 2]
    prs = [0.9]

    grid = []
    for mu, pm_inv, k, elite, pr in itertools.product(mus, pm_invs, ks, elites, prs):
        grid.append(
            {
                "MU": mu,
                "PM_INV": pm_inv,
                "K": k,
                "ELITE": elite,
                "PR": pr,
                "SELECTION": "tournament",
            }
        )
    return grid


def cfg_id(cfg: Dict[str, float]) -> str:
    return (
        f"MU{cfg['MU']}_PR{cfg['PR']:.2f}_PM{cfg['PM_INV']:.2f}_"
        f"E{cfg['ELITE']}_K{cfg['K']}"
    )


def summarize_group(rows: List[Dict[str, float]], ref_km: float) -> Dict[str, float]:
    best_lens = [r["best_len"] for r in rows]
    devs = [r["dev_pct"] for r in rows]
    times = [r["time_s"] for r in rows]
    evals_to_best = [r["evals_to_best"] for r in rows]

    hits = sum(1 for x in best_lens if x <= ref_km + 0.05)

    return {
        "n": len(rows),
        "best_km": min(best_lens),
        "mean_km": statistics.fmean(best_lens),
        "best_dev_pct": min(devs),
        "mean_dev_pct": statistics.fmean(devs),
        "median_dev_pct": statistics.median(devs),
        "success_rate_pct": 100.0 * hits / len(rows),
        "median_time_s": statistics.median(times),
        "median_evals_to_best": statistics.median(evals_to_best),
    }


def run_tuning(
    seeds: List[int],
    max_evals: int,
    data_dir: str,
    out_runs_csv: str,
    out_summary_csv: str,
) -> None:
    instance = "tr14"
    names, coords = load_cities(os.path.join(data_dir, "cities_tr14.csv"))
    _ = names
    D = dist_matrix(coords)
    ref_km = load_ref(instance, data_dir)

    grid = build_grid()

    os.makedirs(os.path.dirname(out_runs_csv), exist_ok=True)

    runs_header = [
        "cfg_id",
        "instance",
        "ls",
        "seed",
        "MU",
        "PR",
        "PM_INV",
        "ELITE",
        "K",
        "best_len",
        "dev_pct",
        "evals_to_best",
        "ls_evals",
        "time_s",
    ]

    all_rows: List[Dict[str, float]] = []

    total = len(grid) * 2 * len(seeds)
    done = 0

    with open(out_runs_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=runs_header)
        w.writeheader()

        for cfg in grid:
            cid = cfg_id(cfg)
            for ls in (0, 1):
                for seed in seeds:
                    t0 = time.perf_counter()
                    res = run_ga(D, seed=seed, max_evals=max_evals, use_2opt=bool(ls), **cfg)
                    elapsed = time.perf_counter() - t0

                    best_len = float(res["best_len"])
                    dev_pct = 100.0 * (best_len - ref_km) / ref_km

                    row = {
                        "cfg_id": cid,
                        "instance": instance,
                        "ls": ls,
                        "seed": seed,
                        "MU": cfg["MU"],
                        "PR": cfg["PR"],
                        "PM_INV": cfg["PM_INV"],
                        "ELITE": cfg["ELITE"],
                        "K": cfg["K"],
                        "best_len": f"{best_len:.6f}",
                        "dev_pct": f"{dev_pct:.6f}",
                        "evals_to_best": res["evals_to_best"],
                        "ls_evals": res["ls_evals"],
                        "time_s": f"{elapsed:.6f}",
                    }
                    w.writerow(row)

                    all_rows.append(
                        {
                            "cfg_id": cid,
                            "ls": ls,
                            "seed": seed,
                            "best_len": best_len,
                            "dev_pct": dev_pct,
                            "evals_to_best": int(res["evals_to_best"]),
                            "ls_evals": int(res["ls_evals"]),
                            "time_s": elapsed,
                            "MU": int(cfg["MU"]),
                            "PR": float(cfg["PR"]),
                            "PM_INV": float(cfg["PM_INV"]),
                            "ELITE": int(cfg["ELITE"]),
                            "K": int(cfg["K"]),
                        }
                    )

                    done += 1
                    if done % 50 == 0 or done == total:
                        print(f"[{done}/{total}] {cid} | ls={ls} | seed={seed} -> {best_len:.3f} km")

    # Summary by cfg_id and ls
    summary_header = [
        "cfg_id",
        "ls",
        "MU",
        "PR",
        "PM_INV",
        "ELITE",
        "K",
        "n",
        "best_km",
        "mean_km",
        "best_dev_pct",
        "mean_dev_pct",
        "median_dev_pct",
        "success_rate_pct",
        "median_time_s",
        "median_evals_to_best",
    ]

    grouped: Dict[Tuple[str, int], List[Dict[str, float]]] = {}
    for r in all_rows:
        grouped.setdefault((r["cfg_id"], r["ls"]), []).append(r)

    summary_rows = []
    for (cid, ls), rows in grouped.items():
        s = summarize_group(rows, ref_km)
        exemplar = rows[0]
        summary_rows.append(
            {
                "cfg_id": cid,
                "ls": ls,
                "MU": exemplar["MU"],
                "PR": exemplar["PR"],
                "PM_INV": exemplar["PM_INV"],
                "ELITE": exemplar["ELITE"],
                "K": exemplar["K"],
                **s,
            }
        )

    summary_rows.sort(
        key=lambda r: (
            -r["success_rate_pct"],
            r["mean_dev_pct"],
            r["median_evals_to_best"],
            r["median_time_s"],
        )
    )

    with open(out_summary_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=summary_header)
        w.writeheader()
        for r in summary_rows:
            row = dict(r)
            for k, v in list(row.items()):
                if isinstance(v, float):
                    row[k] = f"{v:.6f}"
            w.writerow(row)

    print("\nTop 8 beállítás TR-14-en (ls külön kezelve):")
    for r in summary_rows[:8]:
        print(
            f"cfg={r['cfg_id']} ls={r['ls']} | success={r['success_rate_pct']:.1f}% "
            f"| mean_dev={r['mean_dev_pct']:.4f}% | best={r['best_km']:.3f} km"
        )

    # Combined ranking over ls=0 and ls=1
    by_cfg: Dict[str, List[Dict[str, float]]] = {}
    for r in summary_rows:
        by_cfg.setdefault(r["cfg_id"], []).append(r)

    combined = []
    for cid, rows in by_cfg.items():
        if len(rows) < 2:
            continue
        rows_by_ls = {r["ls"]: r for r in rows}
        if 0 not in rows_by_ls or 1 not in rows_by_ls:
            continue
        r0, r1 = rows_by_ls[0], rows_by_ls[1]
        combined.append(
            {
                "cfg_id": cid,
                "MU": r0["MU"],
                "PR": r0["PR"],
                "PM_INV": r0["PM_INV"],
                "ELITE": r0["ELITE"],
                "K": r0["K"],
                "min_success": min(r0["success_rate_pct"], r1["success_rate_pct"]),
                "avg_mean_dev": (r0["mean_dev_pct"] + r1["mean_dev_pct"]) / 2.0,
                "avg_med_evals": (r0["median_evals_to_best"] + r1["median_evals_to_best"]) / 2.0,
            }
        )

    combined.sort(key=lambda r: (-r["min_success"], r["avg_mean_dev"], r["avg_med_evals"]))

    if combined:
        best = combined[0]
        print("\nJavasolt GA default (TR-14, ls=0/1 együtt):")
        print(
            f"MU={best['MU']}, PR={best['PR']}, PM_INV={best['PM_INV']}, "
            f"ELITE={best['ELITE']}, K={best['K']}"
        )
        print(
            f"Indok: min_success={best['min_success']:.1f}% | "
            f"avg_mean_dev={best['avg_mean_dev']:.4f}%"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GA hangolas TR-14-re (2-opt ki/be)")
    parser.add_argument("--seeds", default="0-29", help="pl. 0-29 vagy 0,1,2,3")
    parser.add_argument("--max-evals", type=int, default=5000)
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out-runs", default=os.path.join(ROOT, "results", "tuning", "ga_tuning_tr14_runs.csv"))
    parser.add_argument("--out-summary", default=os.path.join(ROOT, "results", "tuning", "ga_tuning_tr14_summary.csv"))
    args = parser.parse_args()

    if "-" in args.seeds:
        a, b = args.seeds.split("-", 1)
        seeds = list(range(int(a), int(b) + 1))
    else:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    run_tuning(
        seeds=seeds,
        max_evals=args.max_evals,
        data_dir=args.data_dir,
        out_runs_csv=args.out_runs,
        out_summary_csv=args.out_summary,
    )
