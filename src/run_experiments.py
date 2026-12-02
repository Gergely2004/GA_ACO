import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from distances import load_cities, dist_matrix
from baselines import run_random, run_nn

ALGO_REGISTRY = {
    "random": run_random,
    "nn": run_nn,
}

try:
    from ga import run_ga
    ALGO_REGISTRY["ga"] = run_ga
except ImportError:
    warnings.warn("src/ga.py nem talalhato, a 'ga' algoritmus kihagyva.")

try:
    from mmas import run_mmas
    ALGO_REGISTRY["mmas"] = run_mmas
except ImportError:
    warnings.warn("src/mmas.py nem talalhato, az 'mmas' algoritmus kihagyva.")

INSTANCE_FILES = {
    "tr14": "cities_tr14.csv",
    "kp16": "cities_kp16.csv",
    "hu20": "cities_hu20.csv",
    "subset10": "subset10.csv",
}

CSV_HEADER = [
    "instance", "algo", "ls", "seed", "best_len", "dev_pct",
    "evals", "evals_to_best", "ls_evals", "time_s", "best_tour"
]


def load_reference(instance, data_dir="data"):
    opt_path = os.path.join(data_dir, "opt_values.json")
    if not os.path.exists(opt_path):
        return None
    with open(opt_path, encoding="utf-8") as fh:
        data = json.load(fh)
    entry = data.get(instance, {})
    if isinstance(entry, dict):
        return entry.get("computed_km") or entry.get("target_km")
    return float(entry) if entry is not None else None


def parse_seeds(seed_str):
    if "-" in seed_str:
        a, b = seed_str.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in seed_str.split(",") if x.strip()]


def downsample_history(history, step=250):
    if not history:
        return []
    sampled = []
    next_target = step
    last_row = history[0]
    for row in history:
        while row[0] >= next_target:
            sampled.append([next_target, last_row[1], last_row[2], last_row[3]])
            next_target += step
        last_row = row
    if not sampled or sampled[-1][0] < last_row[0]:
        sampled.append([last_row[0], last_row[1], last_row[2], last_row[3]])
    return sampled


def _worker(task):
    instance, D, ref_km, algo, ls, seed, max_evals = task
    fn = ALGO_REGISTRY[algo]
    t0 = time.perf_counter()
    res = fn(D, seed=seed, max_evals=max_evals, use_2opt=bool(ls))
    elapsed = time.perf_counter() - t0

    best_len = res["best_len"]
    dev_pct = 100.0 * (best_len - ref_km) / ref_km if ref_km else 0.0
    tour_str = "-".join(map(str, res["best_tour"]))

    csv_row = [
        instance, algo, ls, seed,
        f"{best_len:.6f}", f"{dev_pct:.6f}",
        res["evals"], res["evals_to_best"], res["ls_evals"],
        f"{elapsed:.4f}", tour_str
    ]
    hist_obj = {
        "seed": seed,
        "history": downsample_history(res["history"], step=250)
    }
    return instance, algo, ls, csv_row, hist_obj


def load_completed(out_csv):
    done = set()
    if not os.path.exists(out_csv):
        return done
    with open(out_csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            done.add((r["instance"], r["algo"], int(r["ls"]), int(r["seed"])))
    return done


def run_batch(instances, algos, ls_list, seeds, max_evals, max_evals_ls, jobs, out_csv, hist_dir, data_dir="data", custom_D=None, custom_ref=None):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    os.makedirs(hist_dir, exist_ok=True)

    completed = load_completed(out_csv)
    tasks = []

    for inst in instances:
        if custom_D is not None and inst in custom_D:
            D = custom_D[inst]
            ref_km = custom_ref[inst]
        else:
            csv_path = os.path.join(data_dir, INSTANCE_FILES[inst])
            _, coords = load_cities(csv_path)
            D = dist_matrix(coords)
            ref_km = load_reference(inst, data_dir=data_dir)

        for algo in algos:
            if algo not in ALGO_REGISTRY:
                continue
            valid_ls = [0] if algo in ("random", "nn") else ls_list
            for ls in valid_ls:
                budget = max_evals_ls if ls == 1 else max_evals
                for seed in seeds:
                    if (inst, algo, ls, seed) not in completed:
                        tasks.append((inst, D, ref_km, algo, ls, seed, budget))

    if not tasks:
        print("Minden kért futás már szerepel a kimeneti fájlban.")
        return

    write_header = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
    with open(out_csv, "a", newline="", encoding="utf-8") as csv_fh:
        writer = csv.writer(csv_fh)
        if write_header:
            writer.writerow(CSV_HEADER)
            csv_fh.flush()

        pool_ctx = mp.Pool(processes=jobs) if jobs > 1 else None
        iterator = pool_ctx.imap_unordered(_worker, tasks) if pool_ctx else map(_worker, tasks)

        try:
            for idx, (inst, algo, ls, csv_row, hist_obj) in enumerate(iterator, 1):
                writer.writerow(csv_row)
                csv_fh.flush()

                jsonl_path = os.path.join(hist_dir, f"{inst}_{algo}_ls{ls}.jsonl")
                with open(jsonl_path, "a", encoding="utf-8") as jfh:
                    jfh.write(json.dumps(hist_obj) + "\n")

                if idx % 10 == 0 or idx == len(tasks):
                    print(f"[{idx}/{len(tasks)}] {inst} | {algo} (ls={ls}) | seed={csv_row[3]} -> {csv_row[4]} km")
        finally:
            if pool_ctx:
                pool_ctx.close()
                pool_ctx.join()


def main():
    parser = argparse.ArgumentParser(description="GA vs. MMAS kiserletfuttato")
    parser.add_argument("--instances", nargs="+", default=["tr14", "kp16", "hu20"])
    parser.add_argument("--algos", nargs="+", default=["ga", "mmas", "random", "nn"])
    parser.add_argument("--ls", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--seeds", default="0-29")
    parser.add_argument("--max-evals", type=int, default=50_000)
    parser.add_argument("--max-evals-ls", type=int, default=50_000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="results/all_runs.csv")
    parser.add_argument("--hist-dir", default="results/histories")
    parser.add_argument("--quick", action="store_true", help="Gyors probafutas (3 seed, 5000 evals)")
    args = parser.parse_args()

    seeds = [0, 1, 2] if args.quick else parse_seeds(args.seeds)
    max_evals = 5_000 if args.quick else args.max_evals
    max_evals_ls = 5_000 if args.quick else args.max_evals_ls

    run_batch(
        instances=args.instances,
        algos=args.algos,
        ls_list=args.ls,
        seeds=seeds,
        max_evals=max_evals,
        max_evals_ls=max_evals_ls,
        jobs=args.jobs,
        out_csv=args.out,
        hist_dir=args.hist_dir,
    )


if __name__ == "__main__":
    main()