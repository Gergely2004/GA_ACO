import argparse
import csv
import json
import os
import matplotlib.pyplot as plt
import numpy as np

CONFIG_ORDER = [
    ("ga", 0, "GA"),
    ("ga", 1, "GA+2opt"),
    ("mmas", 0, "MMAS"),
    ("mmas", 1, "MMAS+2opt"),
    ("random", 0, "Random"),
    ("nn", 0, "NN"),
]

COLORS = {
    "GA": "#1f77b4",
    "GA+2opt": "#0b3c6d",
    "MMAS": "#ff7f0e",
    "MMAS+2opt": "#b34d00",
    "Random": "#7f7f7f",
    "NN": "#2ca02c",
}


def load_runs(csv_path):
    runs = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            runs.append({
                "instance": row["instance"],
                "algo": row["algo"],
                "ls": int(row["ls"]),
                "seed": int(row["seed"]),
                "best_len": float(row["best_len"]),
                "dev_pct": float(row["dev_pct"]),
                "evals": int(row["evals"]),
                "evals_to_best": int(row["evals_to_best"]),
                "ls_evals": int(row["ls_evals"]),
                "time_s": float(row["time_s"]),
            })
    return runs


def load_history_file(jsonl_path):
    seeds_data = []
    if not os.path.exists(jsonl_path):
        return seeds_data
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            seeds_data.append(obj["history"])
    return seeds_data


def interpolate_histories(seeds_data, grid_step=250):
    if not seeds_data:
        return None, None, None, None

    max_eval = max(h[-1][0] for h in seeds_data if h)
    grid = np.arange(grid_step, max_eval + 1, grid_step)
    if len(grid) == 0:
        grid = np.array([max_eval])

    best_mat = []
    mean_mat = []
    div_mat = []

    for hist in seeds_data:
        if not hist:
            continue
        evals = np.array([row[0] for row in hist], dtype=float)
        bests = np.array([row[1] for row in hist], dtype=float)
        means = np.array([row[2] if row[2] is not None else np.nan for row in hist], dtype=float)
        divs = np.array([row[3] if row[3] is not None else np.nan for row in hist], dtype=float)

        # Lépcsős interpoláció (utolsó ismert érték tartása)
        idx = np.searchsorted(evals, grid, side="right") - 1
        idx = np.clip(idx, 0, len(evals) - 1)

        best_mat.append(bests[idx])
        mean_mat.append(means[idx])
        div_mat.append(divs[idx])

    return grid, np.array(best_mat), np.array(mean_mat), np.array(div_mat)


def plot_boxplot(runs, instance, out_dir):
    inst_runs = [r for r in runs if r["instance"] == instance]
    data = []
    labels = []
    box_colors = []

    for algo, ls, label in CONFIG_ORDER:
        vals = [r["dev_pct"] for r in inst_runs if r["algo"] == algo and r["ls"] == ls]
        if vals:
            data.append(vals)
            labels.append(label)
            box_colors.append(COLORS.get(label, "#333333"))

    if not data:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)

    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.0, label="Optimum (0%)")
    ax.set_title(f"Eltérés az optimumtól ({instance.upper()})")
    ax.set_ylabel("Eltérés az optimumtól (%)")
    ax.set_xlabel("Algoritmus / konfiguráció")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(out_dir, f"fig_boxplot_{instance}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_convergence_and_diversity(instance, hist_dir, out_dir):
    fig_conv, ax_conv = plt.subplots(figsize=(9, 5))
    fig_div, ax_div = plt.subplots(figsize=(9, 5))

    has_conv = False
    has_div = False

    for algo, ls, label in CONFIG_ORDER:
        if algo in ("random", "nn"):
            continue
        fname = f"{instance}_{algo}_ls{ls}.jsonl"
        seeds_data = load_history_file(os.path.join(hist_dir, fname))
        grid, best_mat, mean_mat, div_mat = interpolate_histories(seeds_data)
        if grid is None or len(best_mat) == 0:
            continue

        color = COLORS.get(label, None)

        # Konvergencia: medián + IQR (25-75%) + szaggatott populációátlag
        med = np.nanmedian(best_mat, axis=0)
        q1 = np.nanpercentile(best_mat, 25, axis=0)
        q3 = np.nanpercentile(best_mat, 75, axis=0)
        pop_mean = np.nanmean(mean_mat, axis=0)

        ax_conv.plot(grid, med, label=f"{label} (medián)", color=color, linewidth=2.0)
        ax_conv.fill_between(grid, q1, q3, color=color, alpha=0.2)
        if not np.all(np.isnan(pop_mean)):
            ax_conv.plot(grid, pop_mean, linestyle="--", color=color, alpha=0.75, linewidth=1.1,
                         label=f"{label} (pop. átlag)")
        has_conv = True

        # Diverzitás: medián + IQR
        if not np.all(np.isnan(div_mat)):
            div_med = np.nanmedian(div_mat, axis=0)
            div_q1 = np.nanpercentile(div_mat, 25, axis=0)
            div_q3 = np.nanpercentile(div_mat, 75, axis=0)

            ax_div.plot(grid, div_med, label=label, color=color, linewidth=2.0)
            ax_div.fill_between(grid, div_q1, div_q3, color=color, alpha=0.2)
            has_div = True

    if has_conv:
        ax_conv.set_title(f"Tanulási görbe – {instance.upper()} (medián és IQR)")
        ax_conv.set_xlabel("Kiértékelések száma (evals)")
        ax_conv.set_ylabel("Körút hossza (km)")
        ax_conv.grid(True, linestyle=":", alpha=0.6)
        ax_conv.legend(loc="upper right", fontsize=8.5, ncol=2)
        fig_conv.tight_layout()
        fig_conv.savefig(os.path.join(out_dir, f"fig_convergence_{instance}.png"), dpi=150)

    if has_div:
        ax_div.set_title(f"Populáció / hangyák diverzitása – {instance.upper()}")
        ax_div.set_xlabel("Kiértékelések száma (evals)")
        ax_div.set_ylabel("Átlagos páronkénti élkülönbség (0–1)")
        ax_div.set_ylim(-0.02, 1.02)
        ax_div.grid(True, linestyle=":", alpha=0.6)
        ax_div.legend(loc="upper right")
        fig_div.tight_layout()
        fig_div.savefig(os.path.join(out_dir, f"fig_diversity_{instance}.png"), dpi=150)

    plt.close(fig_conv)
    plt.close(fig_div)


def plot_success_rate(runs, instances, out_dir, tol_pct=0.01):
    active_configs = []
    for algo, ls, label in CONFIG_ORDER:
        if any(r["algo"] == algo and r["ls"] == ls for r in runs):
            active_configs.append((algo, ls, label))

    if not active_configs or not instances:
        return

    x = np.arange(len(instances))
    width = 0.8 / len(active_configs)

    fig, ax = plt.subplots(figsize=(9, 5))

    for idx, (algo, ls, label) in enumerate(active_configs):
        rates = []
        for inst in instances:
            sub = [r for r in runs if r["instance"] == inst and r["algo"] == algo and r["ls"] == ls]
            if not sub:
                rates.append(0.0)
            else:
                hits = sum(1 for r in sub if r["dev_pct"] <= tol_pct)
                rates.append(100.0 * hits / len(sub))

        offset = (idx - (len(active_configs) - 1) / 2.0) * width
        ax.bar(x + offset, rates, width, label=label, color=COLORS.get(label, None), alpha=0.85)

    ax.set_title("Optimum elérési arány (sikerarány, eltérés ≤ 0,01%)")
    ax.set_ylabel("Sikerarány (%)")
    ax.set_xlabel("Példány")
    ax.set_xticks(x)
    ax.set_xticklabels([inst.upper() for inst in instances])
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_success_rate.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Eredményábrák generálása GA vs. MMAS futásokból.")
    parser.add_argument("--runs", default="results/all_runs.csv", help="Futási eredmények CSV fájlja")
    parser.add_argument("--hist", default="results/histories", help="History JSONL fájlok mappája")
    parser.add_argument("--out", default="results", help="Kimeneti mappa az ábráknak")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.runs)

    preferred_order = ["tr14", "kp16", "hu20"]
    found_instances = sorted(
        {r["instance"] for r in runs},
        key=lambda inst: preferred_order.index(inst) if inst in preferred_order else 99,
    )

    for inst in found_instances:
        plot_boxplot(runs, inst, args.out)
        plot_convergence_and_diversity(inst, args.hist, args.out)

    plot_success_rate(runs, found_instances, args.out)
    print(f"Ábrák sikeresen legenerálva ide: {args.out}")


if __name__ == "__main__":
    main()