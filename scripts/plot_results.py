#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Generate publication-ready sample efficiency plots from experiment results.

Produces:
  - Fig 1: Accuracy vs. samples/class (one subplot per dataset, lines per method)
  - Fig 2: Elbow point vs. number of classes
  - Table 2: Elbow points (budget for ≥90% of full-data accuracy)
  - Table 3: Accuracy at 10 samples/class
"""

import statistics as st
import json
from decimal import Decimal, ROUND_HALF_UP, getcontext
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Keep per-seed scores decimal through aggregation and round only for display.
getcontext().rounding = ROUND_HALF_UP

RESULTS_DIR = Path(os.environ.get("SE_RESULTS_DIR", Path(__file__).parent.parent / "results"))
PLOTS_DIR = Path(os.environ.get("SE_PLOTS_DIR", Path(__file__).parent.parent / "article" / "figures"))
TABLES_DIR = Path(os.environ.get("SE_TABLES_DIR", Path(__file__).parent.parent / "article" / "tables"))

DATASETS = os.environ.get("SE_DATASETS", "DS1,DS2,DS3,DS5,DS6").split(",")
METHODS = ["M-CNN", "M-ViT", "M-CLIP"]
BUDGETS = [2, 5, 10, 20, 50, 100]  # "all" handled separately

COLORS = {"M-CNN": "#e74c3c", "M-ViT": "#3498db", "M-CLIP": "#2ecc71"}
MARKERS = {"M-CNN": "s", "M-ViT": "^", "M-CLIP": "o"}
LABELS = {"M-CNN": "EfficientNet-B0 (CNN)", "M-ViT": "ViT-B/16 (ViT)", "M-CLIP": "CLIP ViT-B/32"}

DS_NAMES = {
    "DS1": "PlantVillage Apple\n(4 cls)",
    "DS2": "Plant Pathology 2021\n(6 cls)",
    "DS3": "PlantDoc Real\n(28 cls)",
    "DS5": "PlantVillage\n(34 cls)",
    "DS6": "Insect Pests (HF)\n(102 cls)",
}

DS_CLASSES = {"DS1": 4, "DS2": 6, "DS3": 28, "DS5": 34, "DS6": 102}


def load_results():
    """Load all result JSONs into structured dict."""
    data = {}
    for ds in DATASETS:
        data[ds] = {}
        for method in METHODS:
            fpath = RESULTS_DIR / f"{ds}_{method}.json"
            if fpath.exists():
                with open(fpath) as f:
                    data[ds][method] = json.load(f, parse_float=Decimal)
            else:
                data[ds][method] = None
    return data


def extract_curve(result_json, metric="accuracy"):
    """Extract (budgets, mean, std) from result cells."""
    if result_json is None:
        return [], [], []

    cells = result_json.get("cells", {})
    budget_vals = {}

    for key, cell in cells.items():
        if "error" in cell:
            continue
        budget = cell["budget"]
        val = cell.get(metric, cell.get("accuracy"))
        if budget not in budget_vals:
            budget_vals[budget] = []
        budget_vals[budget].append(val)

    budgets_sorted = []
    means = []
    stds = []

    for b in [str(x) for x in BUDGETS] + ["all"]:
        if b in budget_vals and len(budget_vals[b]) > 0:
            budgets_sorted.append(b)
            means.append(st.mean(budget_vals[b]))
            stds.append(st.stdev(budget_vals[b]) if len(budget_vals[b]) > 1 else 0.0)  # sample SD, as in the tables

    return budgets_sorted, means, stds


def plot_efficiency_curves(data):
    """Fig 1: Accuracy vs samples/class — one panel per dataset."""
    available_ds = [ds for ds in DATASETS if any(data[ds][m] is not None for m in METHODS)]
    n_ds = len(available_ds)
    if n_ds == 0:
        print("No data available for plotting.")
        return

    ncols = min(3, n_ds)
    nrows = (n_ds + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)

    for i, ds in enumerate(available_ds):
        row, col = divmod(i, ncols)
        ax = axes[row][col]
        ax.set_title(DS_NAMES[ds], fontsize=11, fontweight="bold")

        for method in METHODS:
            budgets, means, stds = extract_curve(data[ds][method])
            if not budgets:
                continue

            x_labels = budgets
            x_pos = list(range(len(x_labels)))
            means_arr = np.array(means, dtype=float)
            stds_arr = np.array(stds, dtype=float)

            ax.plot(x_pos, means_arr, marker=MARKERS[method], color=COLORS[method],
                    label=LABELS[method], linewidth=2, markersize=6)
            ax.fill_between(x_pos, means_arr - stds_arr, means_arr + stds_arr,
                            color=COLORS[method], alpha=0.15)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels, rotation=45, fontsize=9)

        ax.set_xlabel("Samples per class", fontsize=10)
        if col == 0:
            ax.set_ylabel("Test Accuracy", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

    # Hide unused subplots
    for i in range(n_ds, nrows * ncols):
        row, col = divmod(i, ncols)
        axes[row][col].set_visible(False)

    # Legend: in the first unused panel if there is one, otherwise below the grid
    handles, labels = axes[0][0].get_legend_handles_labels()
    if n_ds < nrows * ncols:
        row, col = divmod(n_ds, ncols)
        spare = axes[row][col]
        spare.set_visible(True)
        spare.axis("off")
        spare.legend(handles, labels, loc="center", fontsize=12, frameon=False)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10,
                   bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / "fig1_efficiency_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "fig1_efficiency_curves.pdf", bbox_inches="tight")
    print(f"Saved: {PLOTS_DIR / 'fig1_efficiency_curves.png'}")
    plt.close()


def plot_elbow_vs_classes(data):
    """Fig 2: Grouped bar chart of relative 90% attainment thresholds per dataset, in dataset-ID order."""
    ds_order = ["DS1", "DS2", "DS3", "DS5", "DS6"]
    ds_labels = {
        "DS1": "DS1\nPlantVillage Apple\n(4 classes)",
        "DS5": "DS5\nPlantVillage\n(34 classes)",
        "DS3": "DS3\nPlantDoc Real\n(28 classes)",
        "DS2": "DS2\nPlant Path. 2021\n(6 classes)",
        "DS6": "DS6\nInsect Pests (HF)\n(102 classes)",
    }
    ds_order = [d for d in ds_order if d in DATASETS]
    SENTINEL = 150  # visual height for ">100"

    # Compute elbow values for all datasets and methods
    elbows = {}
    for ds in ds_order:
        elbows[ds] = {}
        for method in METHODS:
            budgets, means, stds = extract_curve(data[ds][method])
            if not budgets or "all" not in budgets:
                elbows[ds][method] = SENTINEL
                continue
            full_acc = means[budgets.index("all")]
            target = full_acc * Decimal("0.90")
            elbow = SENTINEL
            for b, m in zip(budgets, means):
                if b == "all":
                    continue
                if m >= target:
                    elbow = int(b)
                    break
            elbows[ds][method] = elbow

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ds_order))
    width = 0.25

    # A threshold not reached by 100 samples/class has no value: draw a hatched bar up to the largest tested
    # budget (100) with an upward arrow and the label ">100" instead of an invented height.
    for i, method in enumerate(METHODS):
        vals = [elbows[ds][method] for ds in ds_order]
        heights = [100 if v > 100 else v for v in vals]
        bars = ax.bar(x + i * width - width, heights, width,
                      label=LABELS[method], color=COLORS[method],
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if val > 100:
                bar.set_hatch("///")
                bar.set_alpha(0.55)
                ax.annotate("", xy=(bar.get_x() + bar.get_width() / 2, 112),
                            xytext=(bar.get_x() + bar.get_width() / 2, 101),
                            arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
                ax.text(bar.get_x() + bar.get_width() / 2, 113, ">100",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                        str(int(val)), ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("Samples per class for 90% of\nthe pipeline's own full-data accuracy", fontsize=10)
    ax.set_title("Relative 90% attainment threshold by dataset", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([ds_labels[ds] for ds in ds_order], fontsize=8)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_ylim(0, 125)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "fig2_elbow_vs_classes.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "fig2_elbow_vs_classes.pdf", bbox_inches="tight")
    print(f"Saved: {PLOTS_DIR / 'fig2_elbow_vs_classes.png'}")
    plt.close()


def compute_elbow_table(data):
    """Table 2: Budget for ≥90% of full-data accuracy."""
    lines = []
    lines.append("| Dataset | Classes | M-CNN Elbow | M-ViT Elbow | M-CLIP Elbow |")
    lines.append("|---------|---------|-------------|-------------|--------------|")

    print("\n" + "=" * 80)
    print("Table 2: Elbow Points (Budget for ≥90% of full-data accuracy)")
    print("=" * 80)
    print(f"{'Dataset':<25} {'Cls':>4} {'M-CNN':>10} {'M-ViT':>10} {'M-CLIP':>10}")
    print("-" * 65)

    for ds in DATASETS:
        row_vals = []
        for method in METHODS:
            budgets, means, stds = extract_curve(data[ds][method])
            if not budgets or "all" not in budgets:
                row_vals.append("—")
                continue
            full_acc = means[budgets.index("all")]
            target = full_acc * Decimal("0.90")
            elbow = ">100"
            for b, m in zip(budgets, means):
                if b == "all":
                    continue
                if m >= target:
                    elbow = b
                    break
            row_vals.append(str(elbow))

        ds_short = DS_NAMES[ds].split("\n")[0]
        print(f"{ds_short:<25} {DS_CLASSES[ds]:>4} {row_vals[0]:>10} {row_vals[1]:>10} {row_vals[2]:>10}")
        lines.append(f"| {ds_short} | {DS_CLASSES[ds]} | {row_vals[0]} | {row_vals[1]} | {row_vals[2]} |")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "table2_elbow_points.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved: {TABLES_DIR / 'table2_elbow_points.md'}")


def compute_low_data_table(data):
    """Table 3: Accuracy at 10 samples/class."""
    lines = []
    lines.append("| Dataset | Classes | M-CNN (10) | M-ViT (10) | M-CLIP (10) | Best |")
    lines.append("|---------|---------|------------|------------|-------------|------|")

    print("\n" + "=" * 80)
    print("Table 3: Accuracy at 10 samples/class (mean ± std)")
    print("=" * 80)
    print(f"{'Dataset':<25} {'Cls':>4} {'M-CNN':>18} {'M-ViT':>18} {'M-CLIP':>18}")
    print("-" * 85)

    for ds in DATASETS:
        row_vals = []
        row_means = []
        for method in METHODS:
            result = data[ds].get(method)
            if result is None:
                row_vals.append("—")
                row_means.append(-1)
                continue
            cells = result.get("cells", {})
            accs = [c["accuracy"] for k, c in cells.items()
                    if c.get("budget") == "10" and "accuracy" in c]
            if accs:
                m, s = st.mean(accs), (st.stdev(accs) if len(accs) > 1 else 0)
                row_vals.append(f"{m:.3f} ± {s:.3f}")
                row_means.append(m)
            else:
                row_vals.append("—")
                row_means.append(-1)

        best_idx = np.argmax(row_means)
        best = METHODS[best_idx] if row_means[best_idx] > 0 else "—"
        ds_short = DS_NAMES[ds].split("\n")[0]
        print(f"{ds_short:<25} {DS_CLASSES[ds]:>4} {row_vals[0]:>18} {row_vals[1]:>18} {row_vals[2]:>18}")
        lines.append(f"| {ds_short} | {DS_CLASSES[ds]} | {row_vals[0]} | {row_vals[1]} | {row_vals[2]} | {best} |")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "table3_low_data.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved: {TABLES_DIR / 'table3_low_data.md'}")


def print_full_summary(data):
    """Print full results table for all datasets."""
    print("\n" + "=" * 90)
    print("Full Results Summary (mean ± sample SD across seeds)")
    print("=" * 90)

    for ds in DATASETS:
        ds_short = DS_NAMES[ds].split("\n")[0]
        any_data = any(data[ds][m] is not None for m in METHODS)
        if not any_data:
            continue

        print(f"\n--- {ds_short} ({DS_CLASSES[ds]} classes) ---")
        header = f"{'Budget':<10}"
        for method in METHODS:
            header += f" {method:>20}"
        print(header)
        print("-" * 70)

        for b in [str(x) for x in BUDGETS] + ["all"]:
            row = f"{b:<10}"
            for method in METHODS:
                result = data[ds].get(method)
                if result is None:
                    row += f" {'—':>20}"
                    continue
                cells = result.get("cells", {})
                accs = [c["accuracy"] for k, c in cells.items()
                        if c.get("budget") == b and "accuracy" in c]
                if accs:
                    row += f" {st.mean(accs):.4f} ± {(st.stdev(accs) if len(accs) > 1 else 0):.4f}  "
                else:
                    row += f" {'err/skip':>20}"
            print(row)


def export_csv(data):
    """Export all results to CSV for easy analysis."""
    import csv
    csv_path = TABLES_DIR / "all_results.csv"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "classes", "method", "budget", "seed",
                         "accuracy", "f1_macro", "n_train", "time_s"])

        for ds in DATASETS:
            for method in METHODS:
                result = data[ds].get(method)
                if result is None:
                    continue
                for key, cell in result.get("cells", {}).items():
                    if "error" in cell:
                        continue
                    writer.writerow([
                        ds, DS_CLASSES[ds], method, cell["budget"], cell["seed"],
                        cell.get("accuracy", ""), cell.get("f1_macro", ""),
                        cell.get("n_train_samples", ""), cell.get("time_s", "")
                    ])

    print(f"\nExported: {csv_path}")


if __name__ == "__main__":
    data = load_results()
    plot_efficiency_curves(data)
    plot_elbow_vs_classes(data)
    compute_elbow_table(data)
    compute_low_data_table(data)
    export_csv(data)
    print_full_summary(data)
