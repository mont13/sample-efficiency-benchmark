#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Historical three-seed analysis only. Use make_revision_tables.py for the revised paper.

Performs:
1. Friedman test + Nemenyi post-hoc across methods per budget level
2. 95% confidence intervals for each method-dataset-budget combination
3. Sensitivity analysis for elbow points at 85%, 90%, 95% thresholds

Usage:
    python statistical_tests.py

Output:
    - statistical_analysis.json (machine-readable)
    - Formatted tables to stdout
"""

import json
import os
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy import stats
import scikit_posthocs as sp

RESULTS_DIR = Path(os.environ.get("SE_RESULTS_DIR", Path(__file__).parent.parent / "results"))
OUTPUT_PATH = Path(os.environ.get("SE_OUTPUT", Path(__file__).parent.parent / "statistical_analysis.json"))

DATASETS = ["DS1", "DS2", "DS3", "DS5", "DS6"]
METHODS = ["M-CNN", "M-ViT", "M-CLIP"]
BUDGETS = ["2", "5", "10", "20", "50", "100", "all"]
SEEDS = [int(x) for x in os.environ.get("SE_SEEDS", "42,123,456").split(",")]
METRIC = "accuracy"  # primary metric


def load_all_results():
    """Load all result JSON files into a nested dict: {ds: {method: data}}."""
    results = {}
    for ds in DATASETS:
        results[ds] = {}
        for method in METHODS:
            fpath = RESULTS_DIR / f"{ds}_{method}.json"
            if fpath.exists():
                with open(fpath) as f:
                    results[ds][method] = json.load(f)
            else:
                print(f"WARNING: Missing {fpath}")
                results[ds][method] = None
    return results


def get_scores(data, budget, seeds=SEEDS, metric=METRIC):
    """Extract scores for a given budget across seeds. Returns list of floats or None."""
    if data is None:
        return None
    cells = data.get("cells", {})
    scores = []
    for seed in seeds:
        key = f"{budget}_seed{seed}"
        if key in cells and metric in cells[key]:
            scores.append(cells[key][metric])
        else:
            return None  # missing seed or error cell
    return scores


def compute_ci95(scores):
    """Compute 95% CI using t-distribution (df=n-1)."""
    n = len(scores)
    if n < 2:
        return None, None, None, None
    mean = np.mean(scores)
    std = np.std(scores, ddof=1)
    se = std / np.sqrt(n)
    t_val = stats.t.ppf(0.975, df=n - 1)
    ci_low = mean - t_val * se
    ci_high = mean + t_val * se
    return float(mean), float(std), float(ci_low), float(ci_high)


def friedman_nemenyi_per_budget(results):
    """
    For each budget level, run Friedman test across 3 methods x 6 datasets.

    Friedman test requires: for each 'block' (dataset), we have measurements
    for each 'treatment' (method). We use mean accuracy over seeds as the
    measurement for each method-dataset combination.

    This gives us a 6x3 matrix (6 datasets, 3 methods) per budget.
    """
    friedman_results = {}

    for budget in BUDGETS:
        # Build matrix: rows=datasets, cols=methods
        matrix = []  # list of [cnn_mean, vit_mean, clip_mean] per dataset
        valid_datasets = []

        for ds in DATASETS:
            row = []
            all_valid = True
            for method in METHODS:
                scores = get_scores(results[ds].get(method), budget)
                if scores is None:
                    all_valid = False
                    break
                row.append(np.mean(scores))
            if all_valid:
                matrix.append(row)
                valid_datasets.append(ds)

        if len(matrix) < 3:
            friedman_results[budget] = {
                "n_datasets": len(matrix),
                "skipped": True,
                "reason": "Too few datasets with complete data"
            }
            continue

        matrix = np.array(matrix)  # shape: (n_datasets, 3)

        # Friedman test
        stat, p_value = stats.friedmanchisquare(*matrix.T)

        result = {
            "n_datasets": len(valid_datasets),
            "datasets_used": valid_datasets,
            "friedman_statistic": float(stat),
            "friedman_p_value": float(p_value),
            "significant": p_value < 0.05,
        }

        # If significant, run Nemenyi post-hoc
        if p_value < 0.05:
            # scikit-posthocs Nemenyi test
            # Input: matrix where rows=blocks, cols=treatments
            nemenyi = sp.posthoc_nemenyi_friedman(matrix)

            # nemenyi returns a DataFrame with p-values
            posthoc = {}
            for i, m1 in enumerate(METHODS):
                for j, m2 in enumerate(METHODS):
                    if i < j:
                        pair_key = f"{m1} vs {m2}"
                        p = float(nemenyi.iloc[i, j])
                        posthoc[pair_key] = {
                            "p_value": p,
                            "significant": p < 0.05
                        }
            result["nemenyi_posthoc"] = posthoc

        # Also compute average ranks
        ranks = np.zeros_like(matrix)
        for i in range(matrix.shape[0]):
            ranks[i] = stats.rankdata(-matrix[i])  # rank 1 = best (highest acc)
        avg_ranks = ranks.mean(axis=0)
        result["average_ranks"] = {
            METHODS[k]: float(avg_ranks[k]) for k in range(3)
        }

        friedman_results[budget] = result

    return friedman_results


def compute_all_cis(results):
    """Compute 95% CIs for every method-dataset-budget combination."""
    ci_results = {}
    for ds in DATASETS:
        ci_results[ds] = {}
        for method in METHODS:
            ci_results[ds][method] = {}
            for budget in BUDGETS:
                scores = get_scores(results[ds].get(method), budget)
                if scores is None:
                    ci_results[ds][method][budget] = None
                    continue
                mean, std, ci_low, ci_high = compute_ci95(scores)
                ci_results[ds][method][budget] = {
                    "mean": mean,
                    "std": std,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "n_seeds": len(scores),
                    "scores": scores
                }
    return ci_results


def sensitivity_elbow_analysis(results):
    """
    Compute elbow points at 85%, 90%, 95% thresholds.

    Elbow point = lowest budget where mean accuracy >= threshold * full-data accuracy.
    """
    thresholds = [0.85, 0.90, 0.95]
    numeric_budgets = ["2", "5", "10", "20", "50", "100"]

    sensitivity = {}
    for ds in DATASETS:
        sensitivity[ds] = {}
        for method in METHODS:
            sensitivity[ds][method] = {}

            # Get full-data accuracy
            full_scores = get_scores(results[ds].get(method), "all")
            if full_scores is None:
                for t in thresholds:
                    sensitivity[ds][method][f"{int(t*100)}%"] = None
                continue

            full_mean = np.mean(full_scores)

            for t in thresholds:
                target = t * full_mean
                elbow = ">100"

                for b in numeric_budgets:
                    scores = get_scores(results[ds].get(method), b)
                    if scores is None:
                        continue
                    if np.mean(scores) >= target:
                        elbow = int(b)
                        break

                sensitivity[ds][method][f"{int(t*100)}%"] = elbow

    return sensitivity


def print_friedman_table(friedman_results):
    """Print formatted Friedman test results."""
    print("\n" + "=" * 90)
    print("FRIEDMAN TEST + NEMENYI POST-HOC (per budget level)")
    print("=" * 90)

    for budget in BUDGETS:
        res = friedman_results[budget]
        if res.get("skipped"):
            print(f"\nBudget={budget}: SKIPPED ({res['reason']})")
            continue

        sig_marker = "***" if res["significant"] else "n.s."
        print(f"\nBudget={budget}: chi2={res['friedman_statistic']:.3f}, "
              f"p={res['friedman_p_value']:.4f} {sig_marker} "
              f"(n={res['n_datasets']} datasets)")

        # Average ranks
        ranks = res["average_ranks"]
        rank_str = ", ".join(f"{m}: {r:.2f}" for m, r in
                           sorted(ranks.items(), key=lambda x: x[1]))
        print(f"  Average ranks: {rank_str}")

        if "nemenyi_posthoc" in res:
            print("  Nemenyi post-hoc:")
            for pair, info in res["nemenyi_posthoc"].items():
                sig = "*" if info["significant"] else "n.s."
                print(f"    {pair}: p={info['p_value']:.4f} {sig}")


def print_ci_table_at_budget(ci_results, budget="10"):
    """Print CI table for a specific budget."""
    print(f"\n{'=' * 100}")
    print(f"95% CONFIDENCE INTERVALS AT BUDGET={budget} SAMPLES/CLASS")
    print(f"{'=' * 100}")
    print(f"{'Dataset':<12} {'Method':<8} {'Mean':>8} {'Std':>8} {'95% CI Low':>12} {'95% CI High':>12}")
    print("-" * 70)

    for ds in DATASETS:
        for method in METHODS:
            ci = ci_results[ds][method].get(budget)
            if ci is None:
                print(f"{ds:<12} {method:<8} {'N/A':>8}")
                continue
            print(f"{ds:<12} {method:<8} {ci['mean']:>8.3f} {ci['std']:>8.3f} "
                  f"{ci['ci95_low']:>12.3f} {ci['ci95_high']:>12.3f}")
        print()


def print_sensitivity_table(sensitivity):
    """Print sensitivity analysis table for elbow points."""
    print(f"\n{'=' * 100}")
    print("SENSITIVITY ANALYSIS: ELBOW POINTS AT DIFFERENT THRESHOLDS")
    print(f"{'=' * 100}")

    thresholds = ["85%", "90%", "95%"]

    # Header
    header = f"{'Dataset':<8}"
    for t in thresholds:
        for m in METHODS:
            header += f" {m}@{t}".rjust(12)
    print(header)
    print("-" * (8 + 12 * 9))

    for ds in DATASETS:
        row = f"{ds:<8}"
        for t in thresholds:
            for method in METHODS:
                val = sensitivity[ds][method].get(t)
                if val is None:
                    row += f"{'N/A':>12}"
                else:
                    row += f"{str(val):>12}"
        print(row)


def print_sensitivity_markdown(sensitivity):
    """Print sensitivity table in markdown format for the article."""
    thresholds = ["85%", "90%", "95%"]

    print("\n\nMARKDOWN TABLE FOR ARTICLE:")
    print("| Dataset | Method | 85% threshold | 90% threshold | 95% threshold |")
    print("|---------|--------|:---:|:---:|:---:|")

    for ds in DATASETS:
        for method in METHODS:
            vals = []
            for t in thresholds:
                v = sensitivity[ds][method].get(t)
                if v is None:
                    vals.append("N/A")
                else:
                    vals.append(str(v))
            print(f"| {ds} | {method} | {vals[0]} | {vals[1]} | {vals[2]} |")


def main():
    print("Loading results...")
    results = load_all_results()

    # 1. Friedman + Nemenyi
    print("\n1. Running Friedman tests...")
    friedman_results = friedman_nemenyi_per_budget(results)
    print_friedman_table(friedman_results)

    # 2. Confidence intervals
    print("\n2. Computing 95% confidence intervals...")
    ci_results = compute_all_cis(results)
    print_ci_table_at_budget(ci_results, "10")
    print_ci_table_at_budget(ci_results, "50")

    # 3. Sensitivity analysis
    print("\n3. Running sensitivity analysis...")
    sensitivity = sensitivity_elbow_analysis(results)
    print_sensitivity_table(sensitivity)
    print_sensitivity_markdown(sensitivity)

    # Save all results
    output = {
        "friedman_nemenyi": friedman_results,
        "confidence_intervals": ci_results,
        "sensitivity_analysis": sensitivity,
        "metadata": {
            "metric": METRIC,
            "seeds": SEEDS,
            "datasets": DATASETS,
            "methods": METHODS,
            "budgets": BUDGETS,
        }
    }

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)

    print(f"\nResults saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
