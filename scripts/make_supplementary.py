#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""Supplementary material for the ComSIS revision (ComSIS-2026-0791).

Builds supplementary.md from
  - the ten-seed main results (results/main/DS*_M-*.json): accuracy and macro-F1 per budget,
  - the revision summary (summary.md from make_revision_tables.py): all control variants,
    paired differences with seed sign counts and Friedman tests.
Also prints how many dataset-budget cells have the same ranking of the three main pipelines by
accuracy and by macro-F1 (used in Section 5.1 of the manuscript).

Usage:
  python scripts/make_supplementary.py --main results/main --summary out/summary.md --out out/supp
  pandoc out/supp/supplementary.md --columns=250 -s -o supplementary.tex && pdflatex supplementary.tex
"""
import argparse
import json
import re
import statistics as st
from pathlib import Path

DATASETS = ["DS1", "DS2", "DS3", "DS4", "DS5", "DS6"]
PIPES = ["M-CNN", "M-ViT", "M-CLIP"]
BUDGETS = ["2", "5", "10", "20", "50", "100", "all"]


def cells(path):
    r = json.loads(Path(path).read_text())
    res = r.get("results") or r.get("cells") or {}
    out = {}
    for k, v in res.items():
        if not isinstance(v, dict) or "accuracy" not in v:
            continue
        b = str(v.get("budget", k.split("_")[0]))
        out.setdefault(b, []).append((v["accuracy"], v.get("f1_macro")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {(ds, p): cells(Path(a.main) / f"{ds}_{p}.json") for ds in DATASETS for p in PIPES}

    # ranking agreement accuracy vs macro-F1
    agree, total, differ = 0, 0, []
    for ds in DATASETS:
        for b in BUDGETS:
            acc = {p: st.mean(x[0] for x in data[(ds, p)][b]) for p in PIPES}
            f1 = {p: st.mean(x[1] for x in data[(ds, p)][b]) for p in PIPES}
            ra = sorted(PIPES, key=lambda p: -acc[p])
            rf = sorted(PIPES, key=lambda p: -f1[p])
            total += 1
            if ra == rf:
                agree += 1
            else:
                differ.append(f"{ds}/{b}: acc {ra} f1 {rf}")
    print(f"F1_RANK_AGREE {agree}/{total}")
    for d in differ:
        print("  differs:", d)

    L = []
    L += ["---",
          'title: "Supplementary material: How Many Labeled Samples Do Agricultural Image Classifiers '
          'Actually Need? A Cross-Method Sample Efficiency Benchmark"',
          "geometry: margin=2cm",
          "fontsize: 9pt",
          "---", ""]
    L += ["## Notation", "",
          "All values are test accuracy or macro-F1, averaged over ten seeds (42, 101, 123, 202, 303, 404, 456, "
          "505, 606, 789) unless stated otherwise. Budgets are labeled samples per class; "
          "*all* is the full training set.", "",
          "- **M-CNN, M-ViT, M-CLIP**: the three pipelines of the main protocol (Section 3.2).",
          "- **M-CNN fixed, M-ViT fixed**: trained for a fixed 30 epochs without validation on all samples "
          "of the budget (budgets 2--20 on all datasets). **fixed+hi** denotes the same runs including "
          "budgets 50, 100 and all on DS1, DS3 and DS4.",
          "- **fixed p85**: fixed 30 epochs on exactly the 85 % training part of the main protocol "
          "(budgets 10 and 20).",
          "- **fixed e15, fixed e60**: M-CNN fixed with 15 or 60 epochs (DS1 and DS4, budgets 2--20).",
          "- **EffNet-LR, ViT-LR, CLIP-LR**: identical L2-normalized logistic-regression probe on frozen "
          "EfficientNet-B0, ViT-B/16 and CLIP ViT-B/32 features with C = 1; **cvC**: C chosen by "
          "stratified k-fold cross-validation inside the training samples; **C0.1, C10, C100**: fixed C "
          "(sensitivity only); **matched**: probe fitted on the same 85 % as M-CNN.",
          "- In difference tables, each cell is the mean paired difference in percentage points "
          "(first minus second pipeline) and, in brackets, the number of seeds in which the first "
          "pipeline was more accurate. A dash means that the control was not run at that budget.",
          "- At full data the cross-validated probes were fitted once (seed 42); that value is paired "
          "with every seed of the other pipeline.", ""]

    L += ["## Table S1. Macro-F1 of the main pipelines (mean ± standard deviation over ten seeds)", ""]
    L += ["| DS | Pipeline | " + " | ".join(BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
    for ds in DATASETS:
        for p in PIPES:
            row = []
            for b in BUDGETS:
                f = [x[1] for x in data[(ds, p)][b]]
                row.append(f"{st.mean(f):.3f} ± {st.stdev(f):.3f}")
            L.append(f"| {ds} | {p} | " + " | ".join(row) + " |")
    L += ["", f"The ranking of the three pipelines by macro-F1 equals the ranking by accuracy in {agree} "
          f"of {total} dataset--budget cells.", ""]

    # revision summary: renumber and retitle sections
    s = Path(a.summary).read_text()
    s = re.sub(r"^# .*\n", "", s, count=1)
    s = s.replace("CLIP-LR full must reproduce M-CLIP", "CLIP-LR with C = 1 reproduces M-CLIP")
    parts = re.split(r"^## ", s, flags=re.M)
    n = 1
    for part in parts:
        if not part.strip():
            continue
        title, _, body = part.partition("\n")
        n += 1
        L += [f"## Table S{n}. {title.strip()}", "", body.strip().replace("### ", "#### "), ""]
    (out / "supplementary.md").write_text("\n".join(L) + "\n")
    print("WROTE", out / "supplementary.md")


if __name__ == "__main__":
    main()
