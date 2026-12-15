#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""Extra numbers quoted in the ComSIS revision text that make_revision_tables.py does not print.

* agreement of accuracy and macro-F1 rankings of the main pipelines (dataset x budget cells)
* C chosen by inner cross-validation for the CLIP probe (how often C >= 10)
* macro-F1 versus accuracy at full data on the imbalanced dataset

Inputs: SE_RESULTS_DIR (main runs), REV_RESULTS_DIR (revision runs), SE_DATASETS (comma list).
"""
import json
from decimal import Decimal, ROUND_HALF_UP, getcontext
import os
import statistics
from pathlib import Path

import numpy as np

# Keep per-seed scores decimal through aggregation and round only for display.
getcontext().rounding = ROUND_HALF_UP

MAIN = Path(os.environ["SE_RESULTS_DIR"])
REV = Path(os.environ["REV_RESULTS_DIR"])
DATASETS = os.environ.get("SE_DATASETS", "DS1,DS2,DS3,DS5,DS6").split(",")
METHODS = ["M-CNN", "M-ViT", "M-CLIP"]
BUDGETS = ["2", "5", "10", "20", "50", "100", "all"]


def cells(path):
    d = json.load(open(path), parse_float=Decimal)
    return d.get("cells", d)


def mean_metric(c, bud, key):
    v = [x[key] for k, x in c.items() if k.startswith(f"{bud}_seed") and key in x]
    return statistics.mean(v) if v else None  # exact mean, as in make_supplementary.py


first_same = full_same = total = 0
changed = []
for ds in DATASETS:
    c = {m: cells(MAIN / f"{ds}_{m}.json") for m in METHODS}
    for bud in BUDGETS:
        acc = [mean_metric(c[m], bud, "accuracy") for m in METHODS]
        f1 = [mean_metric(c[m], bud, "f1_macro") for m in METHODS]
        if None in acc or None in f1:
            print(f"incomplete: {ds} {bud}")
            continue
        total += 1
        ra, rf = list(np.argsort(acc)[::-1]), list(np.argsort(f1)[::-1])
        first_same += ra[0] == rf[0]
        full_same += ra == rf
        if ra[0] != rf[0]:
            changed.append(f"{ds}@{bud}: acc {METHODS[ra[0]]}, F1 {METHODS[rf[0]]}")
print(f"F1 vs accuracy: same first place {first_same}/{total}, same full ranking {full_same}/{total}")
print("first place changed:", "; ".join(changed) or "none")

for bud in ["20", "50", "100", "all"]:
    n = ge10 = 0
    for ds in DATASETS:
        c = cells(REV / f"frozen_lr_{ds}_CLIP-LR_full_cvC.json")
        for k, x in c.items():
            if k.startswith(f"{bud}_seed") and "C" in x:
                n += 1
                ge10 += x["C"] >= 10
    print(f"CLIP-LR cvC budget {bud}: C >= 10 in {ge10} of {n} runs")

for ds in DATASETS:
    row = []
    for m in METHODS:
        c = cells(MAIN / f"{ds}_{m}.json")
        a, f = mean_metric(c, "all", "accuracy"), mean_metric(c, "all", "f1_macro")
        row.append(f"{m} acc {a:.3f} F1 {f:.3f}" if a is not None else f"{m} n/a")
    print(f"{ds} full data: " + ", ".join(row))
