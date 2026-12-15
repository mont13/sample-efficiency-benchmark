#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
ComSIS-2026-0791 revision: LaTeX tables and a plain summary from
  * main results with 10 seeds   (SE_RESULTS_DIR,  files <DS>_<method>.json)
  * revision experiments         (REV_RESULTS_DIR, files from run_revision_experiments.py)
Output goes to OUT_DIR (tables_main.tex, tables_revision.tex, summary.md, numbers.json).
"""
import statistics as st
import json
from decimal import Decimal, ROUND_HALF_UP, getcontext
import os
from pathlib import Path

import numpy as np
from scipy import stats

# Keep per-seed scores decimal through aggregation and round only for display.
getcontext().rounding = ROUND_HALF_UP

MAIN = Path(os.environ["SE_RESULTS_DIR"])
REV = Path(os.environ["REV_RESULTS_DIR"]) if os.environ.get("REV_RESULTS_DIR") else None
OUT = Path(os.environ.get("OUT_DIR", "."))
OUT.mkdir(parents=True, exist_ok=True)

# SE_DATASETS selects a subset, e.g. "DS2,DS3,DS5,DS6" for the Friedman tests without DS1
DATASETS = os.environ.get("SE_DATASETS", "DS1,DS2,DS3,DS5,DS6").split(",")
NAMES = {"DS1": "PlantVillage Apple", "DS2": "Plant Pathology 2021", "DS3": "PlantDoc Real",
         "DS5": "PlantVillage (34 cl.)", "DS6": "Insect Pests (HF)"}
CLASSES = {"DS1": 4, "DS2": 6, "DS3": 28, "DS5": 34, "DS6": 102}

METHODS = ["M-CNN", "M-ViT", "M-CLIP"]
BUDGETS = ["2", "5", "10", "20", "50", "100", "all"]
SEEDS = [42, 123, 456, 789, 101, 202, 303, 404, 505, 606]


def load(path):
    return json.load(open(path), parse_float=Decimal)["cells"] if path.exists() else {}


def scores(cells, budget, metric="accuracy"):
    v = [cells[f"{budget}_seed{s}"][metric] for s in SEEDS
         if f"{budget}_seed{s}" in cells and metric in cells[f"{budget}_seed{s}"]]
    return v if len(v) == len(SEEDS) or (budget == "all" and len(v) == 1) else None


def ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else None) if v else (None, None)


main = {ds: {m: load(MAIN / f"{ds}_{m}.json") for m in METHODS} for ds in DATASETS}
num = {"main": {}, "friedman": {}, "thresholds": {}, "revision": {}}

# ---------------- main results ----------------
for ds in DATASETS:
    for m in METHODS:
        for b in BUDGETS:
            num["main"][f"{ds}|{m}|{b}"] = ms(scores(main[ds][m], b))

for b in BUDGETS:
    rows = [[num["main"][f"{ds}|{m}|{b}"][0] for m in METHODS] for ds in DATASETS]
    rows = [r for r in rows if None not in r]
    if len(rows) < 3:
        continue
    mat = np.array(rows, dtype=float)
    chi, p = stats.friedmanchisquare(*mat.T)
    ranks = np.mean([stats.rankdata(-r) for r in mat], axis=0)
    res = {"n": len(rows), "chi2": float(chi), "p": float(p), "ranks": dict(zip(METHODS, map(float, ranks)))}
    if p < 0.05:
        import scikit_posthocs as sp
        nem = sp.posthoc_nemenyi_friedman(mat)
        res["nemenyi"] = {f"{METHODS[i]} vs {METHODS[j]}": float(nem.iloc[i, j])
                          for i in range(3) for j in range(i + 1, 3)}
    num["friedman"][b] = res


def threshold(cells, t):
    full = scores(cells, "all")
    if full is None:
        return None
    for b in ["2", "5", "10", "20", "50", "100"]:
        v = scores(cells, b)
        if v is not None and st.mean(v) >= Decimal(str(t)) * st.mean(full):
            return b
    return ">100"


for ds in DATASETS:
    for m in METHODS:
        for t in (0.85, 0.90, 0.95):
            num["thresholds"][f"{ds}|{m}|{int(t*100)}"] = threshold(main[ds][m], t)


def tx(v):
    return "n/a" if v is None else ("$>$100" if v == ">100" else str(v))


L = []
L.append("% Table 2 (tab:elbow90), 10 seeds\n\\begin{tabular}{llcccc}\n\\toprule\nID & Name & Classes & M-CNN & M-ViT & M-CLIP\\\\\n\\midrule")
for ds in DATASETS:
    L.append(f"{ds} & {NAMES[ds]} & {CLASSES[ds]} & " + " & ".join(tx(num['thresholds'][f'{ds}|{m}|90']) for m in METHODS) + "\\\\")
L.append("\\bottomrule\n\\end{tabular}\n")
L.append("% Sensitivity table (tab:elbow-sensitivity), 10 seeds")
for ds in DATASETS:
    for m in METHODS:
        L.append(f"{ds} & {m} & " + " & ".join(tx(num['thresholds'][f'{ds}|{m}|{t}']) for t in (85, 90, 95)) + "\\\\")
L.append("\n% Table 4 (tab:budget10), mean $\\pm$ SD over 10 seeds")
for ds in DATASETS:
    vals = [num["main"][f"{ds}|{m}|10"] for m in METHODS]
    best = METHODS[int(np.argmax([v[0] for v in vals]))]
    L.append(f"{ds} {NAMES[ds]} & {CLASSES[ds]} & " + " & ".join(f"${v[0]:.3f} \\pm {v[1]:.3f}$" for v in vals) + f" & {best}\\\\")
L.append("\n% Friedman (datasets as blocks, mean over 10 seeds)")
for b, r in num["friedman"].items():
    s = f"% budget {b}: n={r['n']} chi2={Decimal(str(r['chi2'])):.2f} p={Decimal(str(r['p'])):.3f} ranks " + ", ".join(f"{k} {Decimal(str(v)):.2f}" for k, v in r["ranks"].items())
    if "nemenyi" in r:
        s += " | Nemenyi " + ", ".join(f"{k} p={Decimal(str(v)):.3f}" for k, v in r["nemenyi"].items())
    L.append(s)
(OUT / "tables_main.tex").write_text("\n".join(L) + "\n")

# ---------------- revision experiments ----------------
S = ["# Revision experiments: summary (accuracy, mean over seeds; paired differences in percentage points)\n"]
if REV and REV.exists():
    def rv(name):
        return load(REV / name)

    variants = {
        "M-CNN fixed": lambda ds: rv(f"fixed_epochs_{ds}_M-CNN.json"),
        "M-ViT fixed": lambda ds: rv(f"fixed_epochs_{ds}_M-ViT.json"),
        "EffNet-LR": lambda ds: rv(f"frozen_lr_{ds}_EffNet-LR_full.json"),
        "ViT-LR": lambda ds: rv(f"frozen_lr_{ds}_ViT-LR_full.json"),
        "CLIP-LR": lambda ds: rv(f"frozen_lr_{ds}_CLIP-LR_full.json"),
        "CLIP-LR matched": lambda ds: rv(f"frozen_lr_{ds}_CLIP-LR_matched.json"),
        "EffNet-LR matched": lambda ds: rv(f"frozen_lr_{ds}_EffNet-LR_matched.json"),
        "EffNet-LR C0.1": lambda ds: rv(f"frozen_lr_{ds}_EffNet-LR_full_C0.1.json"),
        "EffNet-LR C10": lambda ds: rv(f"frozen_lr_{ds}_EffNet-LR_full_C10.json"),
        "CLIP-LR C0.1": lambda ds: rv(f"frozen_lr_{ds}_CLIP-LR_full_C0.1.json"),
        "CLIP-LR C10": lambda ds: rv(f"frozen_lr_{ds}_CLIP-LR_full_C10.json"),
        "ViT-LR C10": lambda ds: rv(f"frozen_lr_{ds}_ViT-LR_full_C10.json"),
        "EffNet-LR C100": lambda ds: rv(f"frozen_lr_{ds}_EffNet-LR_full_C100.json"),
        "CLIP-LR C100": lambda ds: rv(f"frozen_lr_{ds}_CLIP-LR_full_C100.json"),
        "ViT-LR C100": lambda ds: rv(f"frozen_lr_{ds}_ViT-LR_full_C100.json"),
        "EffNet-LR cvC": lambda ds: rv(f"frozen_lr_{ds}_EffNet-LR_full_cvC.json"),
        "CLIP-LR cvC": lambda ds: rv(f"frozen_lr_{ds}_CLIP-LR_full_cvC.json"),
        "ViT-LR cvC": lambda ds: rv(f"frozen_lr_{ds}_ViT-LR_full_cvC.json"),
        # fixed epochs: base (2..20) merged with tag hi (50..all; DS2 without all)
        "M-CNN fixed+hi": lambda ds: {**rv(f"fixed_epochs_{ds}_M-CNN.json"), **rv(f"fixed_epochs_hi_{ds}_M-CNN.json")},
        "M-ViT fixed+hi": lambda ds: {**rv(f"fixed_epochs_{ds}_M-ViT.json"), **rv(f"fixed_epochs_hi_{ds}_M-ViT.json")},
        "M-CNN fixed p85": lambda ds: rv(f"fixed_epochs_p85_{ds}_M-CNN.json"),
        "M-ViT fixed p85": lambda ds: rv(f"fixed_epochs_p85_{ds}_M-ViT.json"),
        "M-CNN fixed e15": lambda ds: rv(f"fixed_epochs_e15_{ds}_M-CNN.json"),
        "M-CNN fixed e60": lambda ds: rv(f"fixed_epochs_e60_{ds}_M-CNN.json"),
    }
    cells = {ds: {**{m: main[ds][m] for m in METHODS}, **{k: f(ds) for k, f in variants.items()}} for ds in DATASETS}
    # Keep one fit as one record. Compare a single full-data reference against each
    # available seed on the other side, or compare two single fits just once.
    def paired(ds, a, b, budget):
        def values(name):
            c = cells[ds][name]
            return {s: c[f"{budget}_seed{s}"]["accuracy"] for s in SEEDS
                    if "accuracy" in c.get(f"{budget}_seed{s}", {})}
        x, y = values(a), values(b)
        if budget == "all" and len(x) != len(y) and min(len(x), len(y)) == 1:
            if len(x) == 1:
                x = dict.fromkeys(y, x[42])
            else:
                y = dict.fromkeys(x, y[42])
        d = [x[s] - y[s] for s in SEEDS if s in x and s in y]
        if not d:
            return None
        return {"mean_pp": 100 * st.mean(d), "n": len(d), "a_better": int(sum(x > 0 for x in d))}

    # Keep the original table numbers. Compare like-for-like budgets, with each
    # control's own full-data score as the reference for the relative threshold.
    extra = num["protocol"] = {}
    for ds in DATASETS:
        c = cells[ds]
        fixed, tuned = "M-CNN fixed+hi", "EffNet-LR cvC"
        extra[ds] = {
            "threshold90": {p: threshold(c[p], 0.90) for p in (fixed, "M-ViT fixed+hi", "CLIP-LR cvC")},
            "fixed_vs_tuned_effnet": {b: paired(ds, fixed, tuned, b) for b in BUDGETS},
            "matched": {b: ms(scores(c["CLIP-LR matched"], b))[0] for b in BUDGETS},
            "train_size": json.loads((MAIN / f"{ds}_M-CNN.json").read_text())["train_size"],
            "classes": CLASSES[ds],
        }
    comparisons = [
        ("CLIP-LR", "M-CLIP", "CLIP probes with the same default C = 1"),
        ("M-CLIP", "CLIP-LR matched", "hold-out effect for CLIP (full vs M-CNN training part)"),
        ("M-CNN fixed", "M-CNN", "M-CNN: fixed 30 epochs on all budget samples vs main protocol"),
        ("M-ViT fixed", "M-ViT", "M-ViT: fixed 30 epochs on all budget samples vs main protocol"),
        ("M-CNN", "EffNet-LR", "adaptation: EfficientNet-B0 fine-tuned vs frozen+LR"),
        ("EffNet-LR", "CLIP-LR", "backbone under identical frozen+LR protocol: EffNet vs CLIP"),
        ("ViT-LR", "CLIP-LR", "backbone under identical frozen+LR protocol: ViT-B/16 vs CLIP"),
        ("ViT-LR", "M-ViT", "ViT-B/16 frozen: sklearn LR vs AdamW head with early stopping"),
        ("EffNet-LR C10", "EffNet-LR", "C sensitivity EffNet (10 vs 1)"),
        ("EffNet-LR C0.1", "EffNet-LR", "C sensitivity EffNet (0.1 vs 1)"),
        ("CLIP-LR C10", "CLIP-LR", "C sensitivity CLIP (10 vs 1)"),
        ("CLIP-LR C0.1", "CLIP-LR", "C sensitivity CLIP (0.1 vs 1)"),
        ("CLIP-LR cvC", "CLIP-LR", "CLIP: C by inner CV vs C=1"),
        ("EffNet-LR cvC", "EffNet-LR", "EffNet: C by inner CV vs C=1"),
        ("ViT-LR cvC", "ViT-LR", "ViT: C by inner CV vs C=1"),
        ("CLIP-LR C100", "CLIP-LR", "CLIP: C=100 vs C=1"),
        ("M-CNN", "CLIP-LR cvC", "M-CNN (main) vs CLIP probe with CV-chosen C"),
        ("M-CNN fixed+hi", "CLIP-LR cvC", "M-CNN fixed epochs vs CLIP probe with CV-chosen C"),
        ("M-CNN fixed+hi", "M-CLIP", "M-CNN fixed epochs vs M-CLIP (main)"),
        ("M-ViT fixed+hi", "M-CLIP", "M-ViT fixed epochs vs M-CLIP (main)"),
        ("M-CNN fixed+hi", "M-CNN", "M-CNN fixed epochs (including 50, 100 and all) vs main protocol"),
        ("M-ViT fixed+hi", "M-ViT", "M-ViT fixed epochs (including 50, 100 and all) vs main protocol"),
        ("M-CNN fixed p85", "M-CNN", "M-CNN fixed epochs on the same training subset vs main protocol (final vs selected weights)"),
        ("M-CNN fixed", "M-CNN fixed p85", "M-CNN fixed epochs: all samples vs the main subset (training subset and number of updates)"),
        ("M-ViT fixed p85", "M-ViT", "M-ViT fixed epochs on the same training subset vs main protocol"),
        ("M-CNN fixed e15", "M-CNN fixed", "M-CNN 15 vs 30 epochs"),
        ("M-CNN fixed e60", "M-CNN fixed", "M-CNN 60 vs 30 epochs"),
        ("M-CNN", "EffNet-LR cvC", "adaptation with CV-chosen C for the frozen probe"),
        ("EffNet-LR cvC", "CLIP-LR cvC", "backbone, identical probe with CV-chosen C: EffNet vs CLIP"),
        ("ViT-LR cvC", "CLIP-LR cvC", "backbone, identical probe with CV-chosen C: ViT vs CLIP"),
    ]
    for a, b, title in comparisons:
        S.append(f"\n## {a} minus {b}: {title}\n")
        S.append("| DS | " + " | ".join(BUDGETS) + " |\n|---|" + "---|" * len(BUDGETS))
        for ds in DATASETS:
            row = []
            for bud in BUDGETS:
                r = paired(ds, a, b, bud)
                num["revision"][f"{a}|{b}|{ds}|{bud}"] = r
                row.append("–" if r is None else f"{r['mean_pp']:+.1f} ({r['a_better']}/{r['n']})")
            S.append(f"| {ds} | " + " | ".join(row) + " |")

    S.append("\n## Absolute accuracy (mean over available seeds, n in brackets when < 10)\n")
    KEY = ["M-CNN", "M-CNN fixed+hi", "M-CNN fixed p85", "M-CNN fixed e15", "M-CNN fixed e60", "EffNet-LR", "EffNet-LR cvC",
           "M-ViT", "M-ViT fixed+hi", "ViT-LR", "ViT-LR cvC", "M-CLIP", "CLIP-LR cvC", "CLIP-LR C10", "CLIP-LR C100"]
    for ds in DATASETS:
        S.append(f"\n### {ds}\n\n| pipeline | " + " | ".join(BUDGETS) + " |\n|---|" + "---|" * len(BUDGETS))
        for name in KEY:
            c = cells[ds][name]
            row = []
            for bud in BUDGETS:
                v = [c[f"{bud}_seed{s}"]["accuracy"] for s in SEEDS if "accuracy" in c.get(f"{bud}_seed{s}", {})]
                row.append("–" if not v else f"{st.mean(v):.3f}" + ("" if len(v) == 10 else f" ({len(v)})"))
                num["revision"][f"abs|{name}|{ds}|{bud}"] = (st.mean(v), len(v)) if v else None
            S.append(f"| {name} | " + " | ".join(row) + " |")
        chosen = cells[ds]["CLIP-LR cvC"]
        cs = {bud: sorted({float(chosen[k]["C"]) for k in chosen if k.startswith(f"{bud}_seed") and "C" in chosen[k]}) for bud in BUDGETS}
        S.append(f"\nCLIP-LR cvC chosen C: " + "; ".join(f"{b}: {v}" for b, v in cs.items() if v))

    # Friedman across the three frozen backbones (identical protocol) and across all pipelines
    num["control_friedman"] = {}
    for label, group in [("frozen+LR backbones", ["EffNet-LR", "ViT-LR", "CLIP-LR"]),
                         ("frozen+LR backbones, CV-chosen C", ["EffNet-LR cvC", "ViT-LR cvC", "CLIP-LR cvC"]),
                         ("fine-tune vs frozen EffNet + CLIP", ["M-CNN", "EffNet-LR", "CLIP-LR"]),
                         ("main M-CNN, M-ViT vs CLIP with CV-chosen C", ["M-CNN", "M-ViT", "CLIP-LR cvC"]),
                         ("fixed-epoch M-CNN, M-ViT vs M-CLIP", ["M-CNN fixed+hi", "M-ViT fixed+hi", "M-CLIP"])]:
        S.append(f"\n## Friedman over {label} ({', '.join(group)}), datasets as blocks\n")
        for bud in BUDGETS:
            rows = []
            for ds in DATASETS:
                r = [scores(cells[ds][g], bud) for g in group]
                if None in r:
                    break
                rows.append([st.mean(x) for x in r])
            if len(rows) < len(DATASETS):
                S.append(f"- budget {bud}: not evaluated (these runs do not cover all datasets at this budget)")
                continue
            mat = np.array(rows, dtype=float)
            chi, p = stats.friedmanchisquare(*mat.T)
            ranks = np.mean([stats.rankdata(-r) for r in mat], axis=0)
            num["control_friedman"][f"{label}|{bud}"] = {"chi2": float(chi), "p": float(p),
                "ranks": dict(zip(group, map(float, ranks)))}
            S.append(f"- budget {bud}: chi2={Decimal(str(chi)):.2f} p={Decimal(str(p)):.3f}; mean ranks " + ", ".join(f"{g} {Decimal(str(k)):.2f}" for g, k in zip(group, ranks)))

    # Supplementary LaTeX: accuracy mean for all variants at budgets 2..100, all
    T = ["% Supplementary table: accuracy (mean over seeds) for all pipelines and controls",
         "\\begin{longtable}{ll" + "c" * len(BUDGETS) + "}", "\\toprule",
         "ID & Pipeline & " + " & ".join(BUDGETS) + "\\\\", "\\midrule"]
    for ds in DATASETS:
        for name in ["M-CNN", "M-CNN fixed+hi", "M-CNN fixed p85", "EffNet-LR", "EffNet-LR cvC", "M-ViT", "M-ViT fixed+hi",
                     "ViT-LR", "ViT-LR cvC", "M-CLIP", "CLIP-LR matched", "CLIP-LR cvC"]:
            vals = []
            for bud in BUDGETS:
                c = cells[ds][name]
                v = [c[f"{bud}_seed{s}"]["accuracy"] for s in SEEDS if "accuracy" in c.get(f"{bud}_seed{s}", {})]
                vals.append(f"{st.mean(v):.3f}" if v else "--")
            T.append(f"{ds} & {name} & " + " & ".join(vals) + "\\\\")
        T.append("\\midrule")
    T += ["\\bottomrule", "\\end{longtable}"]
    # compact control table for the main text: budgets 2, 10, 100
    def mean_of(ds, name, bud):
        c = cells[ds][name]
        v = [c[f"{bud}_seed{s}"]["accuracy"] for s in SEEDS if "accuracy" in c.get(f"{bud}_seed{s}", {})]
        return st.mean(v) if v else None
    CTRL = ["M-CNN", "M-CNN fixed+hi", "EffNet-LR cvC", "M-CLIP", "CLIP-LR cvC"]
    T += ["", "% Table (tab:controls): accuracy, mean over 10 seeds; fixed = 30 epochs without validation; cvC = C by inner CV",
          "\\begin{tabular}{llccccc}", "\\toprule",
          "ID & Budget & M-CNN & M-CNN fixed & EffNet-LR (CV $C$) & M-CLIP & CLIP-LR (CV $C$)\\\\", "\\midrule"]
    for ds in DATASETS:
        for bud in ["2", "10", "100"]:
            vals = [mean_of(ds, n, bud) for n in CTRL]
            best = max(v for v in vals if v is not None) if any(v is not None for v in vals) else None
            fmt = [("--" if v is None else (f"\\textbf{{{Decimal(str(v)):.3f}}}" if v == best else f"{Decimal(str(v)):.3f}")) for v in vals]
            T.append(f"{ds if bud == '2' else ''} & {bud} & " + " & ".join(fmt) + "\\\\")
        T.append("\\midrule" if ds != DATASETS[-1] else "\\bottomrule")
    T.append("\\end{tabular}")
    (OUT / "tables_revision.tex").write_text("\n".join(T) + "\n")

(OUT / "summary.md").write_text("\n".join(S) + "\n")
json.dump(num, open(OUT / "numbers.json", "w"), indent=1, default=float)
print((OUT / "tables_main.tex").read_text())
print("\n".join(S))
