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

Usage: see README.md (Reproducing tables, statistics and figures); REV_RESULTS_DIR must point to results/revision. Then
  pandoc out/supp/supplementary.md --columns=250 -s -o supplementary.tex && pdflatex supplementary.tex
"""
import argparse
import json
from decimal import Decimal, ROUND_HALF_UP, getcontext
import os
import re
import statistics as st
from pathlib import Path

# Keep per-seed scores decimal through aggregation and round only for display.
getcontext().rounding = ROUND_HALF_UP

DATASETS = ["DS1", "DS2", "DS3", "DS5", "DS6"]
PIPES = ["M-CNN", "M-ViT", "M-CLIP"]


def hi_coverage():
    """Datasets with complete fixed-epoch runs (both pipelines, ten seeds) at 50, 100 and all, read from the result files."""
    rev = os.environ.get("REV_RESULTS_DIR")
    if not rev:
        raise SystemExit("set REV_RESULTS_DIR to results/revision")
    have = {b: [] for b in ("50", "100", "all")}
    for ds in DATASETS:
        got = []
        for m in ("M-CNN", "M-ViT"):
            p = Path(rev) / f"fixed_epochs_hi_{ds}_{m}.json"
            c = json.loads(p.read_text(), parse_float=Decimal)["cells"] if p.exists() else {}
            got.append({b for b in have if sum(k.startswith(f"{b}_seed") and "accuracy" in v for k, v in c.items()) == 10})
        for b in got[0] & got[1]:
            have[b].append(ds)
    name = lambda d: "all datasets" if d == DATASETS else ", ".join(d[:-1]) + " and " + d[-1] if len(d) > 1 else "".join(d)
    if have["50"] == have["100"] == have["all"]:
        return f"budgets 50, 100 and all on {name(have['all'])}"
    assert have["50"] == have["100"], have
    return f"budgets 50 and 100 on {name(have['100'])} and the full training set on {name(have['all'])}"


NOT_RUN = " We did not run the full-data fixed-epoch control on DS2."
EPOCH_DS = "DS1"
BUDGETS = ["2", "5", "10", "20", "50", "100", "all"]


def cells(path):
    r = json.loads(Path(path).read_text(), parse_float=Decimal)
    res = r.get("results") or r.get("cells") or {}
    out = {}
    for k, v in res.items():
        if not isinstance(v, dict) or "accuracy" not in v:
            continue
        b = str(v.get("budget", k.split("_")[0]))
        out.setdefault(b, []).append((v["accuracy"], v.get("f1_macro")))
    return out


def fit_separators(text):
    """Pandoc sets relative column widths of wide pipe tables from the dashes of the separator row.
    Give every column as many dashes as its widest cell."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if not ln.startswith("|---") or i == 0:
            continue
        j = i + 1
        rows = [lines[i - 1]]
        while j < len(lines) and lines[j].startswith("|"):
            rows.append(lines[j]); j += 1
        cols = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        n = len(cols[0])
        w = [max(3, max(len(r[k]) for r in cols if k < len(r))) for k in range(n)]
        lines[i] = "|" + "|".join("-" * x for x in w) + "|"
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--friedman", nargs="*", default=[],
                    help="label=path/to/numbers.json, main-pipeline Friedman tests for dataset subsets")
    ap.add_argument("--former", default=None,
                    help="directory with main results of the datasets removed after the first version")
    ap.add_argument("--mapped", help="main results after the class-map correction, before the exclusion study")
    ap.add_argument("--before", default=None,
                    help="directory with the DS1 and DS3 main results from before the corrections of their test data")
    ap.add_argument("--former-names", default="DS4=PlantDoc Synthetic (21 classes),DS5=PlantVillage augmented (38 classes)")
    ap.add_argument("--report", default=Path(__file__).resolve().parents[1] / "configs/dup_report_20261214.json")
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
          "fontsize: 10pt",
          # small font and padding in all long tables
          "header-includes:",
          "  - \\usepackage{etoolbox}",
          "  - \\AtBeginEnvironment{longtable}{\\footnotesize}",
          "  - \\setlength{\\tabcolsep}{3pt}",
          "---", ""]
    L += ["## Notation", "",
          "All values are test accuracy or macro-F1, averaged over ten seeds (42, 101, 123, 202, 303, 404, 456, "
          "505, 606, 789) unless stated otherwise. Budgets are labeled samples per class; "
          "*all* is the full training set.", "",
          "We computed summaries from per-seed scores stored to four decimal places and used decimal half-up rounding only for display. "
          "Recalculating scores from individual predictions can change the last digit shown.", "",
          "- **M-CNN, M-ViT, M-CLIP**: the three pipelines of the main protocol (Section 3.2).",
          "- **M-CNN fixed, M-ViT fixed**: trained for a fixed 30 epochs without validation on all samples "
          "of the budget (budgets 2--20 on all datasets). **fixed+hi** denotes the same runs including "
          f"{hi_coverage()}." + NOT_RUN,
          "- **fixed p85**: fixed 30 epochs on the training subset of the main protocol, about 85% of the selected images "
          "(budgets 10 and 20).",
          f"- **fixed e15, fixed e60**: M-CNN fixed with 15 or 60 epochs ({EPOCH_DS}, budgets 2--20).",
          "- **EffNet-LR, ViT-LR, CLIP-LR**: identical L2-normalized logistic-regression probe on frozen "
          "EfficientNet-B0, ViT-B/16 and CLIP ViT-B/32 features with C = 1; **cvC**: C chosen by "
          "stratified k-fold cross-validation inside the training samples; **C0.1, C10, C100**: fixed C "
          "(sensitivity only); **matched**: probe fitted on the images M-CNN is trained on (all selected images at budgets 2 and 5, approximately 85% from 10 upward).",
          "- In difference tables, each cell is the mean paired difference in percentage points "
          "(first minus second pipeline) and, in brackets, the number of seeds in which the first "
          "pipeline was more accurate. A dash means that the control was not run at that budget.",
          "- At full data every seed uses the same training images. The ten M-CLIP records represent one "
          "deterministic fit. For fixed-C probes on all training images (including Tables S7–S17), "
          "a count out of ten records the repeated comparisons, not ten independent samples. On DS1, DS2, DS3 and DS6 the cross-validated probes and the "
          "C100 probes were fitted once (seed 42). Tables S30 and S31 compare one fit against one fit at this budget. "
          "In comparisons with ten fits, the single probe serves as a fixed reference for all ten. Table S32 gives "
          "the number of records in parentheses if fewer than ten. DS5 has ten records. "
          "A single cross-validation split gives no estimate of variation across folds.", "",
          "The inner validation sets and folds on DS1 and DS5 were split by image. Different views of the same "
          "leaf can occur on both sides of these internal splits.", ""]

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
    parts = re.split(r"^## ", s, flags=re.M)
    n = 1
    for part in parts:
        if not part.strip():
            continue
        title, _, body = part.partition("\n")
        n += 1
        L += [f"## Table S{n}. {title.strip()}", "", body.strip().replace("### ", "#### "), ""]
    if a.friedman:
        n += 1
        L += [f"## Table S{n}. Friedman tests of the three main pipelines for dataset subsets (datasets as blocks)", "",
              "| Budget | " + " | ".join(x.partition("=")[0] for x in a.friedman) + " |", "|---|" + "---|" * len(a.friedman)]
        frs = [json.loads(Path(x.partition("=")[2]).read_text(), parse_float=Decimal)["friedman"] for x in a.friedman]
        for b in BUDGETS:
            row = ["–" if not fr.get(b) else f"$\\chi^2$ = {fr[b]['chi2']:.2f}, p = {fr[b]['p']:.3f} (n = {fr[b]['n']})" for fr in frs]
            L.append(f"| {b} | " + " | ".join(row) + " |")
        L += ["", "n is the number of datasets with complete results at that budget.", ""]
    if a.former:
        names = dict(x.split("=", 1) for x in a.former_names.split(","))
        n += 1
        L += [f"## Table S{n}. Datasets of the first version that were removed: accuracy of the main pipelines "
              "(mean ± standard deviation over ten seeds)", "",
              "These datasets were published without a licence or provenance statement; the augmented "
              "PlantVillage collection also had no split that keeps augmented copies of one leaf on one side. "
              "They are not used anywhere else in the revised paper. "
              + " ".join(f"Former {ds}: {name}." for ds, name in names.items()), "",
              "| Dataset | Pipeline | " + " | ".join(BUDGETS) + " |", "|---|---|" + "---|" * len(BUDGETS)]
        for ds, name in names.items():
            for p in PIPES:
                c = cells(Path(a.former) / f"{ds}_{p}.json")
                row = []
                for b in BUDGETS:
                    acc = [x[0] for x in c.get(b, [])]
                    row.append("–" if not acc else f"{st.mean(acc):.3f} ± {st.stdev(acc):.3f}" if len(acc) > 1
                               else f"{acc[0]:.3f}")
                L.append(f"| former {ds} | {p} | " + " | ".join(row) + " |")
        L.append("")
    if a.before:
        n += 1
        L += [f"## Table S{n}. DS1 and DS3 before and after the corrections of the test data: main pipelines "
              "(mean ± standard deviation over ten seeds)", "",
              "DS1: 178 of the 611 test images show 37 leaves that also occur in the training split; they were removed, "
              "which leaves 433 test images. All removed images belong to the class healthy, whose share of the test split "
              "fell from 286 of 611 (46.8 %) to 108 of 433 (24.9 %). DS3: the test split lacks one of the 28 training "
              "classes and its class index had been built separately, so the labels of 20 of the 236 test images (two grape "
              "classes) were shifted. The corrected evaluation uses the training class map and averages macro-F1 over "
              "classes present in the test set. Previously classes found only in predictions also counted. Both DS3 rows "
              "use 236 images. The second row precedes the exclusions in Table S41. The sampling plan, seeds and "
              "training settings were retained. Refitting networks and probes can also change the predictions, so the "
              "differences in this table do not isolate the effect of relabeling.", ""]
        for k, metric in enumerate(("Accuracy", "Macro-F1")):
            L += [f"#### {metric}", "", "| DS | Pipeline | Test data | " + " | ".join(BUDGETS) + " |",
                  "|---|---|---|" + "---|" * len(BUDGETS)]
            for ds in ("DS1", "DS3"):
                for p in PIPES:
                    for label, src in (("before", cells(Path(a.before) / f"{ds}_{p}.json")), ("after", cells(Path(a.mapped) / f"{ds}_{p}.json") if ds == "DS3" and a.mapped else data[(ds, p)])):
                        assert all(len(src[b]) == 10 for b in BUDGETS), (ds, p, label)
                        v = {b: [x[k] for x in src[b]] for b in BUDGETS}
                        L.append(f"| {ds} | {p} | {label} | "
                                 + " | ".join(f"{st.mean(v[b]):.3f} ± {st.stdev(v[b]):.3f}" for b in BUDGETS) + " |")
            L.append("")
    if a.mapped:
        assert n == 40
        L += ["## Table S41. Test scores before and after excluding exact matches with training images", "",
              "Each pair uses the same predictions. SHA-256 comparisons removed 3 of 1,864 images on DS2, "
              "11 of 236 on DS3 and 1 of 5,000 on DS6. The retained sets have 1,861, 225 and 4,999 images. "
              "Both DS3 scores use the corrected map. Scores before exclusion can differ from Table S40 "
              "because the models were fitted again. The DS2 test set retains one internal pair. "
              "No match occurred in the evaluated DS1 or reconstructed DS5 sample. Five further matches on DS5 "
              "and one on DS6 fell outside the evaluated samples. We provide hashes and paired labels for "
              "the 15 excluded images and hashes alone for the six other matches.", "",
              "Entries are means over the available fits, before / after exclusion. The full-data cvC and "
              "C100 probes each use one fit. A dash indicates a control outside the design. "
              "The full-data fixed-epoch control on DS2 was not run. For frozen probes, full denotes all "
              "selected training images at that budget and matched denotes the main training subset.", ""]
        for ds in ("DS2", "DS3", "DS6"):
            models = {}
            for folder in (Path(a.main), Path(os.environ["REV_RESULTS_DIR"])):
                for path in sorted(folder.glob(f"*{ds}_*.json")):
                    if path.name.endswith(".preds.json"):
                        continue
                    d = json.loads(path.read_text(), parse_float=Decimal)
                    if d.get("experiment") == "frozen_lr":
                        name = d["backbone"] + "-LR " + d["variant"].replace("full_", "")
                    elif "experiment" in d:
                        name = d["method"] + " " + ("p85" if d["tag"] == "p85" else "fixed")
                    else:
                        name = d["method"]
                    dst = models.setdefault(name, {})
                    assert not dst.keys() & d["cells"].keys(), path
                    dst.update(d["cells"])
            for metric, title in (("accuracy", "Accuracy"), ("f1_macro", "Macro-F1")):
                L += [f"#### {ds}. {title}", "", "| Pipeline | " + " | ".join(BUDGETS) + " |",
                      "|---|" + "---|" * len(BUDGETS)]
                for name, result in models.items():
                    row = []
                    for b in BUDGETS:
                        fits = [v for k, v in result.items() if k.startswith(b + "_seed")]
                        row.append(" / ".join(f"{st.mean(v[m] for v in fits):.3f}"
                                            for m in (metric + "_full_test", metric)) if fits else "–")
                    L.append("| " + name + " | " + " | ".join(row) + " |")
                L.append("")
        report = json.loads(Path(a.report).read_text())
        num = json.loads(Path(a.summary).with_name("numbers.json").read_text(), parse_float=Decimal)
        L += ["## Table S42. Test images with byte-identical training copies", "",
              "Each prefix gives the first 12 hexadecimal digits of the SHA-256 digest. The DS2 validation split "
              "served as the test set. Each of these DS2 images has exactly one label in each split. "
              "We counted duplicate groups within training but did not examine their labels or effects.", "",
              "| Dataset | SHA-256 prefix | Test class | Training class |", "|---|---|---|---|"]
        for d in DATASETS:
            for q in report[d]["pairs"]:
                L.append(f"| {d} | {q['sha256'][:12]} | {q['test_class']} | {', '.join(q['train_classes'])} |")
        L += ["", "## Table S43. Fixed-epoch M-CNN minus tuned EffNet-LR on the same images", "",
              "Both methods use EfficientNet-B0 and all selected images. M-CNN uses the final weights after "
              "30 epochs. EffNet-LR selects C by cross-validation. Entries give percentage points and seed wins. "
              "We show three decimals for nonzero differences below 0.05 points to preserve their sign.", "",
              "| DS | " + " | ".join(BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
        for d in DATASETS:
            row = []
            for b in BUDGETS:
                v = num["protocol"][d]["fixed_vs_tuned_effnet"][b]
                if v is None:
                    row.append("–")
                else:
                    x = v["mean_pp"]
                    digits = 3 if 0 < abs(x) < Decimal(".05") else 1
                    row.append(f"{x:+.{digits}f} ({v['a_better']}/{v['n']})")
            L.append("| " + d + " | " + " | ".join(row) + " |")
        L += ["", "## Table S44. Budgets reaching 90% of each protocol's own full-data accuracy", "",
              "Each pair gives the first tested cap for the main protocol and its control. "
              "The controls use 30 fixed epochs for M-CNN and M-ViT and cross-validation of C for CLIP. "
              "Above 100 means no tested cap reached the target. A dash marks an unavailable full-data reference. "
              "Training images per class are averages before subsampling or validation.", "",
              "| Dataset | Images per class | M-CNN | M-ViT | CLIP |", "|---|---|---|---|---|"]
        for d in DATASETS:
            v = num["protocol"][d]
            row = [d, f"{Decimal(v['train_size']) / v['classes']:.1f}"]
            for p, control in zip(("M-CNN","M-ViT","M-CLIP"), ("M-CNN fixed+hi","M-ViT fixed+hi","CLIP-LR cvC")):
                row.append(num["thresholds"][f"{d}|{p}|90"] + " / " + (v["threshold90"][control] or "–"))
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    (out / "supplementary.md").write_text(fit_separators("\n".join(L)) + "\n")
    print("WROTE", out / "supplementary.md")


if __name__ == "__main__":
    main()
