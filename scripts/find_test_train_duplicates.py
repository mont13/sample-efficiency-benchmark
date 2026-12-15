#!/usr/bin/env python3
"""
Find test images whose stored bytes are identical to an image of the training split (SHA-256), per dataset.

The evaluated test split is the one the experiments use (for test splits above 5 000 images the same stratified
5 000-image subsample). Writes the exclusion list read by run_sample_efficiency.TestSet (configs/test_exclusions.json)
and a report with the class of each image on both sides and the duplicates inside the test split.

    python find_test_train_duplicates.py --out ../configs/test_exclusions.json --report dup_report.json DS1 DS2 DS3 DS5 DS6

ComSIS-2026-0791 revision, 14. 12. 2026: an independent check found 11 such images in the PlantDoc test split (DS3),
3 in DS2 and 1 in the evaluated part of DS6.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_sample_efficiency as rse  # noqa: E402


def evaluated_test(dataset_id, test_hf):
    if len(test_hf) > 5000:  # identical to run_sample_efficiency.run_experiment
        from sklearn.model_selection import train_test_split
        test_labels = test_hf["label"] if isinstance(test_hf["label"][0], int) else [str(l) for l in test_hf["label"]]
        _, test_idx = train_test_split(list(range(len(test_hf))), test_size=5000,
                                       random_state=rse.SPLIT_SEED, stratify=test_labels)
        return test_hf.select(test_idx), test_idx
    return test_hf, list(range(len(test_hf)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("datasets", nargs="+")
    a = ap.parse_args()
    with open(rse.CONFIG_PATH) as f:
        cfgs = json.load(f)
    excl = {"rule": "a test image is not evaluated when its stored bytes (SHA-256) are identical to those of an image "
                    "of the training split of the same source; positions refer to the evaluated test split",
            "found_by": "scripts/find_test_train_duplicates.py"}
    report = {}
    for ds in a.datasets:
        train_hf, test_full, class_names = rse.load_dataset_auto(ds, cfgs[ds])
        test_hf, test_idx = evaluated_test(ds, test_full)
        tr = rse.image_sha256(train_hf)
        te_all = rse.image_sha256(test_full)
        te = [te_all[i] for i in test_idx]
        tr_pos = defaultdict(list)
        for i, h in enumerate(tr):
            tr_pos[h].append(i)
        tr_labels, te_labels = list(train_hf["label"]), list(test_hf["label"])
        te_all_labels = list(test_full["label"])
        all_hits = sorted({h for h in te_all if h in tr_pos})
        ev_hits = [p for p, h in enumerate(te) if h in tr_pos]
        ev_set = set(ev_hits)
        pairs = [{"test_position": p, "test_index_in_split": int(test_idx[p]), "sha256": te[p],
                  "test_class": class_names[te_labels[p]] if te_labels[p] < len(class_names) else te_labels[p],
                  "train_indices": tr_pos[te[p]],
                  "train_classes": sorted({class_names[tr_labels[i]] for i in tr_pos[te[p]]})} for p in ev_hits]
        if ds == "DS2":
            original_train, original_test = train_hf["labels"], test_full["labels"]
            for pair in pairs:
                pair["validation_labels"] = [class_names[i] for i in original_test[pair["test_index_in_split"]]]
                pair["train_labels"] = [[class_names[i] for i in original_train[j]] for j in pair["train_indices"]]
        within = Counter(te)
        excl[ds] = {"n_excluded_evaluated": len(ev_hits), "sha256": sorted({te[p] for p in ev_hits}),
                    "n_test_evaluated": len(te), "n_test_after_exclusion": len(te) - len(ev_hits),
                    "n_test_split": len(te_all), "n_test_split_also_in_train": sum(h in tr_pos for h in te_all),
                    "test_split_sha256_also_in_train": all_hits}
        report[ds] = {"n_train": len(tr), "n_test_split": len(te_all), "n_test_evaluated": len(te),
                      "pairs": pairs,
                      "label_conflicts": sum(1 for q in pairs if q["test_class"] not in q["train_classes"]),
                      "classes_after_exclusion": len({te_labels[p] for p in range(len(te)) if p not in ev_set}),
                      "classes_in_test": len(set(te_labels)),
                      "duplicate_groups_inside_evaluated_test": sum(1 for c in within.values() if c > 1),
                      "images_in_such_groups": sum(c for c in within.values() if c > 1),
                      "duplicate_groups_inside_train": sum(1 for v in tr_pos.values() if len(v) > 1),
                      "test_classes_all": len(set(te_all_labels))}
        print(f"{ds}: train={len(tr)} test split={len(te_all)} evaluated={len(te)} "
              f"evaluated test images also in train={len(ev_hits)} (whole test split {excl[ds]['n_test_split_also_in_train']}) "
              f"label conflicts={report[ds]['label_conflicts']} classes {report[ds]['classes_in_test']}->"
              f"{report[ds]['classes_after_exclusion']} duplicate groups inside evaluated test="
              f"{report[ds]['duplicate_groups_inside_evaluated_test']}", flush=True)
    for path, obj in ((a.out, excl), (a.report, report)):
        with open(path, "w") as f:
            json.dump(obj, f, indent=1)


if __name__ == "__main__":
    main()
