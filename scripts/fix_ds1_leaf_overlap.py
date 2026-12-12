#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Remove from the DS1 test split (PlantVillage Apple, 4 classes, dataset authors' split) every image of a physical leaf
that also occurs in the training split. Same pinned revision and matching rule as download_plantvillage_noapple.py (DS5).
The images are MOVED, never deleted:
  <ds1>/test/<class>/<file>  ->  <ds1>/test_removed_leaf_overlap/<class>/<file>
  <ds1>/test_removed_leaf_overlap.txt   (list, lines of the authors' split file)
  <ds1>/leaf_overlap_manifest.json      (counts before and after, checks)
Usage:  fix_ds1_leaf_overlap.py <ds1 dir>            dry run: only the checks and counts
        fix_ds1_leaf_overlap.py <ds1 dir> --apply    move the images (safe to repeat)
        fix_ds1_leaf_overlap.py <ds1 dir> --restore  move everything back
Standard library only.
"""
import argparse
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
BASE_URL = f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{REVISION}"
EXPECTED = {"train": 2560, "test": 611, "removed": 178, "leaves": 37}


def fetch(rel: str) -> str:
    req = urllib.request.Request(f"{BASE_URL}/{rel}", headers={"Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    if raw[:2] == b"\x1f\x8b":
        import gzip
        raw = gzip.decompress(raw)
    return raw.decode("utf-8")


def norm(t: str) -> str:
    return "".join(ch for ch in t.lower() if ch.isalnum())


def files(d: Path) -> set:
    return {f"{p.parent.name}/{p.name}" for p in d.glob("*/*") if p.is_file()} if d.is_dir() else set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ds1", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    test, gone = a.ds1 / "test", a.ds1 / "test_removed_leaf_overlap"

    if a.restore:
        for rel in sorted(files(gone)):
            dst = test / rel
            if dst.exists():
                raise SystemExit(f"refusing to overwrite {dst}")
            (gone / rel).rename(dst)
        print("restored, test images now:", len(files(test)))
        return 0

    lists = {}
    for split in ("train", "test"):
        rows = [l.strip() for l in fetch(f"splits/color_{split}.txt").splitlines() if l.strip()]
        lists[split] = {"/".join(l.split("/")[2:4]): l for l in rows if l.split("/")[2].startswith("Apple___")}
    raw = json.loads(fetch("leaf_grouping/leaf-map.json"))
    leaf_map = {norm(k): (v[0] if isinstance(v, list) and v else str(v)) for k, v in raw.items()}

    def leaf(rel):
        return leaf_map.get(norm(rel.split("/")[1].split("___", 1)[-1].rsplit(".", 1)[0]))

    leaves = {s: defaultdict(list) for s in lists}
    no_leaf = Counter()
    for s, rows in lists.items():
        for rel in rows:
            l = leaf(rel)
            if l is None:
                no_leaf[s] += 1
            else:
                leaves[s][str(l)].append(rel)
    overlap = sorted(set(leaves["train"]) & set(leaves["test"]))
    remove = sorted(r for l in overlap for r in leaves["test"][l])

    # the images on disk must be exactly the authors' split (before or after this fix)
    on_train, on_test, on_gone = files(a.ds1 / "train"), files(test), files(gone)
    checks = {
        "train_on_disk_equals_split_list": on_train == set(lists["train"]),
        "test_plus_removed_equals_split_list": (on_test | on_gone) == set(lists["test"]) and not (on_test & on_gone),
        "removed_dir_is_subset_of_rule": on_gone <= set(remove),
        "expected_counts": [len(lists["train"]), len(lists["test"]), len(remove), len(overlap)] == list(EXPECTED.values()),
    }
    print(json.dumps({"checks": checks, "images_without_leaf_id": dict(no_leaf), "to_remove": len(remove),
                      "already_moved": len(on_gone)}, indent=1))
    if not all(checks.values()):
        return 1
    if not a.apply:
        print("dry run, nothing moved")
        return 0

    for rel in remove:
        if rel in on_gone:
            continue
        (gone / rel).parent.mkdir(parents=True, exist_ok=True)
        (test / rel).rename(gone / rel)
    after = files(test)
    left = {str(leaf(r)) for r in after} & {str(leaf(r)) for r in on_train}
    ok = after == set(lists["test"]) - set(remove) and files(gone) == set(remove) and not left
    (a.ds1 / "test_removed_leaf_overlap.txt").write_text("\n".join(lists["test"][r] for r in remove) + "\n")
    per = lambda rels: dict(sorted(Counter(r.split("/")[0] for r in rels).items()))
    man = {"source": "huggingface.co/datasets/mohanty/PlantVillage", "revision": REVISION,
           "rule": "test images whose leaf id (leaf_grouping/leaf-map.json) also occurs in the training split",
           "overlapping_leaves": len(overlap), "n_train": len(on_train), "n_test_before": len(lists["test"]),
           "n_test_removed": len(remove), "n_test_after": len(after), "classes_in_test_after": len(per(after)),
           "train_per_class": per(on_train), "test_before_per_class": per(lists["test"]),
           "removed_per_class": per(remove), "test_after_per_class": per(after),
           "leaves_shared_after": len(left), "ok": ok}
    (a.ds1 / "leaf_overlap_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
