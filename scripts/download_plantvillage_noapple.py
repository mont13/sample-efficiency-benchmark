#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Prepare DS5: PlantVillage color images of all NON-Apple classes (34 classes),
with the dataset authors' train/test split lists. Test images of leaves that also occur in training are removed.
The four Apple classes are excluded because they form DS1.

Source: huggingface.co/datasets/mohanty/PlantVillage at a pinned revision (CC BY-SA 3.0). The images are only in
data.zip (about 2.2 GB), so the script downloads that one file, the split lists and leaf_grouping/leaf-map.json,
extracts the listed non-Apple color images and removes test images whose leaf_id also occurs in training.

Output:
  data/plantvillage_noapple/{train,test}/<class>/<file>
  data/plantvillage_noapple/manifest.json   (counts per class, leaf-overlap check, revision)
"""
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import requests

REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"  # same pinned revision as DS1
BASE_URL = f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{REVISION}"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "plantvillage_raw"
OUT_DIR = DATA_DIR / "plantvillage_noapple"
FILES = ["splits/color_train.txt", "splits/color_test.txt", "leaf_grouping/leaf-map.json", "data.zip"]


def fetch(rel: str) -> Path:
    dst = RAW_DIR / rel
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(f"{BASE_URL}/{rel}", stream=True, timeout=120, allow_redirects=True) as r:
        r.raise_for_status()
        r.raw.decode_content = True  # text files are served gzip-encoded
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r.raw, f, length=16 << 20)
    tmp.rename(dst)
    return dst


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("/")  # raw/color/<class>/<file>
        if len(parts) >= 4 and not parts[2].startswith("Apple___"):
            out.append(line)
    return out


def main() -> int:
    paths = {rel: fetch(rel) for rel in FILES}
    lists = {"train": read_list(paths["splits/color_train.txt"]), "test": read_list(paths["splits/color_test.txt"])}
    raw_map = json.loads(paths["leaf_grouping/leaf-map.json"].read_text())
    # keys look like "rutg._hl 3733" (image name without uuid/extension, lowercased); values ["<class>:::<leaf no>"]
    norm = lambda t: "".join(ch for ch in t.lower() if ch.isalnum())
    leaf_map = {norm(k): (v[0] if isinstance(v, list) and v else str(v)) for k, v in raw_map.items()}

    zf = zipfile.ZipFile(paths["data.zip"])
    by_suffix = {}
    for name in zf.namelist():
        if "/color/" in name and not name.endswith("/"):
            by_suffix[name[name.index("color/"):]] = name  # key: color/<class>/<file>

    counts = {s: Counter() for s in lists}
    missing = []
    leaves = defaultdict(set)
    with_leaf = Counter()
    leaf_test_imgs = Counter()
    for split, entries in lists.items():
        for line in entries:
            cls, fname = line.split("/")[2], line.split("/")[3]
            key = f"color/{cls}/{fname}"
            src = by_suffix.get(key)
            if src is None:
                missing.append(line)
                continue
            dst = OUT_DIR / split / cls / fname
            if not (dst.exists() and dst.stat().st_size > 0):
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(src) as fi, open(dst, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
            counts[split][cls] += 1
            stem = fname.split("___", 1)[-1].rsplit(".", 1)[0]
            leaf = leaf_map.get(norm(stem))
            if leaf is not None:
                leaves[split].add(str(leaf))
                with_leaf[split] += 1
                if split == "test":
                    leaf_test_imgs[str(leaf)] += 1

    overlap = sorted(leaves["train"] & leaves["test"])
    # The author split leaves 84 leaf ids (four "healthy" classes) in both splits according to leaf-map.json.
    # Remove those test images so that no known leaf is in train and test; the list is kept for the record.
    overlap_set = set(overlap)
    removed = []
    for line in lists["test"]:
        cls, fname = line.split("/")[2], line.split("/")[3]
        leaf = leaf_map.get(norm(fname.split("___", 1)[-1].rsplit(".", 1)[0]))
        if leaf is not None and str(leaf) in overlap_set:
            dst = OUT_DIR / "test" / cls / fname
            if dst.exists():
                dst.unlink()
            counts["test"][cls] -= 1
            removed.append(line)
    (OUT_DIR / "test_removed_leaf_overlap.txt").parent.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "test_removed_leaf_overlap.txt").write_text("\n".join(removed) + "\n")
    manifest = {
        "source": "huggingface.co/datasets/mohanty/PlantVillage",
        "revision": REVISION,
        "subset": "color, 34 non-Apple classes, author split lists",
        "classes": len(set(counts["train"]) | set(counts["test"])),
        "n_train": sum(counts["train"].values()),
        "n_test": sum(counts["test"].values()),
        "per_class": {c: {"train": counts["train"][c], "test": counts["test"][c]} for c in sorted(counts["train"])},
        "missing_in_zip": len(missing),
        "leaf_ids_found": {s: len(v) for s, v in leaves.items()},
        "images_with_leaf_id": {s: n for s, n in with_leaf.items()},
        "leaf_overlap_train_test": len(overlap),
        "leaf_overlap_examples": overlap[:10],
        "leaf_overlap_per_class": dict(Counter(l.split(":::")[0] for l in overlap)),
        "test_images_in_overlapping_leaves": sum(leaf_test_imgs[l] for l in overlap),
        "test_images_removed": len(removed),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "per_class"}, indent=1))
    print("min train per class:", min(counts["train"].values()))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
