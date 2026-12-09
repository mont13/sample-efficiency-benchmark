#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Download PlantVillage Apple color images from HuggingFace.

Uses the split lists (color_train.txt, color_test.txt) to identify Apple images,
then downloads them from the HuggingFace dataset repository.

Output structure:
  data/plantvillage_apple/
    train/
      Apple___healthy/
      Apple___Apple_scab/
      Apple___Black_rot/
      Apple___Cedar_apple_rust/
    test/
      Apple___healthy/
      ...
"""
import os
import sys
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote
from pathlib import Path
from tqdm import tqdm

REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"  # pinned revision used in the paper
BASE_URL = f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{REVISION}"
DATA_DIR = Path(__file__).parent.parent / "data"
OUT_DIR = DATA_DIR / "plantvillage_apple"
SPLITS = {
    "train": DATA_DIR / "color_train.txt",
    "test": DATA_DIR / "color_test.txt",
}
MAX_WORKERS = 8


def get_apple_entries(split_file: Path) -> list[tuple[str, str, str]]:
    """Parse split file, return list of (class, filename, relative_path) for Apple."""
    entries = []
    with open(split_file) as f:
        for line in f:
            line = line.strip()
            if not line or "Apple" not in line:
                continue
            # Format: raw/color/Apple___healthy/uuid___name.JPG
            parts = line.split("/")
            if len(parts) >= 4:
                cls = parts[2]
                fname = parts[3]
                entries.append((cls, fname, line))
    return entries


def download_image(args: tuple) -> tuple[str, bool, str]:
    """Download a single image. Returns (filepath, success, error_msg)."""
    split, cls, fname, rel_path = args
    out_path = OUT_DIR / split / cls / fname

    if out_path.exists() and out_path.stat().st_size > 0:
        return (str(out_path), True, "exists")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # URL encode the path (spaces in filenames)
    encoded_path = "/".join(quote(p, safe="") for p in rel_path.split("/"))
    url = f"{BASE_URL}/{encoded_path}"

    try:
        r = requests.get(url, allow_redirects=True, timeout=30)
        r.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(r.content)
        return (str(out_path), True, "ok")
    except Exception as e:
        return (str(out_path), False, str(e))


def main():
    total_downloads = 0
    total_skipped = 0
    total_failed = 0

    for split, split_file in SPLITS.items():
        if not split_file.exists():
            split_file.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(f"{BASE_URL}/splits/{split_file.name}", timeout=60)
            r.raise_for_status()
            split_file.write_bytes(r.content)
        if not split_file.exists():
            print(f"ERROR: {split_file} not found.")
            sys.exit(1)

        entries = get_apple_entries(split_file)
        print(f"\n{split}: {len(entries)} Apple images")

        # Prepare download tasks
        tasks = [(split, cls, fname, rel_path) for cls, fname, rel_path in entries]

        downloaded = 0
        skipped = 0
        failed = 0
        errors = []

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(download_image, task): task for task in tasks}
            with tqdm(total=len(futures), desc=f"  {split}") as pbar:
                for future in as_completed(futures):
                    filepath, success, msg = future.result()
                    if success:
                        if msg == "exists":
                            skipped += 1
                        else:
                            downloaded += 1
                    else:
                        failed += 1
                        errors.append((filepath, msg))
                    pbar.update(1)

        print(f"  Downloaded: {downloaded}, Skipped (exist): {skipped}, Failed: {failed}")
        if errors:
            print(f"  First 5 errors:")
            for path, msg in errors[:5]:
                print(f"    {path}: {msg}")

        total_downloads += downloaded
        total_skipped += skipped
        total_failed += failed

    # Summary
    print(f"\n{'=' * 60}")
    print(f"TOTAL: {total_downloads} downloaded, {total_skipped} skipped, {total_failed} failed")

    # Count by class
    for split in SPLITS:
        split_dir = OUT_DIR / split
        if split_dir.exists():
            print(f"\n{split}:")
            for cls_dir in sorted(split_dir.iterdir()):
                if cls_dir.is_dir():
                    count = len(list(cls_dir.glob("*.JPG"))) + len(list(cls_dir.glob("*.jpg")))
                    print(f"  {cls_dir.name}: {count}")


if __name__ == "__main__":
    main()
