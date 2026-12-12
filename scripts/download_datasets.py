#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""Download and prepare the Hugging Face datasets (DS2, DS6) and check the local ones for sample efficiency experiments."""

import json
import os
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets.json"

HF_CACHE = os.environ.get("HF_HOME", str(DATA_DIR / "hf_cache"))


def download_all():
    with open(CONFIG_PATH) as f:
        configs = json.load(f)

    for ds_id, cfg in configs.items():
        print(f"\n{'='*60}")
        print(f"  {ds_id}: {cfg['name']}")
        print(f"{'='*60}")

        if cfg.get("type") == "local":
            path = PROJECT_ROOT.parent / cfg["path"]
            if not path.exists():
                path = PROJECT_ROOT / cfg["path"]
            if path.exists():
                n_train = len(list((path / "train").rglob("*.*"))) if (path / "train").exists() else 0
                n_test = len(list((path / "test").rglob("*.*"))) if (path / "test").exists() else 0
                print(f"  Local: {path}")
                print(f"  Train: {n_train}, Test: {n_test}")
                print(f"  OK (local, no download needed)")
            else:
                print(f"  WARNING: path not found: {path}")
            continue

        hf_id = cfg.get("hf_id")
        if not hf_id:
            print(f"  SKIP: no hf_id")
            continue

        print(f"  HuggingFace: {hf_id} → {HF_CACHE}")
        try:
            ds = load_dataset(hf_id, revision=cfg.get("revision"), cache_dir=HF_CACHE)
            print(f"  Splits: {list(ds.keys())}")
            for split_name, split_ds in ds.items():
                print(f"  {split_name}: {len(split_ds)} samples")
                if hasattr(split_ds.features.get("label", None), "names"):
                    print(f"  Classes: {len(split_ds.features['label'].names)}")
                elif "label" in split_ds.features:
                    unique = set(split_ds["label"])
                    print(f"  Unique labels: {len(unique)}")
            print(f"  OK: {ds_id} downloaded")
        except Exception as e:
            print(f"  ERROR downloading {ds_id}: {e}")


if __name__ == "__main__":
    download_all()
