#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Sample Efficiency Experiment — Core script for the article.

Research Question:
  What is the minimum number of labeled samples per class needed to achieve
  target accuracy for agricultural image classifiers, depending on the method?

Methods:
  M-CNN:  EfficientNet-B0 fine-tuning (baseline)
  M-ViT:  ViT-B/16 frozen encoder and linear head
  M-CLIP: CLIP ViT-B/32 linear probe

Sample budgets (samples per class):
  [2, 5, 10, 20, 50, 100, ALL]

Ten seeds, listed in SEEDS below.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = Path(os.environ.get("SE_RESULTS_DIR", PROJECT_ROOT / "results" / "main_rerun"))
CONFIG_PATH = PROJECT_ROOT / "configs" / "datasets.json"
# Test images byte-identical to a training image of the same source (SHA-256 of the stored image bytes), excluded from
# every evaluation (found by scripts/find_test_train_duplicates.py; 14. 12. 2026).
EXCLUSIONS_PATH = PROJECT_ROOT / "configs" / "test_exclusions.json"

HF_CACHE = os.environ.get("HF_HOME", str(PROJECT_ROOT / "data" / "hf_cache"))

SAMPLES_PER_CLASS = [2, 5, 10, 20, 50, 100]  # + "all"
SEEDS = [42, 123, 456, 789, 101, 202, 303, 404, 505, 606]
SPLIT_SEED = 42  # Fixed test split across all runs
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 7
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_local_imagefolder(data_path: str):
    """Load local ImageFolder dataset (train/test subdirs) into HF-like format."""
    from datasets import Dataset, Features, ClassLabel, Image as HFImage

    train_dir = Path(data_path) / "train"
    test_dir = Path(data_path) / "test"

    # One class map, defined by the training split and reused for the test split. A class may be missing from the
    # test split (DS3: 28 training classes, 27 in test); mapping each split separately would shift the labels of all
    # classes sorted after the missing one (fixed 12. 12. 2026).
    train_class_names = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    class_to_idx = {name: i for i, name in enumerate(train_class_names)}

    def load_split(split_dir):
        images, labels = [], []
        class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        unknown = [d.name for d in class_dirs if d.name not in class_to_idx]
        if unknown:
            raise ValueError(f"classes in {split_dir} missing from the training split: {unknown}")

        for cls_dir in class_dirs:
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                    images.append(str(img_path))
                    labels.append(class_to_idx[cls_dir.name])

        ds = Dataset.from_dict({"image": images, "label": labels})
        ds = ds.cast_column("image", HFImage())
        return ds

    train_ds = load_split(train_dir)
    test_ds = load_split(test_dir)
    return train_ds, test_ds, train_class_names


def load_dataset_auto(dataset_id: str, cfg: dict):
    """Load dataset based on config type (local or huggingface)."""
    ds_type = cfg.get("type", "huggingface")

    if ds_type == "local":
        data_path = PROJECT_ROOT / cfg["path"]
        if not data_path.is_dir():
            raise FileNotFoundError(data_path)
        return load_local_imagefolder(str(data_path))

    # HuggingFace dataset
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_id"], revision=cfg.get("revision"), cache_dir=HF_CACHE)

    # Handle multi-label datasets (e.g., "labels" column with list of ints)
    label_col = "label"
    if "label" not in ds["train"].column_names and "labels" in ds["train"].column_names:
        label_col = "labels"
        # Convert multi-label to single-label (use first/majority label)
        def to_single_label(example):
            labels = example["labels"]
            example["label"] = labels[0] if isinstance(labels, list) else labels
            return example
        for split in ds:
            ds[split] = ds[split].map(to_single_label)
        label_col = "label"

    # Determine splits
    if "test" in ds:
        train_ds = ds["train"]
        test_ds = ds["test"]
    elif "validation" in ds:
        train_ds = ds["train"]
        test_ds = ds["validation"]
    else:
        # Single split — manual stratified split
        full = ds["train"]
        from sklearn.model_selection import train_test_split
        labels = full[label_col] if isinstance(full[label_col][0], int) else [str(l) for l in full[label_col]]
        indices = list(range(len(full)))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.2, random_state=SPLIT_SEED, stratify=labels
        )
        train_ds = full.select(train_idx)
        test_ds = full.select(test_idx)

    # Get class names
    if hasattr(train_ds.features.get("label", None), "names"):
        class_names = train_ds.features["label"].names
    elif "labels" in train_ds.features and hasattr(train_ds.features["labels"], "feature") and hasattr(train_ds.features["labels"].feature, "names"):
        class_names = train_ds.features["labels"].feature.names
    else:
        unique_labels = sorted(set(train_ds[label_col]))
        class_names = [str(l) for l in unique_labels]

    return train_ds, test_ds, class_names


class HFImageDataset(torch.utils.data.Dataset):
    """Wraps a HuggingFace dataset split for PyTorch."""

    def __init__(self, hf_split, transform=None, label_to_idx=None):
        self.hf = hf_split
        self.transform = transform
        self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.hf)

    def __getitem__(self, idx):
        item = self.hf[idx]
        img = item["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)

        label = item["label"]
        if self.label_to_idx is not None:
            label = self.label_to_idx[label]
        return img, label


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def get_train_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_test_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Subsample training data (N samples per class)
# ---------------------------------------------------------------------------

def subsample_per_class(dataset, n_per_class: int, seed: int):
    """Select exactly n_per_class samples from each class. Returns indices."""
    # Use column access to avoid decoding images for each sample
    if hasattr(dataset, 'column_names') and "label" in dataset.column_names:
        labels = dataset["label"]
    else:
        labels = [dataset[i]["label"] for i in range(len(dataset))]
    rng = np.random.RandomState(seed)

    from collections import defaultdict
    class_indices = defaultdict(list)
    for i, label in enumerate(labels):
        class_indices[label].append(i)

    selected = []
    for cls, indices in class_indices.items():
        if len(indices) <= n_per_class:
            selected.extend(indices)
        else:
            chosen = rng.choice(indices, size=n_per_class, replace=False)
            selected.extend(chosen.tolist())

    return selected


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def build_efficientnet(num_classes: int):
    """M-CNN: EfficientNet-B0 pretrained, replace classifier head."""
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def build_vit_linear_probe(num_classes: int):
    """M-ViT: ViT-B/16 with frozen encoder and linear classification head."""
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)

    # Freeze base, only train classification head (linear probing)
    for param in model.parameters():
        param.requires_grad = False

    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    for param in model.heads.parameters():
        param.requires_grad = True

    return model


def build_clip_probe(num_classes: int):
    """M-CLIP: CLIP ViT-B/32 frozen encoder + linear probe."""
    try:
        import open_clip
        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        clip_model.eval()
        for param in clip_model.parameters():
            param.requires_grad = False
        return clip_model, preprocess, num_classes
    except ImportError:
        print("open_clip not available, skipping CLIP method")
        return None


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_model(model, train_loader, val_loader, num_classes, epochs=EPOCHS, lr=LR):
    """Train with early stopping on validation F1."""
    model = model.to(DEVICE)

    # Class weights for imbalanced data
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        # Validate
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                preds = out.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_f1


def evaluate_model(model, test_loader):
    """Evaluate on test set, return accuracy and F1 macro."""
    model = model.to(DEVICE)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out = model(imgs)
            preds = out.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0, labels=np.unique(all_labels))
    return acc, f1


def predict_model(model, test_loader):
    """Per-image predictions on the test loader (fixed order), as (y_true, y_pred) integer arrays."""
    model = model.to(DEVICE)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            out = model(imgs.to(DEVICE))
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())
    return np.asarray(all_labels, dtype=int), np.asarray(all_preds, dtype=int)


# ---------------------------------------------------------------------------
# Test images that also occur in the training split
# ---------------------------------------------------------------------------

def image_sha256(hf_split):
    """SHA-256 of the stored bytes of every image of a split, in split order."""
    from datasets import Image as HFImage
    raw = hf_split.cast_column("image", HFImage(decode=False))
    out = []
    for i in range(len(raw)):
        item = raw[i]["image"]
        data = item.get("bytes")
        if data is None:
            with open(item["path"], "rb") as f:
                data = f.read()
        out.append(hashlib.sha256(data).hexdigest())
    return out


class TestSet:
    """The evaluated test split and the positions kept after removing images that also occur in the training split."""

    def __init__(self, dataset_id, test_hf, train_hf, class_names):
        cfg = json.loads(CONFIG_PATH.read_text())[dataset_id]
        if len(train_hf) != cfg["train_size"] or len(class_names) != cfg["num_classes"]:
            raise ValueError(f"{dataset_id}: check the training split and class map")
        with open(EXCLUSIONS_PATH) as f:
            spec = json.load(f)[dataset_id]
        self.sha256 = image_sha256(test_hf)
        if len(self.sha256) != spec["n_test_evaluated"]:
            raise ValueError(f"{dataset_id}: unexpected test size, check the preparation steps")
        self.true = list(map(int, test_hf["label"]))
        # A previous result must have the same ordered inputs, labels, class map and protocol.
        h = hashlib.sha256()
        for src in (Path(__file__), Path(__file__).with_name("run_revision_experiments.py")):
            h.update(src.read_bytes())
        h.update(json.dumps([cfg, spec, class_names, self.sha256, self.true,
                             image_sha256(train_hf), list(map(int, train_hf["label"]))],
                            sort_keys=True).encode())
        self.signature = h.hexdigest()
        excl = set(spec["sha256"])
        self.keep = np.array([h not in excl for h in self.sha256])
        self.excluded_positions = [int(i) for i in np.flatnonzero(~self.keep)]
        expected = spec["n_excluded_evaluated"]
        if len(self.excluded_positions) != expected:
            raise RuntimeError(f"{dataset_id}: {len(self.excluded_positions)} test images match the exclusion list, "
                               f"expected {expected} (different data or a stale cache)")
        self.n_full = len(self.sha256)
        self.n_clean = int(self.keep.sum())
        self.labels = np.array(self.true)

    def header(self):
        return {"input_sha256": self.signature, "test_size": self.n_clean, "test_size_before_exclusion": self.n_full,
                "test_excluded_positions": self.excluded_positions,
                "test_excluded_sha256": [self.sha256[i] for i in self.excluded_positions],
                "test_exclusion_rule": "test images byte-identical (SHA-256) to a training image are not evaluated"}

    def score(self, y_true, y_pred):
        """Accuracy and macro-F1 on the test set without the excluded images, and on the whole test split."""
        y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
        if len(y_true) != self.n_full:
            raise RuntimeError(f"{len(y_true)} predictions for {self.n_full} test images")
        if self.labels is None:
            self.labels = y_true.copy()
        elif not np.array_equal(self.labels, y_true):
            raise RuntimeError("test labels differ between evaluations")
        k = self.keep

        def m(t, p):
            return (round(float(accuracy_score(t, p)), 4),
                    round(float(f1_score(t, p, average="macro", zero_division=0, labels=np.unique(t))), 4))
        acc, f1 = m(y_true[k], y_pred[k])
        acc_all, f1_all = m(y_true, y_pred)
        return {"accuracy": acc, "f1_macro": f1, "accuracy_full_test": acc_all, "f1_macro_full_test": f1_all}


class PredictionLog:
    """Per-image test predictions of every cell, next to a result file (<result>.preds.json)."""

    def __init__(self, result_path, testset, results):
        self.path = Path(str(result_path)[:-len(".json")] + ".preds.json")
        self.ts = testset
        self.data = {"test_sha256": testset.sha256, "excluded_positions": testset.excluded_positions,
                     "y_true": None, "cells": {}}
        if results.get("input_sha256") != testset.signature:
            raise ValueError("Inputs or protocol changed. Use a fresh output directory.")
        completed = {k for k, v in results["cells"].items() if "accuracy" in v}
        if completed:
            with open(self.path) as f:
                old = json.load(f)
            if (old.get("test_sha256") != testset.sha256 or old.get("y_true") != testset.true
                    or old.get("excluded_positions") != testset.excluded_positions
                    or not completed.issubset(old["cells"])):
                raise ValueError("Prediction log does not match the saved experiment")
            self.data = old

    def add(self, key, y_pred):
        if self.data["y_true"] is None and self.ts.labels is not None:
            self.data["y_true"] = [int(x) for x in self.ts.labels]
        self.data["cells"][key] = [int(x) for x in y_pred]
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self.data, f, separators=(",", ":"))
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# CLIP linear probe (special pipeline)
# ---------------------------------------------------------------------------

def _get_clip_embeddings_cached(train_hf, test_hf, cache_key):
    """Extract CLIP embeddings once, cache in memory."""
    if not hasattr(_get_clip_embeddings_cached, "_cache"):
        _get_clip_embeddings_cached._cache = {}

    if cache_key in _get_clip_embeddings_cached._cache:
        return _get_clip_embeddings_cached._cache[cache_key]

    try:
        import open_clip
    except ImportError:
        return None

    print("    [CLIP] Extracting embeddings (one-time)...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    clip_model = clip_model.to(DEVICE).eval()

    def extract_all(hf_split):
        dataset = HFImageDataset(hf_split, transform=preprocess)
        loader = DataLoader(dataset, batch_size=64, num_workers=0)
        embs, labs = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                imgs = imgs.to(DEVICE)
                feat = clip_model.encode_image(imgs)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                embs.append(feat.cpu().numpy())
                labs.extend(labels.numpy())
        return np.vstack(embs), np.array(labs)

    X_train_all, y_train_all = extract_all(train_hf)
    X_test, y_test = extract_all(test_hf)

    # Free CLIP model from GPU
    del clip_model
    torch.cuda.empty_cache()

    result = (X_train_all, y_train_all, X_test, y_test)
    _get_clip_embeddings_cached._cache[cache_key] = result
    print(f"    [CLIP] Cached: train={X_train_all.shape}, test={X_test.shape}")
    return result


def run_clip_probe(train_hf, test_hf, class_names, n_per_class, seed,
                   cache_key=None):
    """Train CLIP linear probe using cached embeddings."""
    cached = _get_clip_embeddings_cached(train_hf, test_hf, cache_key or "default")
    if cached is None:
        return None, None

    X_train_all, y_train_all, X_test, y_test = cached

    # Subsample training embeddings
    if n_per_class == "all":
        X_train, y_train = X_train_all, y_train_all
    else:
        train_indices = subsample_per_class(train_hf, n_per_class, seed)
        X_train = X_train_all[train_indices]
        y_train = y_train_all[train_indices]

    # Linear probe (sklearn)
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return y_test, y_pred


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_experiment(dataset_id: str, method: str, resume: bool = True):
    """Run sample efficiency experiment for one dataset × one method."""

    with open(CONFIG_PATH) as f:
        configs = json.load(f)

    cfg = configs[dataset_id]
    print(f"\n{'='*70}")
    print(f"  {dataset_id} ({cfg['name']}) × {method}")
    print(f"{'='*70}")

    # Load dataset
    train_hf, test_hf, class_names = load_dataset_auto(dataset_id, cfg)
    num_classes = len(class_names)
    print(f"  Classes: {num_classes}, Train: {len(train_hf)}, Test: {len(test_hf)}")

    # For large datasets, subsample to manageable test size
    if len(test_hf) > 5000:
        from sklearn.model_selection import train_test_split
        test_labels = test_hf["label"] if isinstance(test_hf["label"][0], int) else [str(l) for l in test_hf["label"]]
        _, test_idx = train_test_split(
            list(range(len(test_hf))), test_size=5000,
            random_state=SPLIT_SEED, stratify=test_labels
        )
        test_hf = test_hf.select(test_idx)
        print(f"  Test subsampled to {len(test_hf)}")
    testset = TestSet(dataset_id, test_hf, train_hf, class_names)
    print(f"  Test images also in the training split, not evaluated: {testset.excluded_positions} "
          f"({testset.n_clean} of {testset.n_full} evaluated)")

    # Results file (partial save for resume)
    result_path = RESULTS_DIR / f"{dataset_id}_{method}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    if resume and result_path.exists():
        with open(result_path) as f:
            results = json.load(f)
        print(f"  Resuming from {len(results.get('cells', {}))} completed cells")
    else:
        results = {
            "dataset": dataset_id,
            "dataset_name": cfg["name"],
            "source": cfg.get("hf_id", cfg.get("path", "unknown")),
            "method": method,
            "num_classes": num_classes,
            "train_size": len(train_hf),
            "test_size": len(test_hf),
            "class_names": class_names,
            "cells": {},
        }
        results.update(testset.header())
    preds_log = PredictionLog(result_path, testset, results)

    # Budgets
    budgets = SAMPLES_PER_CLASS + ["all"]

    for budget in budgets:
        for seed in SEEDS:
            cell_key = f"{budget}_seed{seed}"
            if cell_key in results["cells"]:
                print(f"  [skip] {cell_key} already done")
                continue

            budget_str = str(budget) if budget != "all" else "all"
            print(f"\n  >> {dataset_id}/{method} budget={budget_str} seed={seed}")

            t0 = time.time()

            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

            try:
                if method == "M-CLIP":
                    y_true, y_pred = run_clip_probe(train_hf, test_hf, class_names, budget, seed,
                                                    cache_key=dataset_id)
                    if y_true is None:
                        print("    CLIP not available, skipping")
                        continue
                else:
                    # Subsample training data
                    if budget == "all":
                        train_indices = list(range(len(train_hf)))
                    else:
                        train_indices = subsample_per_class(train_hf, budget, seed)

                    # Train/val split from subsampled data
                    sub_labels = [train_hf[i]["label"] for i in train_indices]
                    n_unique = len(set(sub_labels))
                    val_size = max(1, int(len(train_indices) * 0.15))
                    if n_unique < 2 or len(train_indices) < 10 or val_size < n_unique:
                        # Too few samples for stratified val split — use all for train, subset for val
                        val_indices = train_indices[:max(2, len(train_indices) // 5)]
                        tr_indices = train_indices
                    else:
                        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                        tr_idx, val_idx = next(sss.split(train_indices, sub_labels))
                        tr_indices = [train_indices[i] for i in tr_idx]
                        val_indices = [train_indices[i] for i in val_idx]

                    train_ds = HFImageDataset(train_hf, transform=get_train_transform())
                    val_ds = HFImageDataset(train_hf, transform=get_test_transform())
                    test_ds = HFImageDataset(test_hf, transform=get_test_transform())

                    train_loader = DataLoader(
                        Subset(train_ds, tr_indices),
                        batch_size=min(BATCH_SIZE, len(tr_indices)),
                        shuffle=True, num_workers=4, pin_memory=True
                    )
                    val_loader = DataLoader(
                        Subset(val_ds, val_indices),
                        batch_size=BATCH_SIZE, num_workers=4, pin_memory=True
                    )
                    test_loader = DataLoader(
                        test_ds, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True
                    )

                    # Build model
                    if method == "M-CNN":
                        model = build_efficientnet(num_classes)
                    elif method == "M-ViT":
                        model = build_vit_linear_probe(num_classes)
                    else:
                        raise ValueError(f"Unknown method: {method}")

                    model, best_val_f1 = train_model(model, train_loader, val_loader, num_classes)
                    y_true, y_pred = predict_model(model, test_loader)

                    # Free GPU memory
                    del model
                    torch.cuda.empty_cache()

                elapsed = time.time() - t0
                if method == "M-CLIP":
                    # realized count: classes with fewer images than the budget contribute all they have
                    n_train = len(train_hf) if budget == "all" else len(subsample_per_class(train_hf, budget, seed))
                else:
                    n_train = len(tr_indices)

                sc = testset.score(y_true, y_pred)
                results["cells"][cell_key] = {
                    "budget": budget_str,
                    "seed": seed,
                    "n_train_samples": n_train,
                    **sc,
                    "time_s": round(elapsed, 1),
                }
                preds_log.add(cell_key, y_pred)
                print(f"    acc={sc['accuracy']:.4f} f1={sc['f1_macro']:.4f} (whole test split "
                      f"{sc['accuracy_full_test']:.4f}) n_train={n_train} time={elapsed:.0f}s")

                # Partial save after each cell
                with open(result_path, "w") as f:
                    json.dump(results, f, indent=2)

            except Exception as e:
                print(f"    ERROR: {e}")
                import traceback
                traceback.print_exc()
                results["cells"][cell_key] = {
                    "budget": budget_str,
                    "seed": seed,
                    "error": str(e),
                }
                with open(result_path, "w") as f:
                    json.dump(results, f, indent=2)

    print(f"\n  Done: {dataset_id}/{method} — {len(results['cells'])} cells")
    print(f"  Results: {result_path}")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample efficiency experiment")
    parser.add_argument("--dataset", required=True,
                        choices=["DS1", "DS2", "DS3", "DS5", "DS6", "all"])
    parser.add_argument("--method", required=True,
                        choices=["M-CNN", "M-ViT", "M-CLIP", "all"])
    parser.add_argument("--no-resume", action="store_true",
                        help="Start fresh (ignore partial results)")
    args = parser.parse_args()

    all_datasets = ["DS1", "DS2", "DS3", "DS5", "DS6"]
    datasets = all_datasets if args.dataset == "all" else [args.dataset]
    methods = ["M-CNN", "M-ViT", "M-CLIP"] if args.method == "all" else [args.method]

    for ds in datasets:
        for m in methods:
            run_experiment(ds, m, resume=not args.no_resume)
