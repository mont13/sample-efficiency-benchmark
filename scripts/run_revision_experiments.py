#!/usr/bin/env python3
# Author: Miroslav Jaroš, Mendel University in Brno
# SPDX-License-Identifier: MIT
"""
Revision experiments for ComSIS-2026-0791 (reviewer points AE-1, R1-1, R1-2, R2-1, R2-2).

Reuses data loading, subsampling and model builders from run_sample_efficiency.py
(identical datasets, test splits, seeds and per-class subsamples as the main runs).

Experiments
-----------
fixed_epochs   M-CNN and M-ViT trained on ALL samples of the budget (no validation hold-out,
               no early stopping), fixed 30 epochs with the same AdamW + cosine schedule
               as the main protocol; the final-epoch weights are evaluated.
               Answers: does the 15 % hold-out / early stopping drive the low-budget ranking?
frozen_lr      Frozen backbones + the SAME logistic-regression probe as M-CLIP
               (L2-normalised features, sklearn LogisticRegression C=1, max_iter=1000):
                 * EffNet-LR  EfficientNet-B0 (ImageNet) pooled features, 1280-d
                 * ViT-LR     ViT-B/16 (ImageNet) CLS features, 768-d
                 * CLIP-LR    CLIP ViT-B/32 (laion2b) image embeddings (= M-CLIP)
               each fitted (a) on the full budget ("full") and (b) on exactly the
               training part the M-CNN/M-ViT protocol uses ("matched": 85 % after the stratified
               hold-out, or all samples where the main script falls back, i.e. budgets 2 and 5);
               (c) C-sensitivity of the probe: "full_C0.1", "full_C10".
               Answers: architecture vs adaptation (EffNet-LR vs M-CNN), and the
               validation asymmetry for M-CLIP (CLIP-LR matched vs full).

Output: results_revision/<exp>_<DS>_<variant>.json, one cell per budget x seed, resumable.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).parent))
import run_sample_efficiency as rse  # noqa: E402

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedShuffleSplit  # noqa: E402

OUT_DIR = Path(os.environ.get("REV_OUT", rse.PROJECT_ROOT / "results" / "revision_rerun"))
SEEDS_ALL = [42, 123, 456, 101, 202, 303, 404, 505, 606, 789]
BUDGETS_ALL = [2, 5, 10, 20, 50, 100, "all"]
NUM_WORKERS = int(os.environ.get("REV_WORKERS", "8"))
# Extra options from the environment (colon-separated lists; PBS -v cannot carry commas)
REV_EPOCHS = int(os.environ.get("REV_EPOCHS", str(rse.EPOCHS)))
REV_PART = os.environ.get("REV_PART", "all")          # fixed_epochs: all | matched (M-CNN 85 % training part)
REV_TAG = os.environ.get("REV_TAG", "")               # suffix for result files of extra runs
REV_VARIANTS = [v for v in os.environ.get("REV_VARIANTS", "").split(":") if v]   # frozen_lr variants subset
REV_ALL_SEEDS = [int(x) for x in os.environ.get("REV_ALL_SEEDS", "").split(":") if x]  # seeds for budget "all"
CV_CS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_data(dataset_id):
    with open(rse.CONFIG_PATH) as f:
        cfg = json.load(f)[dataset_id]
    train_hf, test_hf, class_names = rse.load_dataset_auto(dataset_id, cfg)
    if len(test_hf) > 5000:  # identical to run_sample_efficiency.run_experiment
        from sklearn.model_selection import train_test_split
        test_labels = test_hf["label"] if isinstance(test_hf["label"][0], int) else [str(l) for l in test_hf["label"]]
        _, test_idx = train_test_split(list(range(len(test_hf))), test_size=5000,
                                       random_state=rse.SPLIT_SEED, stratify=test_labels)
        test_hf = test_hf.select(test_idx)
    testset = rse.TestSet(dataset_id, test_hf, train_hf, class_names)
    print(f"  test images also in the training split, not evaluated: {testset.excluded_positions} "
          f"({testset.n_clean} of {testset.n_full})", flush=True)
    return cfg, train_hf, test_hf, class_names, testset


def budget_indices(train_hf, budget, seed):
    if budget == "all":
        return list(range(len(train_hf)))
    return rse.subsample_per_class(train_hf, budget, seed)


def matched_split(train_labels_all, train_indices, seed):
    """Exactly the train part used by M-CNN/M-ViT in run_sample_efficiency.py (incl. fallback)."""
    sub_labels = [train_labels_all[i] for i in train_indices]
    n_unique = len(set(sub_labels))
    val_size = max(1, int(len(train_indices) * 0.15))
    if n_unique < 2 or len(train_indices) < 10 or val_size < n_unique:
        return list(train_indices), "fallback_all"
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, _ = next(sss.split(train_indices, sub_labels))
    return [train_indices[i] for i in tr_idx], "stratified_85"


def open_results(path, header):
    if path.exists():
        with open(path) as f:
            saved = json.load(f)
        if any(saved.get(k) != v for k, v in header.items() if k != "test_size"):
            raise ValueError(f"Incompatible experiment in {path}, use a different tag or directory")
        return saved
    res = dict(header)
    res["cells"] = {}
    return res


def save(path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, path)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Experiment 1: fixed epochs, no validation hold-out
# ---------------------------------------------------------------------------

def train_fixed(model, train_loader, epochs=REV_EPOCHS, lr=rse.LR):
    model = model.to(rse.DEVICE)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(rse.DEVICE), labels.to(rse.DEVICE)
            opt.zero_grad()
            loss = crit(model(imgs), labels)
            loss.backward()
            opt.step()
        sched.step()
    return model


def run_fixed_epochs(dataset_id, methods, budgets, seeds):
    cfg, train_hf, test_hf, class_names, testset = load_data(dataset_id)
    num_classes = len(class_names)
    print(f"[fixed_epochs] {dataset_id}: classes={num_classes} train={len(train_hf)} test={len(test_hf)}", flush=True)
    test_loader = DataLoader(rse.HFImageDataset(test_hf, transform=rse.get_test_transform()),
                             batch_size=rse.BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    train_ds = rse.HFImageDataset(train_hf, transform=rse.get_train_transform())
    labels_all = list(train_hf["label"])
    for method in methods:
        tag = f"_{REV_TAG}" if REV_TAG else ""
        path = OUT_DIR / f"fixed_epochs{tag}_{dataset_id}_{method}.json"
        part_txt = ("all budget samples" if REV_PART == "all" else
                    "the M-CNN/M-ViT training part of the main protocol (85 % after the stratified hold-out)")
        res = open_results(path, {
            "experiment": "fixed_epochs", "dataset": dataset_id, "method": method, "tag": REV_TAG,
            "protocol": f"train on {part_txt}, no validation, no early stopping, "
                        f"{REV_EPOCHS} epochs AdamW lr={rse.LR} wd=1e-4 cosine, final weights",
            "num_classes": num_classes, "train_size": len(train_hf), **testset.header(),
        })
        plog = rse.PredictionLog(path, testset, res)
        for budget in budgets:
            for seed in seeds:
                key = f"{budget}_seed{seed}"
                if key in res["cells"] and "accuracy" in res["cells"][key]:
                    continue
                t0 = time.time()
                seed_all(seed)
                try:
                    idx = budget_indices(train_hf, budget, seed)
                    if REV_PART == "matched":
                        idx, _ = matched_split(labels_all, idx, seed)
                    loader = DataLoader(Subset(train_ds, idx), batch_size=min(rse.BATCH_SIZE, len(idx)),
                                        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
                    if method == "M-CNN":
                        model = rse.build_efficientnet(num_classes)
                    elif method == "M-ViT":
                        model = rse.build_vit_linear_probe(num_classes)
                    else:
                        raise ValueError(f"unknown method {method}")
                    model = train_fixed(model, loader)
                    y_true, y_pred = rse.predict_model(model, test_loader)
                    del model
                    torch.cuda.empty_cache()
                    sc = testset.score(y_true, y_pred)
                    res["cells"][key] = {"budget": str(budget), "seed": seed, "n_train_samples": len(idx),
                                         **sc, "time_s": round(time.time() - t0, 1)}
                    plog.add(key, y_pred)
                    print(f"  {dataset_id}/{method} b={budget} s={seed} acc={sc['accuracy']:.4f} "
                          f"f1={sc['f1_macro']:.4f} (whole test split {sc['accuracy_full_test']:.4f}) n={len(idx)} "
                          f"t={time.time()-t0:.0f}s", flush=True)
                except Exception as e:  # keep going, record the error
                    import traceback
                    traceback.print_exc()
                    res["cells"][key] = {"budget": str(budget), "seed": seed, "error": str(e)}
                save(path, res)


# ---------------------------------------------------------------------------
# Experiment 2: frozen backbones + identical logistic-regression probe
# ---------------------------------------------------------------------------

def _backbone(name):
    """Return (model, transform, feature_fn)."""
    if name == "CLIP":
        import open_clip
        m, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        return m, preprocess, lambda mm, x: mm.encode_image(x)
    if name == "EffNet":
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = nn.Identity()  # -> 1280-d pooled features
        return m, rse.get_test_transform(), lambda mm, x: mm(x)
    if name == "ViT":
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        m = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads = nn.Identity()  # -> 768-d CLS features
        return m, rse.get_test_transform(), lambda mm, x: mm(x)
    raise ValueError(name)


def features(dataset_id, name, train_hf, test_hf):
    # Compute once per invocation and share across variants in memory.
    model, tf, fn = _backbone(name)
    model = model.to(rse.DEVICE).eval()

    def extract(split):
        loader = DataLoader(rse.HFImageDataset(split, transform=tf), batch_size=128,
                            num_workers=NUM_WORKERS, pin_memory=True)
        embs, labs = [], []
        with torch.no_grad():
            for imgs, labels in loader:
                f = fn(model, imgs.to(rse.DEVICE)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                embs.append(f.cpu().numpy())
                labs.extend(labels.numpy())
        return np.vstack(embs), np.array(labs)

    t0 = time.time()
    Xtr, ytr = extract(train_hf)
    Xte, yte = extract(test_hf)
    del model
    torch.cuda.empty_cache()
    print(f"  [feat] {dataset_id}/{name}: train={Xtr.shape} test={Xte.shape} t={time.time()-t0:.0f}s", flush=True)
    return Xtr, ytr, Xte, yte


def choose_c_cv(X, y, seed):
    """Pick C by stratified k-fold CV on the training samples only (never the test set)."""
    from collections import Counter
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    k = min(5, min(Counter(y.tolist()).values()))
    if k < 2:
        return 1.0  # cannot cross-validate (a class with one sample) -> default
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    best_c, best = 1.0, -1.0
    for c in CV_CS:
        sc = cross_val_score(LogisticRegression(max_iter=1000, C=c, random_state=seed), X, y,
                             cv=cv, scoring="accuracy", n_jobs=min(k, NUM_WORKERS)).mean()
        if sc > best + 1e-12:
            best_c, best = c, sc
    return best_c


def run_frozen_lr(dataset_id, backbones, budgets, seeds):
    cfg, train_hf, test_hf, class_names, testset = load_data(dataset_id)
    labels_all = list(train_hf["label"])
    print(f"[frozen_lr] {dataset_id}: classes={len(class_names)} train={len(train_hf)} test={len(test_hf)}", flush=True)
    for name in backbones:
        Xtr, ytr, Xte, yte = features(dataset_id, name, train_hf, test_hf)
        assert len(ytr) == len(train_hf) and list(ytr) == [int(l) for l in labels_all], "label order mismatch"
        all_variants = (("full", 1.0), ("matched", 1.0), ("full_C0.1", 0.1), ("full_C10", 10.0),
                        ("full_C100", 100.0), ("full_cvC", None), ("matched_cvC", None))
        for variant, C in all_variants:
            if REV_VARIANTS and variant not in REV_VARIANTS:
                continue
            path = OUT_DIR / f"frozen_lr_{dataset_id}_{name}-LR_{variant}.json"
            res = open_results(path, {
                "experiment": "frozen_lr", "dataset": dataset_id, "backbone": name, "variant": variant,
                "protocol": ("L2-normalised frozen features, "
                             + (f"LogisticRegression(C={C}, max_iter=1000); " if C is not None else
                                f"C chosen by stratified k-fold CV inside the training samples only "
                                f"(k = min(5, smallest class count), grid {CV_CS}, accuracy), refit on all; "))
                            + ("fit on all budget samples" if variant.startswith("full")
                               else "fit on the M-CNN/M-ViT training part (15% stratified hold-out removed, "
                                    "fallback = all samples when the hold-out cannot cover all classes)"),
                "num_classes": len(class_names), "train_size": len(train_hf), **testset.header(),
            })
            plog = rse.PredictionLog(path, testset, res)
            for budget in budgets:
                for seed in (REV_ALL_SEEDS if (budget == "all" and REV_ALL_SEEDS) else seeds):
                    key = f"{budget}_seed{seed}"
                    if key in res["cells"] and "accuracy" in res["cells"][key]:
                        continue
                    t0 = time.time()
                    try:
                        idx = budget_indices(train_hf, budget, seed)
                        split = "none"
                        if variant.startswith("matched"):
                            idx, split = matched_split(labels_all, idx, seed)
                        chosen = C
                        if C is None:
                            chosen = choose_c_cv(Xtr[idx], ytr[idx], seed)
                        clf = LogisticRegression(max_iter=1000, C=chosen, random_state=seed)
                        clf.fit(Xtr[idx], ytr[idx])
                        pred = clf.predict(Xte)
                        sc = testset.score(yte, pred)
                        res["cells"][key] = {"budget": str(budget), "seed": seed, "n_train_samples": len(idx),
                                             "split": split, "C": chosen, **sc,
                                             "time_s": round(time.time() - t0, 1)}
                        plog.add(key, pred)
                        print(f"  {dataset_id}/{name}-LR/{variant} b={budget} s={seed} acc={sc['accuracy']:.4f} "
                              f"f1={sc['f1_macro']:.4f} (whole test split {sc['accuracy_full_test']:.4f}) "
                              f"n={len(idx)} {split}", flush=True)
                    except Exception as e:
                        import traceback
                        traceback.print_exc()
                        res["cells"][key] = {"budget": str(budget), "seed": seed, "error": str(e)}
                save(path, res)


# ---------------------------------------------------------------------------

def parse_budgets(s):
    return [b if b == "all" else int(b) for b in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["fixed_epochs", "frozen_lr"])
    ap.add_argument("--dataset", required=True, choices=["DS1", "DS2", "DS3", "DS5", "DS6"])
    ap.add_argument("--methods", default="M-CNN,M-ViT", help="fixed_epochs: M-CNN,M-ViT")
    ap.add_argument("--backbones", default="CLIP,EffNet,ViT", help="frozen_lr: CLIP,EffNet,ViT")
    ap.add_argument("--budgets", default=None)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS_ALL)))
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if not a.budgets and os.environ.get("REV_BUDGETS"):
        a.budgets = os.environ["REV_BUDGETS"].replace(":", ",")
    print(f"device={rse.DEVICE} torch={torch.__version__} out={OUT_DIR}", flush=True)
    if a.exp == "fixed_epochs":
        if REV_PART not in ("matched", "all") or (REV_PART == "matched") != (REV_TAG == "p85"):
            ap.error("Use REV_PART=matched with REV_TAG=p85 only, or all without p85")
        if REV_EPOCHS != 30 and REV_TAG != f"e{REV_EPOCHS}":
            ap.error("Set REV_TAG=e<number of epochs> for non-default epoch counts")
        run_fixed_epochs(a.dataset, a.methods.split(","), parse_budgets(a.budgets or "2,5,10,20"), seeds)
    else:
        run_frozen_lr(a.dataset, a.backbones.split(","), parse_budgets(a.budgets or "2,5,10,20,50,100,all"), seeds)
