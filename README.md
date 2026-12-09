# How Many Labeled Samples Do Agricultural Image Classifiers Actually Need?

Code, configurations and per-run results for the paper

> M. Jaroš, T. Pitner, O. Trenz. *How Many Labeled Samples Do Agricultural Image Classifiers Actually Need?
> A Cross-Method Sample Efficiency Benchmark.* Computer Science and Information Systems (ComSIS), manuscript
> ComSIS-2026-0791, in revision.

Mendel University in Brno, Faculty of Business and Economics.

## What the benchmark does

Three pipelines are trained at 2, 5, 10, 20, 50, 100 and all available samples per class on six image
classification datasets, each with ten seeds (1,260 runs):

| ID | Pipeline | Backbone | Adaptation |
|---|---|---|---|
| M-CNN | EfficientNet-B0 (ImageNet) | all layers fine-tuned, AdamW, cosine schedule, early stopping on validation macro-F1 |
| M-ViT | ViT-B/16 (ImageNet) | frozen encoder, linear head trained with AdamW and early stopping |
| M-CLIP | CLIP ViT-B/32 (OpenCLIP, laion2b_s34b_b79k) | frozen encoder, scikit-learn logistic regression (C = 1) |

A seed fixes the per-class subsample, so all pipelines see the same training images for a given seed and budget.
The test split of every dataset is fixed (`SPLIT_SEED = 42`).

The control experiments of the revision (Section 3.4 of the paper) reuse the same subsamples and test sets:

- `fixed_epochs`: M-CNN and M-ViT trained for a fixed 30 epochs without validation, on all samples of the budget
  (`REV_PART=all`) or on the 85 % training part of the main protocol (`REV_PART=matched`); 15 and 60 epochs via
  `REV_EPOCHS`;
- `frozen_lr`: the same L2-normalized logistic regression on frozen EfficientNet-B0, ViT-B/16 and CLIP features,
  with C = 1, fixed C in {0.1, 10, 100}, or C chosen by stratified k-fold cross-validation inside the training
  samples (`cvC`).

## Repository layout

```
configs/datasets.json      dataset sources, pinned revisions, class counts, terms of use
configs/training.json      summary of the training settings (the constants in the scripts are authoritative)
scripts/                   experiment, analysis and figure scripts
results/main/              per-run results of the main benchmark (10 seeds), one JSON per dataset and pipeline
results/revision/          per-run results of the control experiments
results/summary/           numbers.json (all values quoted in the paper), summary.md (paired differences with
                           seed sign counts, Friedman tests), LaTeX tables, supplementary.md
```

Each result cell stores budget, seed, number of training samples, accuracy and macro-F1 on the test split; the
probe cells also store the chosen C.

## Setup

Python 3.10 or newer and a CUDA GPU for M-CNN and M-ViT (the probes run on CPU after feature extraction).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Data

No images are redistributed here. All datasets are third-party; download them from their sources at the pinned
revisions in `configs/datasets.json` and respect their terms.

| ID | Dataset | Source (revision) | Terms as stated by the source |
|---|---|---|---|
| DS1 | PlantVillage, four Apple classes, author split lists | `mohanty/PlantVillage` on Hugging Face (`9e97599`) | CC BY-SA 3.0 |
| DS2 | Plant Pathology 2021 (FGVC8) | `wuhuhuhu123/plant-pathology-2021` on Hugging Face (`8b6720d`), unofficial mirror; its test split is a holdout of the challenge training images | original competition terms |
| DS3 | PlantDoc (cropped classification set) | `pratikkayal/PlantDoc-Dataset` on GitHub (`5467f60`) | CC BY 4.0 repository licence; images collected from the web by the dataset authors |
| DS4 | PlantDoc synthetic variant | `LamTNguyen/plantdoc-synthetic` on Hugging Face (`b20b3cb`) | no licence or provenance statement |
| DS5 | PlantVillage-derived 38-class set | `A2H0H0R1/plant-disease` on Hugging Face (`7fb79c4`) | no licence statement |
| DS6 | IP102 insect pests | `EnmmmmOvO/insect-pest-dataset` on Hugging Face (`5d1b759`), mirror of `xpwu95/IP102` | academic use |

Two caveats that matter for interpreting the results:

- DS5 appears to be an offline-augmented PlantVillage derivative. Its random stratified 80/20 split can place
  augmented variants of the same leaf in both train and test, and its Apple classes overlap with DS1, so DS1 and
  DS5 are not independent samples.
- DS2 is multi-label; the code uses the first annotated label (`labels[0]`) of each image.

Preparation:

```bash
python scripts/download_plantvillage_apple.py   # DS1 -> data/plantvillage_apple/{train,test}
git clone https://github.com/pratikkayal/PlantDoc-Dataset.git /tmp/plantdoc \
  && git -C /tmp/plantdoc checkout 5467f6012d78d1c446145d5f582da6096f852ae8 \
  && mkdir -p data/plantdoc_real && cp -r /tmp/plantdoc/train /tmp/plantdoc/test data/plantdoc_real/   # DS3
python scripts/download_datasets.py             # DS2, DS4, DS5, DS6 from Hugging Face (pinned revisions)
```

## Running the experiments

Main benchmark (one dataset and pipeline per call; resumable, results go to `results/main_rerun/` unless
`SE_RESULTS_DIR` is set):

```bash
python scripts/run_sample_efficiency.py --dataset DS1 --method M-CNN
python scripts/run_sample_efficiency.py --dataset DS1 --method all
```

Control experiments (results go to `results/revision_rerun/` unless `REV_OUT` is set):

```bash
python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --methods M-CNN,M-ViT
REV_PART=matched python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --budgets 10,20
REV_EPOCHS=15 REV_TAG=e15 python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --methods M-CNN
python scripts/run_revision_experiments.py --exp frozen_lr --dataset DS1 --backbones CLIP,EffNet,ViT
```

In the paper all runs were executed as batch jobs on the MetaCentrum grid (NVIDIA L40, L40S, A40, A100, RTX A4000
and Quadro RTX 5000; the GPU type was assigned by the scheduler). Expect small numerical differences on other
hardware.

## Reproducing tables, statistics and figures from the published results

```bash
SE_RESULTS_DIR=results/main REV_RESULTS_DIR=results/revision OUT_DIR=out python scripts/make_revision_tables.py
SE_RESULTS_DIR=results/main SE_PLOTS_DIR=out/fig SE_TABLES_DIR=out/tab python scripts/plot_results.py
python scripts/make_supplementary.py --main results/main --summary out/summary.md --out out/supp
```

`make_revision_tables.py` writes `numbers.json`, `summary.md` and the LaTeX tables; the published copies are in
`results/summary/`.

## Licence and acknowledgement

Code: MIT licence (see `LICENSE`). Results files: CC BY 4.0. Datasets: see the table above.

This work was supported by the Ministry of Education, Youth and Sports of the Czech Republic through the
e-INFRA CZ (ID:90254).
