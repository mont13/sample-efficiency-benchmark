# How Many Labeled Samples Do Agricultural Image Classifiers Actually Need?

Code, configurations and per-run results for the paper

> M. Jaroš, T. Pitner, O. Trenz. *How Many Labeled Samples Do Agricultural Image Classifiers Actually Need?
> A Cross-Method Sample Efficiency Benchmark.* Computer Science and Information Systems (ComSIS), manuscript
> ComSIS-2026-0791, in revision.

Mendel University in Brno, Faculty of Business and Economics.

**Test sets.** The original Cropped-PlantDoc split contains 11 test images that also appear in
training. Eight have conflicting class labels. We checked all five datasets and excluded exact
training matches from evaluation. Table S41 compares the same predictions before and after the
exclusions. We counted duplicate groups within training without assessing their labels or effects.
The earlier results in `results/before_test_exclusion/` come from separate fits.

## What the benchmark does

Three pipelines are trained at 2, 5, 10, 20, 50, 100 and all available samples per class on five image
classification datasets, each with ten seeds (1,050 runs):

| ID | Pipeline | Backbone | Adaptation |
|---|---|---|---|
| M-CNN | EfficientNet-B0 (ImageNet) | all layers fine-tuned, AdamW, cosine schedule, early stopping on validation macro-F1 |
| M-ViT | ViT-B/16 (ImageNet) | frozen encoder, linear head trained with AdamW and early stopping |
| M-CLIP | CLIP ViT-B/32 (OpenCLIP, laion2b_s34b_b79k) | frozen encoder, scikit-learn logistic regression (C = 1) |

A seed fixes the per-class subsample, so all pipelines start from the same images for a given seed and budget; from 10
samples per class, M-CNN and M-ViT set about 15 % of them aside for validation.
The test split of every dataset is fixed (`SPLIT_SEED = 42`).

The control experiments of the revision (Section 3.4 of the paper) reuse the same subsamples and test sets:

- `fixed_epochs`: M-CNN and M-ViT trained for a fixed 30 epochs without validation, on all samples of the budget
  (`REV_PART=all`) or on the main training subset at 10 and 20 images per class (about 85%, `REV_PART=matched`); 15 and 60 epochs via
  `REV_EPOCHS`;
- `frozen_lr`: the same L2-normalized logistic regression on frozen EfficientNet-B0, ViT-B/16 and CLIP features,
  with C = 1, fixed C in {0.1, 10, 100}, or C chosen by stratified k-fold cross-validation inside the training
  samples (`cvC`).

## Repository layout

```
configs/datasets.json      dataset sources, pinned revisions, class counts, terms of use
configs/test_exclusions.json  SHA-256 exclusions for each evaluated test set
configs/dup_report_20261214.json  hashes, paired class labels and split positions for the 15 excluded images
configs/former_datasets.json  the two datasets of the first version that were removed
configs/training.json      summary of the training settings (the constants in the scripts are authoritative)
scripts/                   experiment, analysis and figure scripts
results/main/              per-run results of the main benchmark (10 seeds), one JSON per dataset and pipeline
results/revision/          per-run results of the control experiments
results/former_datasets/   per-run results of the two removed datasets (former DS4 and DS5, Table S39)
results/before_correction/ main results on DS1 and DS3 before the corrections of their test data (Table S40)
results/before_test_exclusion/  DS2, DS3 and DS6 results before removing exact matches
results/summary/           numbers.json (main and control analyses), summary.md (paired differences with
                           seed sign counts, Friedman tests), LaTeX tables, supplementary.md
supplementary/supplementary.pdf  Supplementary Material of the paper (Tables S1-S44)
```

Each result cell stores budget, seed, number of training samples, accuracy and macro-F1 on the test split.
Only the frozen logistic-regression controls record C in each cell. M-CLIP uses C = 1 throughout. For DS2, DS3 and DS6, accuracy and macro-F1 exclude exact training
matches. The fields ending in `_full_test` use the same predictions before exclusion. Each adjacent
`.preds.json` contains ordered test hashes, zero-based excluded positions, labels and predictions by cell.
Summaries use the per-seed scores stored to four decimal places. We use decimal half-up rounding for display.
DS1 and DS5 retain their previous results. No per-image predictions were saved for them.

## Supplementary Material

`supplementary/supplementary.pdf` is the Supplementary Material of the paper: macro-F1 of the main pipelines
(Table S1), paired differences with seed sign counts (Tables S2-S31), absolute accuracy of the main
pipelines and the principal control variants (Table S32), Friedman tests over the control pipelines (Tables S33-S37),
Friedman tests of the main pipelines without DS1 and without DS5 (Table S38), the main results of the two removed
datasets (Table S39), the earlier leaf and class-index corrections (Table S40) and the effect of excluding
exact matches with training images (Table S41). Table S42 lists the excluded images. For all three
DS2 pairs the original label lists contain only complex in training and only rust in validation.
Table S43 compares fine-tuning with a tuned probe on the same EfficientNet-B0 backbone and training
images. Table S44 gives the 90% thresholds for each protocol relative to its own full-data result.
The source is
`results/summary/supplementary.md`, generated by `scripts/make_supplementary.py`.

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
| DS2 | Plant Pathology 2021 (FGVC8) | `wuhuhuhu123/plant-pathology-2021` on Hugging Face (`8b6720d`), unofficial mirror; we use its stratified validation split from the challenge training images | original competition terms |
| DS3 | PlantDoc (cropped classification set) | `pratikkayal/PlantDoc-Dataset` on GitHub (`5467f60`) | CC BY 4.0 repository licence; images collected from the web by the dataset authors |
| DS5 | PlantVillage, the 34 classes not used in DS1, author split lists | `mohanty/PlantVillage` on Hugging Face (`9e97599`) | CC BY-SA 3.0 |
| DS6 | Insect pests | Train and test splits of [EnmmmmOvO/insect-pest-dataset on Hugging Face](https://huggingface.co/datasets/EnmmmmOvO/insect-pest-dataset/blob/5d1b759111eb34fb5925f68e62713c534d9a917e/README.md) | The dataset card lists MIT. Check image rights before reuse. |

Caveats that matter for interpreting the results:

- DS1 and DS5 come from the same PlantVillage collection, with disjoint classes, so they are not fully independent.
- In DS5, 512 test images of 84 leaves that also occur in training were removed with the authors' leaf map. The map covers
  about 74 % of the images, so images without a leaf identifier may still show the same leaf in train and test.
- In DS1, the same rule removed 178 test images of 37 leaves, leaving 433 test images. All DS1 images have a leaf
  identifier, so the check is complete. All removed images belong to `Apple___healthy`, whose share of the test split fell
  from 46.8 % to 24.9 %; accuracies on DS1 are not directly comparable with studies that use the original split.
- DS3 uses the original Cropped-PlantDoc train and test directories and the training class map (28 classes, 27 represented in the test set). Macro-F1 averages over
  classes present in the test set. One of the 225 retained images contributes 0.44 percentage points.
- SHA-256 comparisons of stored image bytes excluded 3 of 1,864 images on DS2, 11 of 236 on DS3 and
  1 of 5,000 on DS6. The training and test labels differed for 3, 8 and 0 of these images, respectively.
  Eight conflicting labels are already present in the original Cropped-PlantDoc class directories.
  In the DS2 release the three images carry rust in validation and complex in training.
  The DS6 finding concerns the Hugging Face splits. We did not verify their identity to the IP102 source lists.
  The DS2 test set retains one internal pair. No match occurred among the 433 images on DS1 or in the
  reconstructed 5,000-image sample on DS5. Five more matches on DS5 and one on DS6 fell outside the evaluated samples.
  For these six we provide hashes only, under `test_split_sha256_also_in_train` in `configs/test_exclusions.json`.
  The check does not detect recoded images or different views of the same leaf. The inner validation
  splits and cross-validation folds on DS1 and DS5 can share leaves with their training subsets.
- The first version of the paper used two other datasets, which were removed because their licence and provenance could
  not be established: former DS4 (`LamTNguyen/plantdoc-synthetic`) and former DS5 (`A2H0H0R1/plant-disease`, an
  offline-augmented 38-class PlantVillage derivative whose random split can place augmented variants of one leaf in both
  train and test). Their results are kept in `results/former_datasets/` and are not used elsewhere in the paper.
- The fixed-epoch control on the full training set of DS2 was not run.
- DS2 is multi-label; the code uses the first annotated label (`labels[0]`) of each image.

Preparation:

```bash
python scripts/download_plantvillage_apple.py   # DS1 -> data/plantvillage_apple/{train,test}
python scripts/fix_ds1_leaf_overlap.py data/plantvillage_apple --apply   # DS1: move test images of leaves seen in training
python scripts/download_plantvillage_noapple.py # DS5 -> data/plantvillage_noapple/{train,test}
git clone https://github.com/pratikkayal/PlantDoc-Dataset.git /tmp/plantdoc \
  && git -C /tmp/plantdoc checkout 5467f6012d78d1c446145d5f582da6096f852ae8 \
  && mkdir -p data/plantdoc_real && cp -r /tmp/plantdoc/train /tmp/plantdoc/test data/plantdoc_real/   # DS3
python scripts/download_datasets.py             # DS2, DS6 from Hugging Face (pinned revisions)
```

To check the exclusions, run the following from the repository root and compare the output with
`configs/test_exclusions.json`. Use a fresh output directory for each change of data, weights or software.
Old result files lack the input signature required for resumption. Features are shared in memory within a call.

```bash
mkdir -p out
python scripts/find_test_train_duplicates.py --out out/exclusions.json --report out/report.json DS1 DS2 DS3 DS5 DS6
diff configs/test_exclusions.json out/exclusions.json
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
REV_PART=matched REV_TAG=p85 python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --budgets 10,20
REV_EPOCHS=15 REV_TAG=e15 python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --methods M-CNN
REV_EPOCHS=60 REV_TAG=e60 python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --methods M-CNN
REV_TAG=hi python scripts/run_revision_experiments.py --exp fixed_epochs --dataset DS1 --budgets 50,100,all
REV_VARIANTS=full:matched:full_C0.1:full_C10 python scripts/run_revision_experiments.py --exp frozen_lr --dataset DS1
REV_VARIANTS=full_cvC:full_C100 REV_ALL_SEEDS=42 python scripts/run_revision_experiments.py --exp frozen_lr --dataset DS1
```

The untagged fixed control uses all selected images. The matched control at 10 and 20 uses the
`p85` tag, and the 50 and 100 controls use `hi` (omit `all` for DS2). Epoch counts of 15 and 60
were tested only on DS1 with M-CNN. Omit REV_ALL_SEEDS on DS5. At full data on the other datasets,
cvC and C100 each have one fit per backbone. Comparisons with ten networks reuse that reference.
Two single fits give one comparison. Use the analysis commands below for the revised study.
The separate statistical_tests script describes the earlier three-seed design.

Hardware for the current results:

- DS2, DS3 and DS6 on NVIDIA L40S GPUs on MetaCentrum,
- DS1 on NVIDIA A100 MIG 1g.10gb partitions,
- M-ViT on DS5 at full data, seed 606: NVIDIA A10;
- everything else: batch jobs on the MetaCentrum grid (NVIDIA L40, L40S, A40, A100, H100 NVL, RTX A4000 and Quadro RTX 5000,
  assigned by the scheduler).

A seed fixes the selected images, but trained networks are not bit-identical across GPU types.

## Reproducing tables, statistics and figures from the included results

```bash
export SE_RESULTS_DIR=results/main REV_RESULTS_DIR=results/revision
OUT_DIR=out python scripts/make_revision_tables.py
SE_DATASETS=DS2,DS3,DS5,DS6 OUT_DIR=out/noDS1 python scripts/make_revision_tables.py
SE_DATASETS=DS1,DS2,DS3,DS6 OUT_DIR=out/noDS5 python scripts/make_revision_tables.py
python scripts/extra_stats.py > out/extra_stats.txt
SE_PLOTS_DIR=out/fig SE_TABLES_DIR=out/tab python scripts/plot_results.py
python scripts/make_supplementary.py --main results/main --summary out/summary.md --out out/supp \
  --friedman 'All five datasets=out/numbers.json' 'Without DS1=out/noDS1/numbers.json' \
  'Without DS5=out/noDS5/numbers.json' --former results/former_datasets/main \
  --before results/before_correction --mapped results/before_test_exclusion/main
```

`make_revision_tables.py` writes `numbers.json`, `summary.md` and the LaTeX tables; the corresponding files are in
`results/summary/`.

## Licence and acknowledgement

Code: MIT licence (see `LICENSE`). Results files: CC BY 4.0. Datasets: see the table above.

This research was supported by the Internal Grant Agency of Mendel University in Brno through the Faculty of Business and Economics (IGA PEF MENDELU), projects IGA26-PEF-TP-017 (Advanced Methods for Dataset Creation) and IGA26-PEF-DP-009. This work was supported by the Ministry of Education, Youth and Sports of the Czech Republic through the e-INFRA CZ (ID:90254).
