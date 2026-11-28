# GVLiD — Robust Grapevine Disease Recognition (ATI project P01, group G05, class 62FIT4ATI-CLC03)

Four-class grapevine leaf classification (healthy, Black rot, esca, leaf blight) on GVLiD, and the Final
research question **RQ1: does model performance and ranking change when evaluation moves from a random IID
split to a metadata-aware OOD split?** The OOD split holds out whole vineyards.

Group: Nguyễn Thùy Trang (2301140095, representative), Phạm Thị Hồng Ngọc (2301140068), Nguyễn Đức Đạt (2301140023).

GitHub repository: <https://github.com/TrangNguyen05/62FIT4ATI-CLC03_G05_P01>

## 1. Data (not included)

GVLiD version 5, Mendeley Data: <https://data.mendeley.com/datasets/wkymf8bhcg/5>
(doi: [10.17632/wkymf8bhcg.5](https://doi.org/10.17632/wkymf8bhcg.5)). Data descriptor: Gayakwad et al.,
*Scientific Data* 13, 1203 (2026), doi: 10.1038/s41597-026-07431-9.

Licence: **CC BY 4.0** — reuse is allowed with attribution to the authors. Following the course rules the raw
images are not redistributed here. Download the four class zips (`Black_rot.zip`, `esca.zip`, `healthy.zip`,
`leaf_blight.zip`) and `metadata.json`. After unzipping, the data folder must contain

```
<data_root>/Black rot/   <data_root>/esca/   <data_root>/healthy/   <data_root>/leaf blight/   <data_root>/metadata.json
```

## 2. Installation

Google Colab (free T4 GPU) is the reference environment. Locally (Python 3.11+):

```bash
pip install -r requirements.txt
```

Colab set-up used by all notebooks: create `MyDrive/GVLiD/` on Google Drive and upload
`gvlid_project.zip` (this `code/` folder, renamed to `gvlid_project/` and zipped), the four image zips and
`metadata.json`. Each notebook mounts Drive, unzips everything and writes its results back to `MyDrive/GVLiD/`.

## 3. Order of the notebooks and what they produce

| # | Notebook | Runtime | Produces | Report |
|---|---|---|---|---|
| 1 | `notebooks/01_midterm_iid_baseline.ipynb` | T4 GPU, ~35 min | duplicate audit and IID split check, 4 models × 3 seeds on the IID split → `results/raw/results/` (metrics, history, per-sample predictions, profile, env) | Midterm baseline: Tables 8–9, Figure 3 |
| 2 | `notebooks/02_final_ood_vineyard.ipynb` | T4 GPU, ~35 min | vineyard OOD split (`splits/split_ood_vineyard.csv`), 4 models × 3 seeds on the OOD split → `results/raw/results_ood/`, IID-vs-OOD comparison → `results/raw/results_final/` | RQ1: Tables 7, 9–10 |
| 3 | `notebooks/03_report_tables_figures.ipynb` | CPU, ~15 min, no training | re-runs the audit and both split scripts (asserts the saved splits are reproduced exactly), metadata checks, colour baseline, EDA, all report tables and figures, bootstrap CIs → `results/tables/`, `results/figures/`, `results/predictions/` | All tables and figures |

Notebook 3 reads only the saved run outputs in `results/raw/` and the images, so it reproduces every number
in the report without a GPU. Mapping of report items to files:

| Report item | File in `results/` | Script |
|---|---|---|
| Table 2 (splits and domains), Table 3 (duplicate audit), Figures 1–2 | `tables/eda_dataset_summary.csv`, `figures/eda_counts.png`, `figures/eda_samples.png` | `src/prepare_split.py`, `src/eda.py` |
| Table 4 (metadata vs descriptor), colour baseline, naive-split leakage | notebook 3, sections 1–2 output | `src/prepare_split.py`, `src/metadata_shortcut.py` |
| Table 5 (metadata checks), χ² on the clean set, brightness | `tables/tab_metadata_consistency.csv`, `tab_metadata_predictability.csv`, `tab_metadata_chi2_clean.csv`, `tab_brightness_per_class.csv` | `make_appendix.py` |
| Table 6 (training configuration) | `configs/config.yaml`, `raw/results/profile.csv` | `run_experiments.py` |
| Table 7 (clean images per held-out vineyard), Table 15 (all 28 vineyards) | `tables/tab_ood_vineyards.csv`, `tab_ood_vineyards_all.csv` | `src/make_ood_split.py`, `make_appendix.py` |
| Table 8 (IID results), Table 9 (per-class F1) | `tables/iid_table_main_results.csv`, `iid_table_per_class.csv`, `ood_table_per_class.csv` | `make_report.py` |
| Table 10 (RQ1), Figures 4–5 | `tables/rq1_iid_vs_ood.csv`, `rq1_per_class_delta.csv`, `figures/fig_rq1_iid_vs_ood.pdf`, `fig_perclass_delta.pdf` | `compare_iid_ood.py`, `make_paper_figures.py` |
| Table 11 (bootstrap CIs) | `tables/tab_bootstrap_ci.csv` | `make_appendix.py` |
| Figure 3 (macro-F1 vs FLOPs) | `figures/fig_f1_vs_flops.pdf` | `make_paper_figures.py` |
| Figures 6 and 8 (confusion matrices, mean ± std over seeds) | `figures/fig_confusion_convnext.pdf`, `fig_confusion_all.pdf` | `make_paper_figures.py`, `make_appendix.py` |
| Error composition (Section 6.1) | `tables/tab_error_composition.csv` | `make_appendix.py` |
| Table 12 and Figure 9 (manual audit of the 22 OOD errors) | `tables/rq1_ood_error_audit.csv`, `tab_ood_audit_all.csv`, `figures/fig_ood_audit_all.jpg` | `compare_iid_ood.py` + `annotations/*.csv`, `make_appendix.py` |
| Figure 7 (Grad-CAM) | `figures/fig_gradcam_resnet18.jpg` | `make_report.py` (needs the checkpoint, notebook 1); English labels by `make_paper_figures.py` |

Command-line equivalents (from `code/`):

```bash
python src/prepare_split.py <data_root> results/check            # duplicates, conflicts, leakage, IID split
python src/metadata_shortcut.py <data_root> <data_root>/metadata.json results/check
python src/make_ood_split.py splits/split_gvlid_clean.csv <data_root>/metadata.json splits/split_ood_vineyard.csv
python run_experiments.py --data-root <data_root> --metadata <data_root>/metadata.json --out results/raw/results
python run_experiments.py --data-root <data_root> --metadata <data_root>/metadata.json --out results/raw/results_ood \
    --split-csv splits/split_ood_vineyard.csv
python make_report.py --results results/raw/results --data-root <data_root>
python compare_iid_ood.py --iid results/raw/results --ood results/raw/results_ood --data-root <data_root> --out results/raw/results_final
python make_paper_figures.py --iid results/raw/results --ood results/raw/results_ood --final results/raw/results_final --data-root <data_root> --out results/figures
python make_appendix.py --iid results/raw/results --ood results/raw/results_ood --final results/raw/results_final \
    --data-root <data_root> --metadata <data_root>/metadata.json --groups results/check/meta_groups.csv --out results/appendix
```

## 4. Splits

- `splits/split_gvlid_clean.csv` — IID split of the 2,044 clean images (after removing 1,251 duplicate files and
  182 label-conflict groups): 1,430 / 307 / 307, stratified by class, seed 42. Columns `relpath, cls, split, group, md5`.
- `splits/split_ood_vineyard.csv` — vineyard-disjoint OOD split of the same images: train 20 vineyards (1,434),
  validation vineyards 15, 16, 18, 23 (304), test vineyards 6, 9, 17, 28 (306). Seeded search (seed 42, 20,000 trials).

Both files are reproduced exactly by the scripts; notebook 3 asserts this.

## 5. Hyperparameters

All in `configs/config.yaml`: input 224×224 (images cached at 256×256), batch 32, AdamW, cosine LR, mixed
precision, class-weighted cross-entropy (weights N / (K·n_c) on the training split), early stopping on
validation macro-F1, seeds 42, 43, 44.

| Model | timm checkpoint | LR | Weight decay | Max epochs (patience) |
|---|---|---|---|---|
| Simple CNN | – (from scratch) | 1e-3 | 1e-4 | 40 (10) |
| MobileNetV3-Small | `mobilenetv3_small_100.lamb_in1k` | 1e-3 | 1e-4 | 20 (6) |
| ResNet-18 | `resnet18.tv_in1k` | 3e-4 | 1e-4 | 20 (6) |
| ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | 1e-4 | 0.05 | 20 (6) |

Hyperparameters were fixed in advance and not tuned; the test set is never used for any selection.

## 6. Outputs (`results/`)

- `predictions/iid/<model>_seed<seed>.csv`, `predictions/ood/<model>_seed<seed>.csv` — one row per test image:
  `sample_id, true_label, pred_label, prob_healthy, prob_black_rot, prob_esca, prob_leaf_blight, domain_device,
  domain_lighting, domain_vineyard` (raw, uncalibrated softmax probabilities). 24 files.
- `tables/` — all result tables (CSV). `figures/` — all figures used in the report and slides.
- `raw/` — the run folders exactly as written by `run_experiments.py` on Colab (`metrics.json`, `history.csv`,
  `predictions.csv` per run, `profile.csv`, `env.json`); input of notebook 3.
- `environment.md` — hardware, library versions and seeds.

Model checkpoints are not included (course rule). `run_experiments.py` saves the seed-42 checkpoint of every
model to `<out>/checkpoints/` when notebooks 1–2 are run.

## 7. Code layout

```
src/prepare_split.py      duplicate audit (MD5 + pHash), label conflicts, naive-split leakage, IID split
src/metadata_shortcut.py  metadata report and colour-histogram baseline
src/eda.py                dataset summary table and sample images
src/make_ood_split.py     vineyard OOD split
src/data.py, models.py, engine.py, profiling.py, gradcam.py, confusion.py   data, models, training, FLOPs/latency, Grad-CAM, confusion
run_experiments.py        trains 4 models x 3 seeds on one split, writes metrics and per-sample predictions
make_report.py            per-protocol tables and figures
compare_iid_ood.py        RQ1 comparison and OOD error audit
make_paper_figures.py     English figures for the report
make_appendix.py          per-vineyard table, bootstrap CIs, metadata checks, error composition, all confusion matrices, audit gallery
annotations/              manual error-audit notes merged into the audit tables; Grad-CAM panel labels
```
