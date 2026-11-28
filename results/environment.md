# Environment

## Training runs (notebooks 01 and 02) — source of every reported number

Recorded automatically in `raw/results/env.json` and `raw/results_ood/env.json`.

| Item | Value |
|---|---|
| Platform | Google Colab, Linux 6.6 x86_64 |
| GPU | NVIDIA Tesla T4, 15,360 MiB |
| CPU | 2 cores |
| Python | 3.13.16 |
| PyTorch / torchvision | 2.11.0+cu130 / 0.26.0+cu130 |
| timm | 1.0.30 |
| scikit-learn | 1.6.1 |
| Pretrained checkpoints (timm, Hugging Face Hub) | `resnet18.tv_in1k`, `mobilenetv3_small_100.lamb_in1k`, `convnext_tiny.fb_in1k` |
| Full package list | `pip_freeze_colab.txt` (Colab session of notebook 02; same runtime as notebook 01) |
| Wall-clock training time | 1,672 s for the 12 IID runs, 1,651 s for the 12 OOD runs (per-run values in `raw/*/runs/*/metrics.json`) |

The full pipeline was run twice from scratch in two Colab accounts. Accuracy, macro-F1, per-class F1 and the
lists of misclassified test images were identical; latency and training time differ by about 10–20 % between
sessions. The run outputs and notebooks 01–02 here are from the second run.

## Seeds

| Use | Seed |
|---|---|
| IID split (`src/prepare_split.py`) | 42 |
| OOD vineyard assignment (`src/make_ood_split.py`, 20,000 trials) | 42 |
| Training (initialisation, data order, augmentation) | 42, 43, 44 |
| Sample images in EDA figure | 42 |
| Bootstrap resampling (`make_appendix.py`, 2,000 resamples) | 0 |
| Metadata predictability (5-fold CV, label shuffles) | 42 |

## Report tables and figures (notebook 03, CPU only)

| Item | Value |
|---|---|
| Platform | Linux x86_64, 2 CPU cores, no GPU |
| Python | 3.13.18 |
| PyTorch / torchvision / timm | 2.15.0 / 0.29.2 / 1.0.31 (only used to load modules; no training) |
| numpy / pandas / scipy | 2.5.3 / 3.0.5 / 1.18.1 |
| scikit-learn / matplotlib / Pillow / imagehash | 1.9.1 / 3.11.2 / 12.3.0 / 4.3.2 |
