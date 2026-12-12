# IRTxAI: Explainable Object Detection via Item Response Theory

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE.txt)
[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB.svg)](pyproject.toml)
[![Data](https://img.shields.io/badge/Data-Zenodo_DOI-007ec6.svg)](https://doi.org/10.xxxx/xxxxxxxxxxx)

**IRTxAI** is a detector-agnostic psychometric and explainability framework for deep-learning object detection, accompanying the manuscript:

> **Breandán Anraoi MacGabhann**, *"Explainable Object Detection via Item Response Theory Demonstrated on SAR Ship Detection with YOLO,"* submitted to *IEEE Transactions on Image Processing* (2026).

> **Branch Note:** This branch archives the exact reproducible codebase for the SAR ship detection paper (SSDD, HRSID, and LS-SSDD). A generalized, PyPI-ready library release extending `irtxai` to optical imagery and multi-class/segmentation tasks is in active development.

---

## Overview

Conventional object detection evaluation relies on dataset-aggregate metrics such as mean Average Precision ($\mathrm{mAP}_{50}$, $\mathrm{mAP}_{50\text{--}95}$), which treat all targets equally, saturate on mature benchmarks, and obscure whether failures stem from target physics, detector architecture, or training data composition.

`IRTxAI` addresses this via a four-stage pipeline:

1. **Logit-SDT Epistemic Discount (`epistemic_discount.py`):** Uses unseen false-positive detection confidence energy relative to late-stage convergence to strip uncalibrated early-epoch epistemic guessing from ground-truth detection confidences in logit space.
2. **4-Parameter Logistic Continuous IRT (`continuous_irt.py`):** Simultaneously estimates global-anchored model latent ability $\theta(t)$, Person-Fit Outfit MSE, and target-level difficulty ($b_i$), discrimination ($a_i$), guessing floor ($c_i$), and confidence ceiling ($d_i$) via Bayes modal regularized estimation, alongside Item-Person Wright Maps and Fisher Test Information Curves $I(\theta)$.
3. **3-Layer Explanatory IRT & Equated DIF (`explanatory_irt.py`):** Combines (i) monotonic Spearman rank correlations, (ii) 5-fold cross-validated Random Forest modeling with out-of-fold permutation importances and Partial Dependence / ICE plots, and (iii) Mean-Sigma equated Differential Item Functioning ($\Delta \tilde{b}_{i,m}$) stratified across architecture- and physics-anchored regimes (with paired Friedman and two-sided Wilcoxon signed-rank tests).
4. **Closed-Loop IRT-Weighted Training Validation (`generate_irt_weighted_ds.py`, `compare_irt_training_experiment.py`):** Re-weights training images by consensus target difficulty $\max_{i \in \mathcal{I}} \bar{\tilde{b}}_i$, enabling unmodified nano/tiny models to match or exceed larger/newer unweighted architectures in far fewer epochs while disentangling data-limited deficits from residual architectural ceilings.

---

## Repository Structure

```text
IRTxAI/
├── src/irtxai/                           # Detector-agnostic core IRT framework (Apache 2.0)
│   ├── __init__.py
│   ├── globals.py                        # Dataset definitions, canonical architectures, plot styles
│   ├── utils.py                          # Deterministic target IDs & canonical model resolvers
│   ├── extract_dataset_chars.py          # Target geometry, scene crowding & SAR radiometric extractor
│   ├── epistemic_discount.py             # Logit-SDT false-positive epistemic discounting
│   ├── continuous_irt.py                 # Global-anchored 4PL Continuous IRT & Outfit MSE
│   ├── explanatory_irt.py                # 3-Layer EIRT (Spearman, 5-fold RF, Regime-Stratified DIF)
│   ├── generate_irt_weighted_ds.py       # Consensus-difficulty {1,2,3} training dataset weighting
│   ├── compare_irt_training_experiment.py# Common-scale anchored closed-loop & OOD validation
│   └── generate_figures.py               # Reproduces all manuscript & supplementary figures
├── sar_experiments/                      # Optional third-party YOLO training & inference scripts
│   ├── train.py                          # Standardized 500-epoch YOLOv8--YOLO26 training
│   ├── test_checkpoint_metrics.py        # Cross-domain SSDD / HRSID / LS-SSDD metrics logger
│   └── test_checkpoint_detections.py     # Granular Ultralytics-matched TP/FP confidence logger
├── pyproject.toml
├── LICENSE.txt                           # Apache License 2.0 (applies to core `src/irtxai/`)
└── README.md
```

---

## Installation

`IRTxAI` is managed with [`uv`](https://docs.astral.sh/uv/) (Python $\ge 3.13$).

### Core IRT Framework (CPU-Only — Recommended for Reproducing Analyses & Figures)

```bash
git clone https://github.com/bamacgabhann/IRTxAI.git
cd IRTxAI
uv sync
```

### Optional: Full YOLO Training & Granular Inference Extras (`sar_experiments/`)

```bash
uv sync --extra yolo
```

*(See the [License & Third-Party Notice](#license--third-party-notice) below regarding the optional `ultralytics` dependency.)*

---

## Data & Environment Setup

All derived tabular datasets (extracted physical characteristics, raw and discounted ground-truth confidence matrices, zipped false-positive logs, checkpoint metrics CSVs, and optional IRT-weighted nano/tiny `.pt` checkpoints) are archived on Zenodo:

- **Zenodo Archive:** `https://doi.org/10.5281/zenodo.25109145`

### Expected Directory Layout

Configure paths via an optional `.env` file in the repository root (defaults shown below):

```env
DATA_DIR=data
OUTPUT_DIR=OUTPUT
DATASETS_DIR=datasets
RUNS_DIR=runs
```

Place downloaded Zenodo files into `data/` (unzipping `SSDD_FP`, `HRSID_FP`, `SSDD_IRT_FP`, and `HRSID_IRT_FP` into `data/`):

```text
data/
├── SSDD_chars.feather
├── HRSID_chars.feather
├── ssdd_ground_truths.feather
├── hrsid_ground_truths.feather
├── ground_truths_irt_ssdd.feather
├── ground_truths_irt_hrsid.feather
├── yolo_trained_on_ssdd_checkpoint_metrics.csv
├── yolo_trained_on_hrsid_checkpoint_metrics.csv
├── yolo_trained_on_ssdd_irt_checkpoint_metrics.csv
├── yolo_trained_on_hrsid_irt_checkpoint_metrics.csv
├── SSDD_FP/
├── HRSID_FP/
├── SSDD_IRT_FP/
└── HRSID_IRT_FP/
```

*(Note: Original SAR imagery from Official-SSDD, HRSID, and LS-SSDD is **not** redistributed in this repository or on Zenodo. To re-extract physical characteristics from raw imagery, render SAR target chip insets in Fig. 3 / Figs. S5–S6, or re-run YOLO training/inference, download the official datasets separately into `datasets/SSDD`, `datasets/HRSID`, and `datasets/LS-SSDD`.)*

---

## Reproducing the Paper Results

### Path A: Reproduce All IRT Analyses, Reports & Figures from Zenodo Data (CPU)

```bash
# 1. Apply Logit-SDT Epistemic Discount to baseline SSDD & HRSID confidences
uv run python -m irtxai.epistemic_discount

# 2. Fit Global-Anchored 4PL Continuous IRT (31 models x 500 epochs)
uv run python -m irtxai.continuous_irt

# 3. Run 3-Layer Explanatory IRT (Spearman, 5-fold CV RF + PDPs, Regime-Stratified DIF)
uv run python -m irtxai.explanatory_irt

# 4. Generate IRT-weighted training dataset manifests (SSDD_IRT & HRSID_IRT)
uv run python -m irtxai.generate_irt_weighted_ds

# 5. Run Anchored Closed-Loop & Cross-Domain OOD Validation (6 Nano/Tiny families)
uv run python -m irtxai.compare_irt_training_experiment

# 6. Generate all Main Manuscript (Figs. 1--7) and Supplementary Figures (Figs. S5--S8)
uv run python -m irtxai.generate_figures
```

Outputs (CSVs, Markdown summary reports, and 300 DPI PNG + vector PDF figures) are written to `OUTPUT/CIRT_logit_sdt_{SSDD,HRSID}/` and `OUTPUT/figures/`.

*(Optional: If you have the official SSDD and HRSID imagery/annotations in `datasets/`, you can regenerate `data/{SSDD,HRSID}_chars.feather` from scratch via `uv run python -m irtxai.extract_dataset_chars`.)*

### Path B: Full End-to-End YOLO Training & Granular Inference (GPU, Optional `yolo` Extra)

Ensure Ultralytics dataset YAML files (`SSDD.yaml`, `HRSID.yaml`, `LS-SSDD.yaml`) point to your local `datasets/` directories:

```bash
# Baseline 31-model training, cross-domain metrics, and granular TP/FP inference
uv run python sar_experiments/train.py
uv run python sar_experiments/test_checkpoint_metrics.py
uv run python sar_experiments/test_checkpoint_detections.py

# Closed-loop IRT-weighted nano/tiny training, metrics, and granular inference (after Step 4 above)
uv run python sar_experiments/train.py --IRT
uv run python sar_experiments/test_checkpoint_metrics.py --IRT
uv run python sar_experiments/test_checkpoint_detections.py --IRT
```

---

## Dataset Attributions

This work evaluates publicly available SAR ship detection benchmarks; please cite the original dataset authors when using their imagery or annotations:

- **Official-SSDD:** T. Zhang et al., *"SAR Ship Detection Dataset (SSDD): Official Release and Comprehensive Data Analysis,"* *Remote Sensing*, vol. 13, no. 18, 3690, 2021.
- **HRSID:** S. Wei et al., *"HRSID: A High-Resolution SAR Images Dataset for Ship Detection and Instance Segmentation,"* *IEEE Access*, vol. 8, pp. 120234–120254, 2020.
- **LS-SSDD-v1.0:** T. Zhang et al., *"LS-SSDD-v1.0: A Deep Learning Dataset Dedicated to Small Ship Detection from Large-Scale Sentinel-1 SAR Images,"* *Remote Sensing*, vol. 12, no. 18, 2997, 2020.

---

## Citation

If you use `IRTxAI`, the Logit-SDT epistemic discount, or the archived SAR IRT datasets in your research, please cite:

```bibtex
@article{macgabhann2026irtxai,
  title   = {Explainable Object Detection via Item Response Theory Demonstrated on SAR Ship Detection with YOLO},
  author  = {MacGabhann, Breand{\'a}n Anraoi},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  note    = {Submitted}
}
```

---

## License & Third-Party Notice

- **Core Framework (`src/irtxai/`):** Released under the **Apache License 2.0** (see [`LICENSE.txt`](LICENSE.txt)). The core library is fully detector-agnostic and contains no `ultralytics` imports or code.
- **Optional Experiment Scripts (`sar_experiments/`):** Provided solely to reproduce the YOLO training, validation, and granular inference experiments reported in the paper. These scripts invoke the third-party [`ultralytics`](https://github.com/ultralytics/ultralytics) library (`[project.optional-dependencies] yolo`), which is separately licensed under **AGPL-3.0 / Ultralytics Enterprise License**. Users wishing to run `sar_experiments/` or reuse any archived YOLO `.pt` weights are responsible for complying with Ultralytics' licensing terms.
- **Derived Data Archive (Zenodo):** Original derived tabular datasets (characteristics, confidence matrices, metrics, and 4PL parameters) are released under **CC BY 4.0**.