# Evaluating Deep Learning and Population-Referenced Radiomics for Early Pancreatic Cancer Detection on CT

This repository contains the code and analysis notebooks for my MSc IRP project.  
The work evaluates how radiomics and deep learning models for early pancreatic cancer detection generalize when moved from curated **case–control cohorts** to **population-scale data**.

---

## Repository Structure

- **`notebooks/`**
  - `radiomics_main.ipynb` — radiomics pipeline (prep, normalization, ML, figures).
  - `sampling_controls.ipynb` — generate synthetic population-based controls.
  - `segmentation_dev.ipynb` — development notes on pancreas segmentation.
  - `preprocessing_dev.ipynb` — bounding box and preprocessing prototyping.
  - `portal_venous_selection.ipynb` — heuristic scan-phase selection.
  - `deep_learning_testing.ipynb` — main DL evaluation (testing, plots, Grad-CAM).
- **`train.py` / `train2.py`**
  - Training scripts for 3D CNNs (`train2.py` adds heavier augmentations).
- **`preprocess_*.py`**
  - Dataset-specific preprocessing scripts for **PRISSMM**, **BC2012**, and **U01** (same logic, different naming conventions / structure).
- **`deliverables/`**
  - Reports, thesis drafts, and submitted outputs.
- **`logbook.md`**
  - Meeting notes and project reflections (updated regularly).

---

## Key Pipelines

### Radiomics
- Extract features from pancreas masks.
- Normalize features using **population-based subgroup quantile transforms** vs **case–control transforms**.
- Train/test classifiers (LogReg, SVM, RF, XGB).
- Evaluate ROC-AUC, PR-AUC, Sensitivity @ 99% Specificity.

### Deep Learning
- Preprocessing: resample → crop/pad → HU window → `.npy` with pancreas mask.
- Models: 3D CNNs trained on PRISSMM/U01/BC2012 splits.
- Testing: bootstrap metrics, Grad-CAM visualization + numerical attribution.

---

## Goals
- Quantify **distribution shifts** when moving from case–control to population settings.
- Assess how **normalization strategies** affect biomarker signals and classifier performance.
- Compare radiomics and deep learning under **high-specificity, low-prevalence** screening scenarios.
- Provide recommendations for **robust, fair, and clinically relevant** biomarker pipelines.

---

## How to Run

1. **Preprocess**  
   Run dataset-specific preprocessing scripts (`preprocess_prissmm.py`, etc.) to generate `.npy` volumes.

2. **Radiomics pipeline**  
   Open `notebooks/radiomics_main.ipynb` → run top to bottom (preprocessing, normalization, CV, plots).

3. **Deep Learning**  
   Train with `train.py` or `train2.py` (heavier augmentations).  
   Evaluate with `deep_learning_testing.ipynb`.

4. **Control sampling**  
   Use `sampling_controls.ipynb` for population-based synthetic controls.

---

## Deliverables

- Reproducible codebase for radiomics & DL pipelines.
- Large-scale evaluation of biomarker indication shifts.
- Figures, tables, and metrics for thesis/report.
- Final MSc Thesis (submitted August 2025).

---

## Supervisors
- **Dr. Michael Rosenthal** — Harvard Medical School / Dana-Farber Cancer Institute  
- **Gareth Collins** — Imperial College London
