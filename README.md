# Automated Diabetes Risk Data Experimentation & Preprocessing CI

[![Automated Data Preprocessing CI](https://github.com/Faishal-Anwar/Eksperimen_SML_Faishal-Anwar/actions/workflows/preprocessing.yml/badge.svg)](https://github.com/Faishal-Anwar/Eksperimen_SML_Faishal-Anwar/actions/workflows/preprocessing.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

Reproducible **Exploratory Data Analysis (EDA)** and **Automated Data Preprocessing Pipeline** with GitHub Actions CI for **Early Diabetes Risk Screening** (100,000 clinical patient records). Designed as Stage 1 of an end-to-end production MLOps system.

---

## Problem Motivation
Indonesia ranks among the **top 5 countries globally** for adult diabetes prevalence (~19.5M cases, IDF). Early risk screening using routine clinical indicators (`HbA1c_level`, `blood_glucose_level`, `bmi`, `age`, `hypertension`, `heart_disease`, `smoking_history`) enables faster intervention at primary health centers (*Puskesmas* / telemedicine).

---

## Automated Preprocessing Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Clinical Dataset\n(100,000 rows, 9 cols)"] --> B["Data Cleaning\nDrop 3,854 Exact Duplicates\nRemove 18 Rare 'Other' Gender"]
    B --> C["Clinical Feature Engineering\nWHO BMI Binning & Age Groups\nConsolidate Smoking History"]
    C --> D["Deterministic Encoding\nBinary Gender + Fixed One-Hot"]
    D --> E["Stratified Split (80/20)\nFit Before Scaling (Zero Leakage)"]
    E --> F["Train-Fitted IQR Capping (BMI)\n+ StandardScaler"]
    F --> G["Validated Train/Test CSVs\n+ Scaler & Metadata Artifacts"]
    G --> H["GitHub Actions CI\nAuto-Validate, Upload & Commit"]
```

---

## Preprocessing Verification Summary

| Metric | Value | Notes |
|---|---:|---|
| Raw Records | `100,000` | Electronic medical & demographic records |
| Exact Duplicates Removed | `3,854` | Prevented train/test leakage (3.85% of raw data) |
| Anomalous Rows Removed | `18` | Rare `gender == 'Other'` (0.018%) |
| Clean Dataset Size | `96,128` | `76,902` Train (80%) / `19,226` Test (20%) |
| Missing Values Post-Pipeline | `0` | Automated CI assertion on every run |
| Notebook ↔ Script Parity | **100% Identical** | Verified via `pandas.testing.assert_frame_equal` |

---

## Key EDA & Preprocessing Visuals

| Target Class Distribution (~8.5% Positive) | Clinical Feature Correlation Heatmap |
|---|---|
| ![Class Imbalance](assets/01_target_class_imbalance.png) | ![Correlation Heatmap](assets/04_correlation_heatmap.png) |

| Diabetes Prevalence by Categorical Risk Factors | BMI Distribution Before vs After IQR Capping & Scaling |
|---|---|
| ![Categorical Prevalence](assets/03_categorical_diabetes_prevalence.png) | ![BMI Before After](assets/05_bmi_before_after_preprocessing.png) |

---

## Repository Structure

```text
Eksperimen_SML_Faishal-Anwar/
├── .github/
│   └── workflows/
│       └── preprocessing.yml                      # GitHub Actions CI for automated preprocessing
├── assets/                                        # Extracted EDA & preprocessing charts
├── diabetes_raw/
│   └── diabetes_prediction_dataset.csv            # Raw dataset (100,000 rows)
├── preprocessing/
│   ├── Eksperimen_Faishal-Anwar.ipynb             # Executed manual EDA & preprocessing notebook
│   ├── automate_Faishal-Anwar.py                  # Modular CLI automation script
│   └── diabetes_preprocessing/
│       ├── train_diabetes_preprocessed.csv        # Ready-to-train split (76,902 rows)
│       ├── test_diabetes_preprocessed.csv         # Ready-to-evaluate split (19,226 rows)
│       ├── standard_scaler.joblib                 # Fitted StandardScaler artifact
│       └── preprocessing_metadata.json            # Full audit trail (IQR bounds, means, stds)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/Faishal-Anwar/Eksperimen_SML_Faishal-Anwar.git
cd Eksperimen_SML_Faishal-Anwar
pip install -r requirements.txt

# Run automated preprocessing pipeline
python preprocessing/automate_Faishal-Anwar.py \
  --input diabetes_raw/diabetes_prediction_dataset.csv \
  --output-dir preprocessing/diabetes_preprocessing
```

---

## Related Portfolio Repositories
- **Stage 2 — CI/CD Retraining, Docker Hub & Monitoring:** [Workflow-CI](https://github.com/Faishal-Anwar/Workflow-CI)
- **Deep Learning Multi-Horizon Forecasting:** [bitcoin-multistep-seq2seq-lstm](https://github.com/Faishal-Anwar/bitcoin-multistep-seq2seq-lstm)

## Author
**Faishal Anwar Hasyim** — [GitHub @Faishal-Anwar](https://github.com/Faishal-Anwar)
