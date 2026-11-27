# MaternalRisk AI: Maternal Health Risk-Level Classification for Rural Antenatal Care

> **Medical & Educational Disclaimer:** MaternalRisk AI is an experimental machine-learning research and educational prototype. It is **not** a clinically validated diagnostic tool, medical device, or substitute for qualified healthcare professionals, laboratory testing, or obstetric care. Do not use its outputs for clinical triage, diagnosis, or treatment decisions.

---

## 1. Project Overview

**MaternalRisk AI** investigates multi-class maternal health risk classification (`low risk`, `mid risk`, `high risk`) from six routine physiological measurements. The project emphasizes **leakage-free grouped validation**, honest baseline comparisons, feature ablation, anomaly sensitivity analysis, and full computational reproducibility, alongside an interactive Streamlit prototype backed by a local RBF Support Vector Machine (SVM) pipeline.

---

## 2. Problem Statement

Antenatal screening in resource-constrained and rural settings relies heavily on basic vital-sign measurements (blood pressure, blood glucose, body temperature, heart rate, and maternal age). However, standard machine-learning benchmarks on small public maternal datasets frequently suffer from **optimism bias** when repeated physiological profiles are split across training and validation sets, and often overlook intermediate-class (`mid risk`) ambiguity, unverified baseline comparisons, and data-entry anomalies.

---

## 3. Research Objectives & Success Criteria

1. Enforce leakage-free grouped cross-validation (`StratifiedGroupKFold`) so identical six-feature profiles never appear in both training and validation folds.
2. Benchmark five diverse machine-learning classifiers against two `DummyClassifier` baselines (`most_frequent` and `stratified`) under identical grouped folds.
3. Quantify unbiased hyperparameter-tuned generalization using 5-outer × 4-inner nested grouped cross-validation optimizing Macro-F1.
4. Evaluate feature necessity via statistical relevance (correlation, mutual information, permutation importance) and feature ablation (all 6 features vs. BP-only vs. drop-one-feature).
5. Conduct a sensitivity analysis on the physiologically implausible `HeartRate = 7` records without altering the raw dataset.

**Measurable Research Targets (Success Criteria, evaluated against experimental results):**
- **Target High-Risk Recall:** $\ge 0.80$
- **Target Macro-F1:** strictly greater than both `DummyClassifier` baselines (`most_frequent` and `stratified`).

---

## 4. Dataset Source & Attribution

- **Dataset:** Maternal Health Risk (UCI Machine Learning Repository ID: 863)
- **Creator:** Marzia Ahmed (2020), Daffodil International University
- **Source URL:** https://archive.ics.uci.edu/dataset/863/maternal+health+risk
- **DOI:** https://doi.org/10.24432/C5DP5D
- **Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) — requires appropriate attribution, link to the licence, and indication if changes were made.
- **Project-Relative Location:** `data/raw/maternal_health_risk.csv` (30,290 bytes; source copy timestamped `2026-10-25`, verified and copied into this reproducible workspace on `2026-11-26`).
- **UCI Catalogue Note:** Some UCI metadata summaries report 1,013 instances, whereas the distributed CSV verified in this project contains **1,014 data rows** and 7 columns (0 missing values).

---

## 5. Feature Descriptions

| Feature | Unit / Scale | Dataset Min | Dataset Max | Median | Mean ± SD | Description |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `Age` | years | 10 | 70 | 26.0 | 29.87 ± 13.47 | Maternal age (includes ages `<15` and `>50`) |
| `SystolicBP` | mmHg | 70 | 160 | 120.0 | 113.20 ± 18.40 | Upper blood pressure reading |
| `DiastolicBP` | mmHg | 49 | 100 | 80.0 | 76.46 ± 13.89 | Lower blood pressure reading |
| `BS` | mmol/L | 6.0 | 19.0 | 7.5 | 8.73 ± 3.29 | Blood glucose concentration |
| `BodyTemp` | °F | 98.0 | 103.0 | 98.0 | 98.67 ± 1.37 | Body temperature in degrees Fahrenheit |
| `HeartRate` | bpm | 7 | 90 | 76.0 | 74.30 ± 8.09 | Resting heart rate (includes `HeartRate = 7` anomaly) |

**Target (`RiskLevel`):** `low risk` (406; 40.04%), `mid risk` (336; 33.14%), `high risk` (272; 26.82%). Total = 1,014 records.

---

## 6. Data Preprocessing

Reusable preprocessing is implemented in [src/preprocessing.py](src/preprocessing.py):
- **Target normalization & schema validation:** Trims whitespace, normalizes `RiskLevel` to lowercase, and checks all expected columns and finite values.
- **Leakage-free fold-wise transformations:** Every model pipeline wraps `SimpleImputer(strategy="median")` (and `StandardScaler()` for scale-sensitive models: Logistic Regression, k-NN, RBF SVM, MLP) inside a scikit-learn `Pipeline`. All imputation medians and scaling statistics are fitted strictly on training folds.
- **Label encoding for MLP:** `EncodedMLPClassifier` performs `LabelEncoder` fitting inside each training fold.

---

## 7. Data-Quality Observations

Audit results from `results/data_quality_summary.csv`:
- **Missing values:** 0 across all 1,014 × 7 cells.
- **Exact duplicate rows:** **562** exact duplicates (452 unique complete `(features, label)` records).
- **Repeated feature profiles:** **416** unique 6-feature vectors; 286 appear more than once.
- **Conflicting labels for identical profiles:** **35** unique 6-feature profiles (spanning **215 rows**, 21.20% of the dataset) carry multiple `RiskLevel` labels (34 profiles with 2 distinct labels, 1 profile with 3 distinct labels). These are preserved rather than silently deleted or guessed, motivating grouped validation and explaining an upper bound on achievable accuracy.
- **Physiological anomalies & extremes:**
  - `HeartRate = 7` bpm appears twice (indices `499` and `908`, identical profile: `Age=16, SystolicBP=120, DiastolicBP=75, BS=7.9, BodyTemp=98.0, RiskLevel='low risk'`), likely a data-entry truncation (e.g., 70 or 77 bpm). Preserved in raw data and evaluated via sensitivity analysis.
  - `Age < 15`: 54 records (minimum `10`); `Age > 50`: 95 records (maximum `70`).
  - `BodyTemp > 102 °F`: 13 records (`103.0 °F`).
  - `SystolicBP <= DiastolicBP`: 0 records.

---

## 8. Grouped and Nested Validation Methodology

- **Feature-Profile Grouping:** Identical 6-feature vectors share a group ID (`compute_feature_profile_groups`), ensuring no profile ever appears in both training and validation splits.
- **Grouped 5-Fold Screening:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` yields 5 folds (`203, 203, 203, 202, 203` validation records; `82, 86, 84, 83, 81` validation groups) with **0 overlapping groups** and all 3 classes in every validation fold (`results/fold_integrity_check.csv`).
- **Nested Grouped CV (5 Outer × 4 Inner):** Inside each outer training fold, a 4-fold `StratifiedGroupKFold` `GridSearchCV` selects hyperparameters by Macro-F1; outer validation folds remain strictly unseen.
- **Protocol Separation:** Comparative screening (default hyperparameters), nested grouped CV (tuned hyperparameters), and exploratory class-weight diagnostics (`results/class_weight_diagnostic.csv`) are reported in separate tables and never mixed into a single unannotated benchmark.

---

## 9. Models and Baselines

Evaluated under identical 5-fold grouped splits (`random_state=42`):
1. `DummyClassifier(strategy="most_frequent")` (majority-class baseline)
2. `DummyClassifier(strategy="stratified", random_state=42)` (class-prior random baseline)
3. Multinomial Logistic Regression (`max_iter=3000`)
4. Decision Tree Classifier
5. k-Nearest Neighbours (`n_neighbors=5` in screening; `k in {3,5,7,11}` in nested CV)
6. RBF Support Vector Machine (`SVC(kernel="rbf")`)
7. Multi-Layer Perceptron (`EncodedMLPClassifier`, `(64, 32)` hidden units)

---

## 10. Evaluation Metrics

- **Macro-F1:** Unweighted arithmetic mean of F1-scores across `low risk`, `mid risk`, and `high risk` (treats all three risk tiers equally).
- **Balanced Accuracy:** Unweighted arithmetic mean of per-class recalls (macro recall) across the three classes.
- **High-Risk Recall:** Sensitivity (`TP / (TP + FN)`) for the `high risk` class, reflecting missed high-risk cases.
- **Class-wise Precision, Recall, F1, and Support:** Computed directly from real out-of-fold predictions (`results/classwise_metrics.csv`), never reconstructed manually.

---

## 11. Actual Verified Results

*Executed under Python 3.14.8, scikit-learn 1.9.1 (`results/baseline_comparison.csv`, `results/nested_cv_results.csv`).*

### A. 5-Fold Grouped-CV Screening (Default Hyperparameters vs. Dummy Baselines)

| Model | Category | Macro-F1 (Mean ± SD) | Balanced Acc (Mean ± SD) | High-Risk Recall (Mean ± SD) | Beats Both Dummies | High-Risk Recall ≥ 0.80 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RBF Support Vector Machine** | ML Classifier | **0.6523 ± 0.0659** | **0.6690 ± 0.0600** | **0.8200 ± 0.0692** | Yes | Yes |
| **Decision Tree** | ML Classifier | 0.6169 ± 0.1002 | 0.6315 ± 0.1031 | 0.7535 ± 0.2171 | Yes | No |
| **Multi-Layer Perceptron** | ML Classifier | 0.6133 ± 0.0559 | 0.6278 ± 0.0545 | 0.8163 ± 0.0941 | Yes | Yes |
| **Multinomial Logistic Regression** | ML Classifier | 0.5958 ± 0.0420 | 0.6052 ± 0.0318 | 0.7166 ± 0.0444 | Yes | No |
| **k-Nearest Neighbours** | ML Classifier | 0.5526 ± 0.0531 | 0.5660 ± 0.0647 | 0.7211 ± 0.1128 | Yes | No |
| `Dummy (Stratified)` | Baseline | 0.3376 ± 0.0241 | 0.3391 ± 0.0237 | 0.2608 ± 0.0330 | — | No |
| `Dummy (Most Frequent)` | Baseline | 0.1906 ± 0.0007 | 0.3333 ± 0.0000 | 0.0000 ± 0.0000 | — | No |

### B. Nested Grouped-CV Results (5 Outer × 4 Inner Folds, Tuned by Macro-F1)

*Distinct from 5-fold default-parameter screening CV above; outer test folds remain unseen during hyperparameter selection.*

| Model | Outer Macro-F1 (Mean ± SD) | Outer Balanced Acc (Mean ± SD) | Outer High-Risk Recall (Mean ± SD) | Pooled OOF Macro-F1 | Pooled OOF Balanced Acc | Pooled OOF Mid-Risk Recall | Pooled OOF High-Risk Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RBF Support Vector Machine** | **0.6436 ± 0.0483** | **0.6563 ± 0.0512** | **0.7906 ± 0.0874** | 0.6447 | 0.6565 | 0.3393 | 0.7904 |
| **Multi-Layer Perceptron** | 0.6183 ± 0.0551 | 0.6318 ± 0.0456 | 0.7903 ± 0.0926 | 0.6242 | 0.6324 | 0.3482 | 0.7904 |
| **Decision Tree** | 0.6114 ± 0.0743 | 0.6241 ± 0.0806 | 0.7498 ± 0.1811 | 0.6242 | 0.6246 | 0.3750 | 0.7500 |
| **Multinomial Logistic Regression** | 0.5992 ± 0.0544 | 0.6051 ± 0.0428 | 0.7390 ± 0.0271 | 0.6026 | 0.6057 | 0.3958 | 0.7390 |
| **k-Nearest Neighbours** | 0.5882 ± 0.0330 | 0.6021 ± 0.0321 | 0.7467 ± 0.0950 | 0.5901 | 0.6023 | 0.2946 | 0.7463 |

- **Success Criteria Assessment:** All five ML classifiers substantially outperform both `DummyClassifier` baselines on Macro-F1 (`0.5526–0.6523` vs. `0.3376` and `0.1906`). In default-parameter screening, RBF SVM (`0.8200`) and MLP (`0.8163`) meet the $\ge 0.80$ high-risk recall criterion; however, under strict 5×4 nested grouped CV with `scikit-learn==1.9.1`, tuned RBF SVM achieves `0.7906 ± 0.0874` outer-fold mean (`0.7904` pooled OOF), **not quite achieving** the predefined `0.80` target, and `mid risk` recall remains low (`0.3393`).
- **Diagnostic Class-Weight Trade-Off (`results/class_weight_diagnostic.csv`):** Increasing the `mid risk` weight for fixed `RBF SVM (C=10, gamma=0.01)` from `1.0` to `1.5` raises `mid risk` recall (`0.3710` to `0.6083`) at the expense of `low risk` recall (`0.8349` to `0.5239`), `high risk` recall (`0.7723` to `0.7321`), and Macro-F1 (`0.6497` to `0.6173`).

---

## 12. Feature Relevance, Ablation & Sensitivity Analysis

- **Feature Relevance (`results/feature_importance.csv`):**
  - Strongest univariate associations with ordinal risk: `BS` (Pearson $r = 0.5699$, 5-fold MI $= 0.3252 \pm 0.0200$) and `SystolicBP` ($r = 0.3965$, MI $= 0.2797 \pm 0.0418$).
  - 5-fold grouped permutation importance (Macro-F1 drop): `BS` (`0.1314 ± 0.0348`), `SystolicBP` (`0.1018 ± 0.0292`), `BodyTemp` (`0.0545 ± 0.0249`), `DiastolicBP` (`0.0517 ± 0.0478`), `HeartRate` (`0.0128 ± 0.0067`), and `Age` (`0.0078 ± 0.0107`). *These quantify predictive association only, not clinical causality.*
- **Feature Ablation (`results/feature_ablation_results.csv`, RBF SVM `C=10, gamma=0.01`):**
  - `All 6 features`: Macro-F1 `0.6497 ± 0.0559`, High-Risk Recall `0.7723 ± 0.0756`.
  - `BP-only (SystolicBP + DiastolicBP)`: Macro-F1 drops to `0.5301 ± 0.0649` ($\Delta = -0.1196$) and High-Risk Recall drops to `0.4629 ± 0.1176` ($\Delta = -0.3094$), proving blood pressure alone is insufficient.
  - Dropping `SystolicBP` (`-0.0764`), `DiastolicBP` (`-0.0654`), `BodyTemp` (`-0.0505`), `BS` (`-0.0500`, High-Risk Recall `-0.1844`), or `HeartRate` (`-0.0327`) all reduce Macro-F1. Dropping `Age` leaves Macro-F1 virtually unchanged (`0.6506 ± 0.0566`, $\Delta = +0.0009$), showing `Age` contributes minimal incremental predictive value beyond the five vital-sign/metabolic measurements; it is retained for schema compatibility and demographic context.
- **`HeartRate = 7` Sensitivity (`results/heart_rate_sensitivity.csv`):**
  - Excluding the two `HeartRate = 7` records (`n = 1,012`, 415 groups) vs. full data (`n = 1,014`, 416 groups) shifts Macro-F1 modestly across scaled models (`-0.0039` for default RBF SVM; `+0.0064` for tuned RBF SVM `C=10, gamma=0.01`; `-0.0317` for Decision Tree), confirming the anomaly does not alter model ranking while highlighting small-sample fold boundary sensitivity.

---

## 13. Limitations & Ethical Considerations

- **Transferability to Rural Indian Antenatal Populations:** The UCI dataset originates from hospitals/clinics in Bangladesh and lacks key obstetric covariates (gestational age, parity, proteinuria, hemoglobin/anemia status, BMI, maternal comorbidities, and socioeconomic access factors). Consequently, findings **cannot** be assumed to generalize directly to rural Indian antenatal populations without prospective local external validation.
- **Label Noise & Conflicting Profiles:** 21.20% of records belong to profiles with conflicting `RiskLevel` labels, capping achievable discriminative performance—especially for `mid risk`.
- **Small Sample & Version Sensitivity:** With 416 unique profiles, grouped fold boundaries can shift slightly across `scikit-learn` versions (`1.8.0` vs. `1.9.1`).
- **Prototype Notice:** The application is strictly for research and education and must not guide patient care.

---

## 14. Repository Structure

```text
├── Submissions/
│   └── P10_24020570014/              # Submitted revised manuscript, Changes.md & metadata.yaml
├── app/
│   └── streamlit_app.py              # Local SVM + optional Azure Foundry assistant UI
├── assets/
│   ├── archive_v1_colab/             # Archived earlier Colab v1 (sklearn 1.8.0) outputs
│   ├── dashboards/                   # Code-generated multi-panel summary dashboards
│   └── visualizations/               # Protocol-tagged 300-DPI figures
├── data/
│   └── raw/
│       └── maternal_health_risk.csv  # Verified UCI dataset (1,014 x 7)
├── models/
│   ├── maternal_risk_model.joblib    # Full-data RBF SVM prototype pipeline (sklearn 1.9.1)
│   └── model_metadata.json           # Artifact & retraining verification metadata
├── results/                          # Verified CSV outputs generated from code
├── src/
│   ├── preprocessing.py              # Data loading, quality checks, grouped CV, pipelines
│   ├── experiments.py                # Reproducible experiment, figure & dashboard generator
│   ├── predict.py                    # Local SVM prediction engine (no warning suppression)
│   └── agent_client.py               # Optional Azure Foundry Responses client
├── tests/
│   └── test_pipeline.py              # Automated unit & pipeline integrity tests
├── test_integration.py               # End-to-end SVM & optional agent integration suite
├── ML_project.ipynb                  # Clean, top-to-bottom executable research notebook
├── requirements.txt                  # Pinned reproducible Python dependencies
├── CHANGES.md                        # Changelog addressing audit & professor feedback
└── README.md                         # Project documentation
```

---

## 15. Installation Instructions

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# Optional (only needed for the Azure AI Foundry chat assistant, NOT local SVM predictions):
# Copy-Item .env.example .env
```

---

## 16. Running Experiments, Tests, and Notebook

```bash
# 1. Run full reproducible experiment pipeline (generates results/*.csv, visualizations, dashboards)
python -m src.experiments

# 2. Run unit & pipeline tests (no Azure server needed)
python -m pytest -v tests/test_pipeline.py

# 3. Run complete test suite (requires optional local agent server on port 8088 for live agent tests)
python -m pytest -q

# 4. Execute the Jupyter notebook from a fresh kernel top-to-bottom
python -m nbconvert --to notebook --execute --inplace ML_project.ipynb --ExecutePreprocessor.timeout=600
```

---

## 17. Streamlit Application & Optional Agent Service

The Streamlit interface operates **locally** for risk classification using `models/maternal_risk_model.joblib` via `src/predict.py` and does **not** require Azure credentials or connectivity for SVM risk prediction.

```bash
# Launch the Streamlit research dashboard and local SVM risk predictor
python -m streamlit run app/streamlit_app.py
```

*(Optional)* To enable the AI Assistant tab and live agent integration tests (`test_integration.py`), start the local Azure AI Foundry Responses server in a separate terminal (requires valid `.env` and Azure authentication):

```powershell
cd agent-framework-agent-with-local-tools-responses\src\agent-framework-agent-with-local-tools-responses
.\.venv\Scripts\python.exe main.py
```

---

## 18. Model Artifact & Library Versions

- **Path:** `models/maternal_risk_model.joblib` (synced with agent copy under `agent-framework-agent-with-local-tools-responses/.../models/maternal_risk_model.joblib`)
- **Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()` → `SVC(kernel="rbf", C=10, gamma=0.01, probability=False)`
- **Environment Versions (pinned in `requirements.txt`):** Python `3.14.8`, `scikit-learn==1.9.1`, `pandas==3.1.0`, `numpy==2.5.4`, `scipy==1.18.1`, `joblib==1.6.0`, `streamlit==1.66.1`.
- **Compatibility & Retraining Note:** The original artifact was serialized under `scikit-learn 1.8.0`. To eliminate version-mismatch warnings without suppressing `UserWarning` in `src/predict.py`, the exact validated pipeline was retrained under `scikit-learn 1.9.1` on `data/raw/maternal_health_risk.csv` and verified to produce **1,014 / 1,014 (100.0%)** identical predictions compared to the `1.8.0` artifact.
- **Usage Scope:** This full-data artifact is used strictly for local prototype inference and has **not** been evaluated on an independent external clinical dataset; generalisation estimates are given by nested grouped CV (`Section 11B`). Because `probability=False`, calibrated probabilities are not output.

---

## 19. Citation & Licence

If you use the dataset, please cite the original creator under **CC BY 4.0**:

> Ahmed, M. (2020). *Maternal Health Risk* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DP5D

```bibtex
@misc{maternal_health_risk_863,
  author       = {Ahmed, Marzia},
  title        = {{Maternal Health Risk}},
  year         = {2020},
  howpublished = {UCI Machine Learning Repository},
  note         = {{DOI}: https://doi.org/10.24432/C5DP5D}
}
```
