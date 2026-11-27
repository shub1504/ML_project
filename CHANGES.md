# Changelog — Research, Reproducibility & Pipeline Enhancements

All enhancements below were implemented inside the working copy (`ML_Project_Shubhangi - Copy`) to address the professor's feedback with verified, code-generated outputs.

## Summary of Enhancements

1. **Streamlit Dashboard Synchronization (`app/streamlit_app.py`)**
   - Replaced outdated Colab v1 metrics (`0.6732`, `0.6799`, `0.8015`, `0.3958`) with verified `5 × 4` nested grouped-CV results for RBF SVM: Outer-Fold Mean ± SD Macro-F1 `0.6436 ± 0.0483`, Balanced Accuracy `0.6563 ± 0.0512`, High-Risk Recall `0.7906 ± 0.0874`, plus pooled OOF Macro-F1 `0.6447`, Balanced Accuracy `0.6565`, High-Risk Recall `0.7904`, and Mid-Risk Recall `0.3393`.
   - Clearly separated Outer-Fold Mean ± SD from Pooled OOF metrics, separated 5-fold screening CV from nested grouped CV, noted that the 0.80 high-risk recall target was not quite achieved in nested CV, and distinguished the full-data inference model from generalisation estimates.
   - Embedded the real code-generated nested OOF confusion matrix (`assets/visualizations/nested_cv_svm_confusion_matrix.png`) and live CSV tables from `results/nested_cv_results.csv` and `results/classwise_metrics.csv`.

2. **Outdated Result Files & Visualizations Cleanup (`assets/`)**
   - Archived earlier Colab v1 (`scikit-learn 1.8.0`) CSVs, `.svg` charts, and static infographic dashboards under `assets/archive_v1_colab/` with explanatory `README.md`.
   - Regenerated all 7 visualizations in `assets/visualizations/` and all 5 multi-panel summary dashboards in `assets/dashboards/` with descriptive, protocol-tagged filenames directly from executed code.

3. **Scikit-Learn Version Compatibility & Dependency Pinning**
   - Removed `warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")` from `src/predict.py` and the agent's `maternal_predict.py`.
   - Performed controlled retraining of the exact validated RBF SVM pipeline (`C=10, gamma=0.01`) under `scikit-learn==1.9.1`, verified 1,014/1,014 exact prediction agreement against the `1.8.0` artifact, updated both root and agent `.joblib` artifacts and `models/model_metadata.json`, and pinned exact library versions in `requirements.txt`.

4. **Project-Relative Dataset Management & Verification**
   - Verified the source dataset (`1,014` rows × `7` columns, `0` missing values) and copied it unmodified to `data/raw/maternal_health_risk.csv`.
   - Documented the 1,014 vs. 1,013 UCI catalogue row-count discrepancy, CC BY 4.0 licence, DOI, and access/copy date (`2026-11-26`).

2. **Reusable Leakage-Free Preprocessing (`src/preprocessing.py`)**
   - Implemented `load_maternal_dataset`, `assess_data_quality`, `compute_feature_profile_groups`, `create_grouped_cv_splits`, `EncodedMLPClassifier`, and pipeline builders (`SimpleImputer(strategy="median")` and fold-wise `StandardScaler()` inside scikit-learn `Pipeline` objects).
   - Enforced `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with explicit zero-group-overlap assertions.

3. **Two `DummyClassifier` Baselines (`src/experiments.py`)**
   - Added `DummyClassifier(strategy="most_frequent")` and `DummyClassifier(strategy="stratified", random_state=42)` inside the exact same 5-fold grouped CV protocol.
   - Evaluated measurable research criteria (High-Risk Recall $\ge 0.80$, Macro-F1 > both Dummy baselines) across all five ML models.

4. **Strict Protocol Separation & Real Out-of-Fold Evaluation**
   - Clearly separated 5-fold grouped screening (default hyperparameters), 5×4 nested grouped CV (Macro-F1 inner tuning across all five ML models), and diagnostic class-weight tuning (`results/class_weight_diagnostic.csv`).
   - Removed all manually hardcoded/reconstructed confusion matrix and nested-CV result cells from `ML_project.ipynb`; all tables, confusion matrices, and figures are now computed directly from actual model predictions.

5. **Feature Relevance & Ablation Studies**
   - Added Pearson/Spearman correlations, Mutual Information (full sample and 5-fold training Mean ± SD), and 5-fold grouped permutation importance (`results/feature_importance.csv`), explicitly noting non-causality.
   - Executed feature ablation (`All 6 features`, `BP-only`, and six `Drop-one-feature` experiments) in `results/feature_ablation_results.csv`, establishing why blood pressure alone is insufficient and quantifying each feature's incremental contribution (including `Age`'s minimal incremental impact).

6. **`HeartRate = 7` Anomaly Investigation & Sensitivity Analysis**
   - Identified the two identical `HeartRate = 7` records (indices `499`, `908`, `low risk`) without deleting them from raw data.
   - Executed sensitivity comparison (`n = 1,014` vs. `n = 1,012`) across all models (`results/heart_rate_sensitivity.csv`).

7. **Notebook Cleanup, Execution & Automation**
   - Removed all Google Colab upload/download code, broken personal Windows paths, recovery cells, and hardcoded results from `ML_project.ipynb`.
   - Executed `ML_project.ipynb` top-to-bottom from a fresh kernel without errors.
   - Generated all CSV outputs under `results/` and seven 300-DPI PNG visualizations under `assets/visualizations/`.

8. **Testing, Dependencies & Documentation**
   - Updated `requirements.txt` with all required runtime, notebook, visualization, and test packages.
   - Added `tests/test_pipeline.py` covering data loading, quality diagnostics, grouped-fold zero-leakage, fold-wise imputation, local `models/maternal_risk_model.joblib` inference, and Streamlit local workflow compatibility.
   - Replaced the placeholder `README.md` with complete 19-section academic documentation including rural India transferability limitations and medical safety notices.
