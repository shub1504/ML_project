"""
MaternalRisk AI - Reproducible Research Experiment Runner
==========================================================
Executes the complete experimental pipeline on the local UCI Maternal Health
Risk dataset using grouped stratified cross-validation (StratifiedGroupKFold),
exports structured CSV tables to `results/`, and generates publication-quality
visualizations in `assets/visualizations/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict

from src.preprocessing import (
    CLASS_ORDER,
    DASHBOARDS_DIR,
    DEFAULT_DATA_PATH,
    FEATURES,
    FIGURES_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET,
    EncodedMLPClassifier,
    assess_data_quality,
    build_preprocessing_steps,
    build_screening_pipelines,
    build_svm_pipeline,
    compute_feature_profile_groups,
    create_grouped_cv_splits,
    load_maternal_dataset,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# -----------------------------------------------------------------------------
# Metric Helpers
# -----------------------------------------------------------------------------

def compute_fold_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute principal and per-class recall metrics for a single evaluation split."""
    y_t = np.asarray(y_true, dtype=str)
    y_p = np.asarray(y_pred, dtype=str)

    recalls = recall_score(y_t, y_p, labels=CLASS_ORDER, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_precision": float(
            precision_score(y_t, y_p, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "macro_f1": float(
            f1_score(y_t, y_p, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "low_risk_recall": float(recalls[0]),
        "mid_risk_recall": float(recalls[1]),
        "high_risk_recall": float(recalls[2]),
    }


def _macro_f1_scorer(estimator, X_val, y_true) -> float:
    preds = estimator.predict(X_val)
    return float(f1_score(y_true, preds, labels=CLASS_ORDER, average="macro", zero_division=0))


def evaluate_model_grouped_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    """
    Evaluate a pipeline across precomputed grouped CV folds.
    Returns (summary_stats, per_fold_rows, oof_predictions).
    """
    oof_pred = np.empty(len(y), dtype=object)
    fold_rows: list[dict[str, Any]] = []

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        est = clone(pipeline)
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = est.predict(X.iloc[val_idx])
        oof_pred[val_idx] = preds

        metrics = compute_fold_metrics(y.iloc[val_idx], preds)
        metrics["Fold"] = fold_num
        metrics["Held-out records"] = int(len(val_idx))
        fold_rows.append(metrics)

    fold_df = pd.DataFrame(fold_rows)
    summary = {
        "Macro F1 Mean": float(fold_df["macro_f1"].mean()),
        "Macro F1 SD": float(fold_df["macro_f1"].std(ddof=1)),
        "Balanced Accuracy Mean": float(fold_df["balanced_accuracy"].mean()),
        "Balanced Accuracy SD": float(fold_df["balanced_accuracy"].std(ddof=1)),
        "High-Risk Recall Mean": float(fold_df["high_risk_recall"].mean()),
        "High-Risk Recall SD": float(fold_df["high_risk_recall"].std(ddof=1)),
        "Mid-Risk Recall Mean": float(fold_df["mid_risk_recall"].mean()),
        "Mid-Risk Recall SD": float(fold_df["mid_risk_recall"].std(ddof=1)),
        "Low-Risk Recall Mean": float(fold_df["low_risk_recall"].mean()),
        "Low-Risk Recall SD": float(fold_df["low_risk_recall"].std(ddof=1)),
        "Accuracy Mean": float(fold_df["accuracy"].mean()),
        "Accuracy SD": float(fold_df["accuracy"].std(ddof=1)),
        "Pooled OOF Macro F1": float(
            f1_score(y, oof_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "Pooled OOF Balanced Accuracy": float(balanced_accuracy_score(y, oof_pred)),
        "Pooled OOF High-Risk Recall": float(
            recall_score(
                np.asarray(y) == "high risk",
                oof_pred == "high risk",
                zero_division=0,
            )
        ),
    }
    return summary, fold_rows, oof_pred.astype(str)


# -----------------------------------------------------------------------------
# Experiment 1: Data Quality & Class Distribution
# -----------------------------------------------------------------------------

def run_data_quality_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build structured data-quality summary and class-distribution tables."""
    qa = assess_data_quality(df)
    s = qa["summary"]

    quality_rows = [
        {"Metric": "Total records", "Value": s["total_records"], "Notes": "Actual CSV row count (UCI catalogue notes 1,013 in some descriptions)"},
        {"Metric": "Input features", "Value": s["num_features"], "Notes": ", ".join(FEATURES)},
        {"Metric": "Missing values (total)", "Value": s["missing_values_total"], "Notes": "Zero missing cells across all columns"},
        {"Metric": "Exact duplicate rows", "Value": s["exact_duplicate_rows"], "Notes": f"{s['unique_complete_records']} unique complete (feature + label) records"},
        {"Metric": "Unique 6-feature profiles", "Value": s["unique_feature_profiles"], "Notes": f"{s['repeated_feature_profiles']} profiles appear more than once"},
        {"Metric": "Conflicting feature profiles", "Value": s["conflicting_feature_profiles"], "Notes": f"{s['records_in_conflicting_profiles']} rows share identical features with >1 RiskLevel"},
        {"Metric": "HeartRate == 7 anomaly records", "Value": s["heart_rate_7_count"], "Notes": f"Indices {s['heart_rate_7_indices']}; 1 repeated profile (low risk), likely data-entry anomaly"},
        {"Metric": "Records with Age < 15", "Value": s["age_below_15_count"], "Notes": "Minimum Age = 10 years"},
        {"Metric": "Records with Age > 50", "Value": s["age_above_50_count"], "Notes": "Maximum Age = 70 years"},
        {"Metric": "Records with SystolicBP <= DiastolicBP", "Value": s["systolic_le_diastolic_count"], "Notes": "Physiological BP ordering consistency check"},
        {"Metric": "Records with BodyTemp > 102 F", "Value": s["body_temp_above_102_count"], "Notes": "Maximum BodyTemp = 103.0 F"},
    ]
    quality_df = pd.DataFrame(quality_rows)

    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    class_dist_df = pd.DataFrame(
        {
            "RiskLevel": CLASS_ORDER,
            "Count": [int(counts[c]) for c in CLASS_ORDER],
            "Percentage": [round(float(counts[c] / len(df) * 100.0), 2) for c in CLASS_ORDER],
        }
    )
    return quality_df, class_dist_df, qa


# -----------------------------------------------------------------------------
# Experiment 2: Screening (5 ML Models + 2 Dummy Baselines)
# -----------------------------------------------------------------------------

def run_screening_and_baselines(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """
    Evaluate 2 DummyClassifier baselines and 5 ML models on identical 5-fold
    StratifiedGroupKFold splits.
    """
    pipelines = build_screening_pipelines(random_state=random_state, include_baselines=True)
    summary_rows: list[dict[str, Any]] = []
    fold_detail_rows: list[dict[str, Any]] = []
    oof_preds: dict[str, np.ndarray] = {}

    for model_name, pipe in pipelines.items():
        summary, f_rows, oof = evaluate_model_grouped_cv(pipe, X, y, folds)
        oof_preds[model_name] = oof

        is_baseline = model_name.startswith("Dummy")
        row = {
            "Model": model_name,
            "Category": "Baseline" if is_baseline else "ML Classifier",
            "Protocol": "5-Fold Grouped CV (Default Hyperparameters)",
            **summary,
        }
        summary_rows.append(row)

        for fr in f_rows:
            fold_detail_rows.append(
                {
                    "Model": model_name,
                    "Category": "Baseline" if is_baseline else "ML Classifier",
                    "Protocol": "5-Fold Grouped CV (Default Hyperparameters)",
                    **fr,
                }
            )

    all_df = pd.DataFrame(summary_rows)
    dummy_max_f1 = all_df.loc[all_df["Category"] == "Baseline", "Macro F1 Mean"].max()
    all_df["Beats Both Dummy Macro-F1"] = all_df["Macro F1 Mean"] > dummy_max_f1
    all_df["Meets High-Risk Recall >= 0.80"] = all_df["High-Risk Recall Mean"] >= 0.80

    model_comp_df = (
        all_df[all_df["Category"] == "ML Classifier"]
        .sort_values("Macro F1 Mean", ascending=False)
        .reset_index(drop=True)
    )
    baseline_comp_df = all_df.sort_values("Macro F1 Mean", ascending=False).reset_index(drop=True)
    fold_detail_df = pd.DataFrame(fold_detail_rows)
    return model_comp_df, baseline_comp_df, fold_detail_df, oof_preds


# -----------------------------------------------------------------------------
# Experiment 3: Nested Grouped Cross-Validation (5 Outer x 4 Inner)
# -----------------------------------------------------------------------------

def get_nested_cv_search_spaces(random_state: int = RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Define hyperparameter grids for all five ML models in nested grouped CV."""
    return {
        "RBF Support Vector Machine": {
            "pipeline": Pipeline(
                build_preprocessing_steps(scale=True) + [("classifier", SVC(kernel="rbf"))]
            ),
            "params": {
                "classifier__C": [0.1, 1, 10],
                "classifier__gamma": ["scale", 0.01, 0.1],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "pipeline": Pipeline(
                build_preprocessing_steps(scale=False)
                + [("classifier", DecisionTreeClassifier(random_state=random_state))]
            ),
            "params": {
                "classifier__max_depth": [None, 3, 5, 8, 12],
                "classifier__min_samples_leaf": [1, 3, 5, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Multinomial Logistic Regression": {
            "pipeline": Pipeline(
                build_preprocessing_steps(scale=True)
                + [("classifier", LogisticRegression(max_iter=3000, random_state=random_state))]
            ),
            "params": {
                "classifier__C": [0.1, 1, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "k-Nearest Neighbours": {
            "pipeline": Pipeline(
                build_preprocessing_steps(scale=True) + [("classifier", KNeighborsClassifier())]
            ),
            "params": {
                "classifier__n_neighbors": [3, 5, 7, 11],
                "classifier__weights": ["uniform", "distance"],
            },
        },
        "Multi-Layer Perceptron": {
            "pipeline": Pipeline(
                build_preprocessing_steps(scale=True)
                + [("classifier", EncodedMLPClassifier(max_iter=2000, random_state=random_state))]
            ),
            "params": {
                "classifier__hidden_layer_sizes": [(32,), (64, 32)],
                "classifier__alpha": [0.0001, 0.01],
            },
        },
    }


def run_nested_grouped_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    outer_folds: list[tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], list[dict[str, Any]]]:
    """
    Run 5-outer x 4-inner nested StratifiedGroupKFold evaluation for all 5 ML models,
    selecting hyperparameters strictly inside inner folds via Macro-F1.
    """
    spaces = get_nested_cv_search_spaces(random_state=random_state)
    nested_rows: list[dict[str, Any]] = []
    nested_fold_rows: list[dict[str, Any]] = []
    nested_oof: dict[str, np.ndarray] = {}
    selected_param_logs: list[dict[str, Any]] = []

    for model_name, cfg in spaces.items():
        oof_pred = np.empty(len(y), dtype=object)
        fold_metrics_list: list[dict[str, Any]] = []

        for fold_num, (train_idx, test_idx) in enumerate(outer_folds, start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
            groups_train = np.asarray(groups)[train_idx]

            inner_cv = StratifiedGroupKFold(
                n_splits=4,
                shuffle=True,
                random_state=random_state + fold_num,
            )
            inner_folds = list(inner_cv.split(X_train, y_train, groups=groups_train))
            for i_idx, (itr, ival) in enumerate(inner_folds, start=1):
                assert set(groups_train[itr]).isdisjoint(set(groups_train[ival])), (
                    f"Inner fold {i_idx} leakage in outer fold {fold_num}"
                )

            search = GridSearchCV(
                estimator=clone(cfg["pipeline"]),
                param_grid=cfg["params"],
                scoring=_macro_f1_scorer,
                cv=inner_folds,
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            preds = search.predict(X_test)
            oof_pred[test_idx] = preds

            fm = compute_fold_metrics(y_test, preds)
            fm["Model"] = model_name
            fm["Fold"] = fold_num
            fm["Held-out records"] = int(len(test_idx))
            fm["Inner Best Macro F1"] = float(search.best_score_)
            fold_metrics_list.append(fm)
            nested_fold_rows.append(fm)

            selected_param_logs.append(
                {
                    "Model": model_name,
                    "Outer Fold": fold_num,
                    "Inner Best Macro F1": float(search.best_score_),
                    "Best Params": str(search.best_params_),
                }
            )

        oof_str = oof_pred.astype(str)
        nested_oof[model_name] = oof_str
        fdf = pd.DataFrame(fold_metrics_list)

        recalls_pooled = recall_score(y, oof_str, labels=CLASS_ORDER, average=None, zero_division=0)
        nested_rows.append(
            {
                "Model": model_name,
                "Protocol": "Nested Grouped CV (5 Outer x 4 Inner, Macro-F1)",
                "Outer Fold Macro F1 Mean": float(fdf["macro_f1"].mean()),
                "Outer Fold Macro F1 SD": float(fdf["macro_f1"].std(ddof=1)),
                "Outer Fold Balanced Acc Mean": float(fdf["balanced_accuracy"].mean()),
                "Outer Fold Balanced Acc SD": float(fdf["balanced_accuracy"].std(ddof=1)),
                "Outer Fold High-Risk Recall Mean": float(fdf["high_risk_recall"].mean()),
                "Outer Fold High-Risk Recall SD": float(fdf["high_risk_recall"].std(ddof=1)),
                "Pooled Nested OOF Macro F1": float(
                    f1_score(y, oof_str, labels=CLASS_ORDER, average="macro", zero_division=0)
                ),
                "Pooled Nested OOF Balanced Accuracy": float(balanced_accuracy_score(y, oof_str)),
                "Pooled Nested OOF Low-Risk Recall": float(recalls_pooled[0]),
                "Pooled Nested OOF Mid-Risk Recall": float(recalls_pooled[1]),
                "Pooled Nested OOF High-Risk Recall": float(recalls_pooled[2]),
            }
        )

    nested_df = pd.DataFrame(nested_rows).sort_values(
        "Outer Fold Macro F1 Mean", ascending=False
    ).reset_index(drop=True)
    nested_folds_df = pd.DataFrame(nested_fold_rows)
    return nested_df, nested_folds_df, nested_oof, selected_param_logs


# -----------------------------------------------------------------------------
# Experiment 4: Diagnostic Class-Weight Analysis (Clearly Separated Protocol)
# -----------------------------------------------------------------------------

def run_class_weight_diagnostic(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Diagnostic experiment evaluating mid-risk class-weight sensitivity for fixed
    RBF SVM (C=10, gamma=0.01). Reported separately from screening and nested CV.
    """
    rows: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}

    for weight in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]:
        cw = None if weight == 1.0 else {"low risk": 1.0, "mid risk": weight, "high risk": 1.0}
        pipe = build_svm_pipeline(C=10.0, gamma=0.01, class_weight=cw)
        summary, _, oof = evaluate_model_grouped_cv(pipe, X, y, folds)
        label = "Unweighted (1.0)" if weight == 1.0 else f"Mid-Risk Weight {weight:.1f}"
        preds_map[label] = oof
        rows.append(
            {
                "Configuration": label,
                "Mid-Risk Weight": weight,
                "Protocol": "Diagnostic Grouped CV (Fixed C=10, gamma=0.01)",
                **summary,
            }
        )

    # Also compare nested inner-CV selection between unweighted and mid-risk weight 1.1
    outer_tuned = np.empty(len(y), dtype=object)
    weight_candidates = [None, {"low risk": 1.0, "mid risk": 1.1, "high risk": 1.0}]
    for fold_num, (train_idx, test_idx) in enumerate(folds, start=1):
        inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=100 + fold_num)
        inner_folds = list(inner_cv.split(X.iloc[train_idx], y.iloc[train_idx], groups=groups[train_idx]))
        search = GridSearchCV(
            estimator=build_svm_pipeline(C=10.0, gamma=0.01),
            param_grid={"classifier__class_weight": weight_candidates},
            scoring="f1_macro",
            cv=inner_folds,
            refit=True,
            n_jobs=1,
        )
        search.fit(X.iloc[train_idx], y.iloc[train_idx])
        outer_tuned[test_idx] = search.predict(X.iloc[test_idx])

    outer_tuned_str = outer_tuned.astype(str)
    preds_map["Inner-CV-Selected Weight"] = outer_tuned_str
    recalls = recall_score(y, outer_tuned_str, labels=CLASS_ORDER, average=None, zero_division=0)
    rows.append(
        {
            "Configuration": "Inner-CV-Selected Weight ({None, mid=1.1})",
            "Mid-Risk Weight": np.nan,
            "Protocol": "Diagnostic Nested Class-Weight (Fixed C=10, gamma=0.01)",
            "Macro F1 Mean": np.nan,
            "Macro F1 SD": np.nan,
            "Balanced Accuracy Mean": np.nan,
            "Balanced Accuracy SD": np.nan,
            "High-Risk Recall Mean": np.nan,
            "High-Risk Recall SD": np.nan,
            "Mid-Risk Recall Mean": np.nan,
            "Mid-Risk Recall SD": np.nan,
            "Low-Risk Recall Mean": np.nan,
            "Low-Risk Recall SD": np.nan,
            "Accuracy Mean": np.nan,
            "Accuracy SD": np.nan,
            "Pooled OOF Macro F1": float(f1_score(y, outer_tuned_str, labels=CLASS_ORDER, average="macro", zero_division=0)),
            "Pooled OOF Balanced Accuracy": float(balanced_accuracy_score(y, outer_tuned_str)),
            "Pooled OOF High-Risk Recall": float(recalls[2]),
        }
    )

    return pd.DataFrame(rows), preds_map


# -----------------------------------------------------------------------------
# Class-wise Metrics Builder
# -----------------------------------------------------------------------------

def build_classwise_metrics_table(
    y: pd.Series,
    oof_dict_by_protocol: list[tuple[str, str, np.ndarray]],
) -> pd.DataFrame:
    """Generate class-wise precision, recall, F1, and support from real OOF predictions."""
    y_arr = np.asarray(y, dtype=str)
    rows: list[dict[str, Any]] = []
    for protocol, model_name, preds in oof_dict_by_protocol:
        report = classification_report(
            y_arr,
            preds,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        )
        for cls in CLASS_ORDER:
            rows.append(
                {
                    "Protocol": protocol,
                    "Model": model_name,
                    "RiskClass": cls,
                    "Precision": float(report[cls]["precision"]),
                    "Recall": float(report[cls]["recall"]),
                    "F1Score": float(report[cls]["f1-score"]),
                    "Support": int(report[cls]["support"]),
                }
            )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Experiment 5: Feature Relevance (Correlation, Mutual Information, Permutation)
# -----------------------------------------------------------------------------

def run_feature_relevance_analysis(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute statistical association metrics (Pearson/Spearman correlations,
    Mutual Information across folds and full sample) and 5-fold grouped-CV
    permutation importance for RBF SVM (C=10, gamma=0.01).
    """
    ordinal_map = {"low risk": 0, "mid risk": 1, "high risk": 2}
    y_ord = y.map(ordinal_map)

    risk_dummies = pd.get_dummies(y, prefix="risk", dtype=int)[
        ["risk_low risk", "risk_mid risk", "risk_high risk"]
    ]
    corr_matrix = pd.concat([X.reset_index(drop=True), risk_dummies.reset_index(drop=True)], axis=1).corr()

    # Full-dataset MI (descriptive) and fold-wise training MI (Mean ± SD)
    mi_full = mutual_info_classif(X, y_ord, random_state=random_state)
    fold_mi_list = []
    perm_rows: list[dict[str, Any]] = []

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        mi_tr = mutual_info_classif(X_tr, y_tr.map(ordinal_map), random_state=random_state + fold_num)
        fold_mi_list.append(mi_tr)

        svm = build_svm_pipeline(C=10.0, gamma=0.01)
        svm.fit(X_tr, y_tr)
        perm = permutation_importance(
            svm,
            X_va,
            y_va,
            scoring=_macro_f1_scorer,
            n_repeats=15,
            random_state=random_state + fold_num,
            n_jobs=1,
        )
        for f_idx, feat in enumerate(X.columns):
            perm_rows.append(
                {
                    "Fold": fold_num,
                    "Feature": feat,
                    "Mean F1 decrease": float(perm.importances_mean[f_idx]),
                    "Within-fold SD": float(perm.importances_std[f_idx]),
                }
            )

    fold_mi_arr = np.vstack(fold_mi_list)
    perm_df = pd.DataFrame(perm_rows)
    perm_summary = (
        perm_df.groupby("Feature")
        .agg(
            Perm_MacroF1_Drop_Mean=("Mean F1 decrease", "mean"),
            Perm_MacroF1_Drop_AcrossFold_SD=("Mean F1 decrease", "std"),
            Perm_WithinFold_SD_Mean=("Within-fold SD", "mean"),
        )
        .reset_index()
    )

    rel_rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(X.columns):
        pearson_ord = float(X[feat].corr(y_ord, method="pearson"))
        spearman_ord = float(X[feat].corr(y_ord, method="spearman"))
        rel_rows.append(
            {
                "Feature": feat,
                "Pearson_r_OrdinalRisk": pearson_ord,
                "Spearman_rho_OrdinalRisk": spearman_ord,
                "Pearson_r_LowRisk": float(corr_matrix.loc[feat, "risk_low risk"]),
                "Pearson_r_MidRisk": float(corr_matrix.loc[feat, "risk_mid risk"]),
                "Pearson_r_HighRisk": float(corr_matrix.loc[feat, "risk_high risk"]),
                "Mutual_Info_Full": float(mi_full[idx]),
                "Mutual_Info_5FoldTrain_Mean": float(fold_mi_arr[:, idx].mean()),
                "Mutual_Info_5FoldTrain_SD": float(fold_mi_arr[:, idx].std(ddof=1)),
            }
        )

    relevance_df = (
        pd.DataFrame(rel_rows)
        .merge(perm_summary, on="Feature", how="left")
        .sort_values("Perm_MacroF1_Drop_Mean", ascending=False)
        .reset_index(drop=True)
    )
    return relevance_df, corr_matrix


# -----------------------------------------------------------------------------
# Experiment 6: Feature Ablation (All 6, BP-only, Drop-One-Feature)
# -----------------------------------------------------------------------------

def run_feature_ablation(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """
    Run feature ablation using the exact same 5-fold grouped splits and
    comparable RBF SVM pipeline (C=10, gamma=0.01):
      1. All 6 features
      2. BP-only (SystolicBP, DiastolicBP)
      3. Drop-one-feature (removing each feature individually)
    """
    ablation_configs: list[tuple[str, list[str]]] = [
        ("All 6 features", list(FEATURES)),
        ("BP-only (SystolicBP + DiastolicBP)", ["SystolicBP", "DiastolicBP"]),
    ] + [(f"Drop {feat}", [f for f in FEATURES if f != feat]) for feat in FEATURES]

    rows: list[dict[str, Any]] = []
    baseline_f1 = None

    for name, cols in ablation_configs:
        pipe = build_svm_pipeline(C=10.0, gamma=0.01)
        summary, _, _ = evaluate_model_grouped_cv(pipe, X[cols], y, folds)
        if name == "All 6 features":
            baseline_f1 = summary["Macro F1 Mean"]
            baseline_bacc = summary["Balanced Accuracy Mean"]
            baseline_hr = summary["High-Risk Recall Mean"]

        rows.append(
            {
                "Experiment": name,
                "Num Features": len(cols),
                "Features Used": ", ".join(cols),
                "Model": "RBF SVM (C=10, gamma=0.01)",
                "Macro F1 Mean": summary["Macro F1 Mean"],
                "Macro F1 SD": summary["Macro F1 SD"],
                "Balanced Accuracy Mean": summary["Balanced Accuracy Mean"],
                "Balanced Accuracy SD": summary["Balanced Accuracy SD"],
                "High-Risk Recall Mean": summary["High-Risk Recall Mean"],
                "High-Risk Recall SD": summary["High-Risk Recall SD"],
            }
        )

    ablation_df = pd.DataFrame(rows)
    ablation_df["Delta Macro F1 vs All 6"] = ablation_df["Macro F1 Mean"] - baseline_f1
    ablation_df["Delta Balanced Acc vs All 6"] = ablation_df["Balanced Accuracy Mean"] - baseline_bacc
    ablation_df["Delta High-Risk Recall vs All 6"] = ablation_df["High-Risk Recall Mean"] - baseline_hr
    return ablation_df


# -----------------------------------------------------------------------------
# Experiment 7: HeartRate == 7 Sensitivity Analysis
# -----------------------------------------------------------------------------

def run_heart_rate_sensitivity(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Compare model performance with (n=1014) and without (n=1012) the two
    identical HeartRate == 7 records using identical StratifiedGroupKFold setup.
    """
    df_full = df.reset_index(drop=True)
    df_no_hr7 = df[df["HeartRate"] != 7].reset_index(drop=True)

    datasets = [
        ("With HeartRate=7 (Full, n=1014)", df_full),
        ("Without HeartRate=7 (n=1012)", df_no_hr7),
    ]

    rows: list[dict[str, Any]] = []
    for ds_label, sub_df in datasets:
        X_sub = sub_df[FEATURES].copy()
        y_sub = sub_df[TARGET].copy()
        grp_sub = compute_feature_profile_groups(sub_df, FEATURES)
        folds_sub, _ = create_grouped_cv_splits(X_sub, y_sub, grp_sub, n_splits=5, random_state=random_state)

        eval_models = build_screening_pipelines(random_state=random_state, include_baselines=False)
        eval_models["RBF SVM (Tuned C=10, gamma=0.01)"] = build_svm_pipeline(C=10.0, gamma=0.01)

        for model_name, pipe in eval_models.items():
            summary, _, _ = evaluate_model_grouped_cv(pipe, X_sub, y_sub, folds_sub)
            rows.append(
                {
                    "Dataset": ds_label,
                    "Records": int(len(sub_df)),
                    "Unique Groups": int(len(np.unique(grp_sub))),
                    "Model": model_name,
                    "Macro F1 Mean": summary["Macro F1 Mean"],
                    "Macro F1 SD": summary["Macro F1 SD"],
                    "Balanced Accuracy Mean": summary["Balanced Accuracy Mean"],
                    "Balanced Accuracy SD": summary["Balanced Accuracy SD"],
                    "High-Risk Recall Mean": summary["High-Risk Recall Mean"],
                    "High-Risk Recall SD": summary["High-Risk Recall SD"],
                }
            )

    sens_df = pd.DataFrame(rows)
    # Attach paired delta (Without - With) for each model
    full_map = sens_df[sens_df["Dataset"].str.startswith("With ")].set_index("Model")
    deltas_f1, deltas_bacc, deltas_hr = [], [], []
    for _, r in sens_df.iterrows():
        m = r["Model"]
        deltas_f1.append(float(r["Macro F1 Mean"] - full_map.loc[m, "Macro F1 Mean"]))
        deltas_bacc.append(float(r["Balanced Accuracy Mean"] - full_map.loc[m, "Balanced Accuracy Mean"]))
        deltas_hr.append(float(r["High-Risk Recall Mean"] - full_map.loc[m, "High-Risk Recall Mean"]))

    sens_df["Delta Macro F1 vs Full"] = deltas_f1
    sens_df["Delta Balanced Acc vs Full"] = deltas_bacc
    sens_df["Delta High-Risk Recall vs Full"] = deltas_hr
    return sens_df


# -----------------------------------------------------------------------------
# Visualization Generators
# -----------------------------------------------------------------------------

def generate_visualizations(
    df: pd.DataFrame,
    class_dist_df: pd.DataFrame,
    baseline_comp_df: pd.DataFrame,
    nested_df: pd.DataFrame,
    nested_oof: dict[str, np.ndarray],
    corr_matrix: pd.DataFrame,
    relevance_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    hr_sens_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save publication-quality PNG figures to assets/visualizations/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = ["#2E86AB", "#F6AE2D", "#D7263D"]
    bars = ax.bar(class_dist_df["RiskLevel"], class_dist_df["Count"], color=palette, edgecolor="#1E293B")
    ax.set_title("Class Distribution in UCI Maternal Health Risk Dataset (n = 1,014)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Risk Level", fontsize=11)
    ax.set_ylabel("Number of Records", fontsize=11)
    ax.set_ylim(0, max(class_dist_df["Count"]) * 1.18)
    for bar, (_, row) in zip(bars, class_dist_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{row['Count']} ({row['Percentage']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    p = figures_dir / "eda_class_distribution.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 2. Confusion matrix & per-class recall for leading nested-CV model
    leading_model = nested_df.iloc[0]["Model"]
    y_true = df[TARGET].to_numpy(dtype=str)
    y_pred = nested_oof[leading_model]
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    recalls = recall_score(y_true, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        linewidths=0.6,
        ax=axes[0],
    )
    axes[0].set_title(f"Nested Grouped-CV Confusion Matrix\n({leading_model})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("Actual Class")

    bars2 = axes[1].bar(CLASS_ORDER, recalls, color=palette, edgecolor="#1E293B")
    axes[1].axhline(0.80, color="#DC2626", linestyle="--", linewidth=1.3, label="High-Risk Recall Target (0.80)")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"Per-Class Recall (Nested OOF)\n({leading_model})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Actual Class")
    axes[1].set_ylabel("Recall")
    axes[1].legend(loc="upper right")
    for bar, val in zip(bars2, recalls):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.1%}", ha="center", fontweight="bold")
    fig.tight_layout()
    p = figures_dir / "nested_cv_svm_confusion_matrix.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 3. Feature correlation heatmap (features + risk indicators)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature and Risk-Indicator Pearson Correlation Matrix (n = 1,014)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    p = figures_dir / "eda_feature_correlation_heatmap.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 4. Feature importance (Mutual Information & 5-fold Permutation Importance)
    rel_sorted_mi = relevance_df.sort_values("Mutual_Info_5FoldTrain_Mean", ascending=True)
    rel_sorted_perm = relevance_df.sort_values("Perm_MacroF1_Drop_Mean", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].barh(
        rel_sorted_mi["Feature"],
        rel_sorted_mi["Mutual_Info_5FoldTrain_Mean"],
        xerr=rel_sorted_mi["Mutual_Info_5FoldTrain_SD"],
        color="#0F766E",
        capsize=4,
    )
    axes[0].set_title("Mutual Information (5-Fold Training Mean ± SD)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mutual Information (nats)")

    axes[1].barh(
        rel_sorted_perm["Feature"],
        rel_sorted_perm["Perm_MacroF1_Drop_Mean"],
        xerr=rel_sorted_perm["Perm_MacroF1_Drop_AcrossFold_SD"],
        color="#1D4ED8",
        capsize=4,
    )
    axes[1].axvline(0, color="#475569", linestyle="--", linewidth=1)
    axes[1].set_title("RBF SVM Permutation Importance (5-Fold Held-Out Mean ± SD)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Macro-F1 Decrease After Feature Shuffling")
    fig.suptitle("Predictive Feature Relevance (Association Only, Non-Causal)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = figures_dir / "feature_relevance_mi_and_permutation.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 5. Model comparison (5 ML models + 2 Dummy baselines)
    comp_sorted = baseline_comp_df.sort_values("Macro F1 Mean", ascending=True)
    y_pos = np.arange(len(comp_sorted))
    h = 0.26

    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    ax.barh(y_pos + h, comp_sorted["Macro F1 Mean"], height=h, xerr=comp_sorted["Macro F1 SD"], capsize=3, label="Macro-F1", color="#2563EB")
    ax.barh(y_pos, comp_sorted["Balanced Accuracy Mean"], height=h, xerr=comp_sorted["Balanced Accuracy SD"], capsize=3, label="Balanced Accuracy", color="#0D9488")
    ax.barh(y_pos - h, comp_sorted["High-Risk Recall Mean"], height=h, xerr=comp_sorted["High-Risk Recall SD"], capsize=3, label="High-Risk Recall", color="#E11D48")
    ax.axvline(0.80, color="#E11D48", linestyle="--", linewidth=1.2, label="High-Risk Recall Target (0.80)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp_sorted["Model"], fontsize=10)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Score (5-Fold Grouped CV Mean ± SD)")
    ax.set_title("Grouped 5-Fold Screening: ML Classifiers vs. Dummy Baselines", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = figures_dir / "screening_cv_model_comparison.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 6. Feature ablation
    abl_plot = ablation_df.iloc[::-1].reset_index(drop=True)
    y_pos_a = np.arange(len(abl_plot))
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.barh(y_pos_a + 0.18, abl_plot["Macro F1 Mean"], height=0.35, xerr=abl_plot["Macro F1 SD"], capsize=3, label="Macro-F1", color="#2563EB")
    ax.barh(y_pos_a - 0.18, abl_plot["High-Risk Recall Mean"], height=0.35, xerr=abl_plot["High-Risk Recall SD"], capsize=3, label="High-Risk Recall", color="#E11D48")
    ax.set_yticks(y_pos_a)
    ax.set_yticklabels(abl_plot["Experiment"], fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score (5-Fold Grouped CV Mean ± SD)")
    ax.set_title("Feature Ablation Analysis (RBF SVM, C=10, gamma=0.01)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = figures_dir / "feature_ablation_svm.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 7. Heart-rate sensitivity comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    sns.barplot(
        data=hr_sens_df,
        x="Model",
        y="Macro F1 Mean",
        hue="Dataset",
        ax=axes[0],
        palette=["#334155", "#0EA5E9"],
    )
    axes[0].set_title("Macro-F1 Sensitivity to HeartRate = 7", fontsize=12, fontweight="bold")
    axes[0].set_ylim(0, 0.85)
    axes[0].tick_params(axis="x", rotation=25)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")

    sns.barplot(
        data=hr_sens_df,
        x="Model",
        y="High-Risk Recall Mean",
        hue="Dataset",
        ax=axes[1],
        palette=["#334155", "#E11D48"],
    )
    axes[1].axhline(0.80, color="#DC2626", linestyle="--", linewidth=1.1)
    axes[1].set_title("High-Risk Recall Sensitivity to HeartRate = 7", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=25)
    for lbl in axes[1].get_xticklabels():
        lbl.set_ha("right")

    fig.suptitle("Sensitivity Analysis: Full Dataset (n = 1,014) vs. Excluding HeartRate = 7 (n = 1,012)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = figures_dir / "heart_rate_7_sensitivity.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    return saved


def generate_dashboards(
    df: pd.DataFrame,
    baseline_comp_df: pd.DataFrame,
    nested_df: pd.DataFrame,
    nested_oof: dict[str, np.ndarray],
    cw_diag_df: pd.DataFrame,
    relevance_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    hr_sens_df: pd.DataFrame,
    dashboards_dir: Path = DASHBOARDS_DIR,
) -> list[Path]:
    """Generate code-rendered multi-panel summary dashboards synchronized with results/ CSVs."""
    dashboards_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []
    palette = ["#2E86AB", "#F6AE2D", "#D7263D"]

    # 1. Nested Grouped-CV SVM Summary Dashboard
    leading = nested_df.iloc[0]
    y_true = df[TARGET].to_numpy(dtype=str)
    y_pred = nested_oof[leading["Model"]]
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    recalls = recall_score(y_true, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    nested_sorted = nested_df.sort_values("Outer Fold Macro F1 Mean", ascending=True)
    axes[0].barh(
        nested_sorted["Model"],
        nested_sorted["Outer Fold Macro F1 Mean"],
        xerr=nested_sorted["Outer Fold Macro F1 SD"],
        color="#2563EB",
        capsize=4,
    )
    axes[0].set_xlim(0, 0.85)
    axes[0].set_title("5x4 Nested Grouped CV\nOuter-Fold Macro-F1 (Mean ± SD)", fontweight="bold")
    axes[0].set_xlabel("Macro-F1")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        linewidths=0.6,
        ax=axes[1],
    )
    axes[1].set_title(f"Pooled Nested OOF Confusion Matrix\n({leading['Model']})", fontweight="bold")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("Actual Class")

    bars = axes[2].bar(CLASS_ORDER, recalls, color=palette, edgecolor="#1E293B")
    axes[2].axhline(0.80, color="#DC2626", linestyle="--", linewidth=1.2, label="Target High-Risk Recall (0.80)")
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title(
        f"Pooled OOF Recall ({leading['Model']})\n"
        f"Outer F1={leading['Outer Fold Macro F1 Mean']:.4f}±{leading['Outer Fold Macro F1 SD']:.4f} | "
        f"Pooled F1={leading['Pooled Nested OOF Macro F1']:.4f}",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[2].set_ylabel("Recall")
    axes[2].legend(loc="upper right", fontsize=8.5)
    for bar, val in zip(bars, recalls):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.1%}", ha="center", fontweight="bold")

    fig.suptitle("MaternalRisk AI — Nested Grouped Cross-Validation Dashboard (scikit-learn 1.9.1)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    p = dashboards_dir / "nested_grouped_cv_svm_dashboard.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 2. Screening CV vs Baselines Dashboard
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    b_sorted = baseline_comp_df.sort_values("Macro F1 Mean", ascending=True)
    colors = ["#94A3B8" if cat == "Baseline" else "#1D4ED8" for cat in b_sorted["Category"]]
    axes[0].barh(b_sorted["Model"], b_sorted["Macro F1 Mean"], xerr=b_sorted["Macro F1 SD"], color=colors, capsize=4)
    axes[0].set_xlim(0, 0.85)
    axes[0].set_title("5-Fold Screening: Macro-F1 (Mean ± SD)", fontweight="bold")
    axes[0].set_xlabel("Macro-F1")

    axes[1].barh(b_sorted["Model"], b_sorted["High-Risk Recall Mean"], xerr=b_sorted["High-Risk Recall SD"], color=["#94A3B8" if cat == "Baseline" else "#E11D48" for cat in b_sorted["Category"]], capsize=4)
    axes[1].axvline(0.80, color="#DC2626", linestyle="--", linewidth=1.2, label="Target (0.80)")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_title("5-Fold Screening: High-Risk Recall (Mean ± SD)", fontweight="bold")
    axes[1].set_xlabel("High-Risk Recall")
    axes[1].legend(loc="lower right")
    fig.suptitle("5-Fold Grouped Screening CV: ML Classifiers vs. DummyClassifier Baselines", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = dashboards_dir / "screening_cv_vs_baselines_dashboard.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 3. Class-Weight Diagnostic Dashboard
    sweep_df = cw_diag_df[cw_diag_df["Mid-Risk Weight"].notna()].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    axes[0].plot(sweep_df["Mid-Risk Weight"], sweep_df["Macro F1 Mean"], marker="o", label="Macro-F1", color="#2563EB", linewidth=2)
    axes[0].plot(sweep_df["Mid-Risk Weight"], sweep_df["Balanced Accuracy Mean"], marker="s", label="Balanced Accuracy", color="#0D9488", linewidth=2)
    axes[0].set_title("Diagnostic Overall Metrics vs. Mid-Risk Weight", fontweight="bold")
    axes[0].set_xlabel("Mid-Risk Class Weight (Fixed C=10, gamma=0.01)")
    axes[0].set_ylabel("5-Fold Grouped CV Mean")
    axes[0].set_ylim(0.55, 0.72)
    axes[0].legend()

    axes[1].plot(sweep_df["Mid-Risk Weight"], sweep_df["Low-Risk Recall Mean"], marker="o", label="Low-Risk Recall", color="#2E86AB", linewidth=2)
    axes[1].plot(sweep_df["Mid-Risk Weight"], sweep_df["Mid-Risk Recall Mean"], marker="^", label="Mid-Risk Recall", color="#F6AE2D", linewidth=2)
    axes[1].plot(sweep_df["Mid-Risk Weight"], sweep_df["High-Risk Recall Mean"], marker="d", label="High-Risk Recall", color="#D7263D", linewidth=2)
    axes[1].set_title("Class-Specific Recall Trade-Off vs. Mid-Risk Weight", fontweight="bold")
    axes[1].set_xlabel("Mid-Risk Class Weight")
    axes[1].set_ylabel("5-Fold Grouped CV Mean Recall")
    axes[1].set_ylim(0.30, 0.92)
    axes[1].legend()
    fig.suptitle("Diagnostic Experiment: Mid-Risk Class Weight Trade-Offs (Separate from Nested CV)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = dashboards_dir / "class_weight_diagnostic_dashboard.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 4. Feature Relevance & Ablation Dashboard
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    rel_p = relevance_df.sort_values("Perm_MacroF1_Drop_Mean", ascending=True)
    axes[0].barh(rel_p["Feature"], rel_p["Perm_MacroF1_Drop_Mean"], xerr=rel_p["Perm_MacroF1_Drop_AcrossFold_SD"], color="#1D4ED8", capsize=4)
    axes[0].axvline(0, color="#475569", linestyle="--")
    axes[0].set_title("5-Fold Permutation Importance (RBF SVM)", fontweight="bold")
    axes[0].set_xlabel("Macro-F1 Drop (Mean ± SD)")

    abl_p = ablation_df.iloc[::-1].reset_index(drop=True)
    axes[1].barh(abl_p["Experiment"], abl_p["Delta Macro F1 vs All 6"], color=["#0D9488" if v >= 0 else "#E11D48" for v in abl_p["Delta Macro F1 vs All 6"]])
    axes[1].axvline(0, color="#1E293B", linewidth=1.1)
    axes[1].set_title("Feature Ablation: Macro-F1 Change vs. All 6 Features", fontweight="bold")
    axes[1].set_xlabel("Delta Macro-F1")
    fig.suptitle("Feature Relevance & Ablation Dashboard (Predictive Association, Non-Causal)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p = dashboards_dir / "feature_relevance_and_ablation_dashboard.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    # 5. Heart-Rate Sensitivity Dashboard
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    sns.barplot(data=hr_sens_df, x="Model", y="Macro F1 Mean", hue="Dataset", ax=ax, palette=["#334155", "#0EA5E9"])
    ax.set_ylim(0, 0.80)
    ax.set_title("HeartRate = 7 Sensitivity Dashboard: Full (n=1,014) vs. Anomaly Excluded (n=1,012)", fontsize=12.5, fontweight="bold")
    ax.set_ylabel("5-Fold Grouped CV Macro-F1 Mean")
    ax.tick_params(axis="x", rotation=20)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout()
    p = dashboards_dir / "heart_rate_sensitivity_dashboard.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p)

    return saved


# -----------------------------------------------------------------------------
# Master Pipeline Runner
# -----------------------------------------------------------------------------

def run_all_experiments(
    data_path: Path | str | None = None,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    dashboards_dir: Path = DASHBOARDS_DIR,
) -> dict[str, Any]:
    """Execute every verified experiment, export all CSVs, and render all figures and dashboards."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    dashboards_dir.mkdir(parents=True, exist_ok=True)

    df = load_maternal_dataset(data_path or DEFAULT_DATA_PATH)
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = compute_feature_profile_groups(df, FEATURES)
    folds, fold_integrity_df = create_grouped_cv_splits(X, y, groups, n_splits=5, random_state=RANDOM_STATE)

    # 1. Data quality & class distribution
    quality_df, class_dist_df, qa = run_data_quality_audit(df)
    quality_df.to_csv(results_dir / "data_quality_summary.csv", index=False)
    class_dist_df.to_csv(results_dir / "class_distribution.csv", index=False)

    # 2. Screening & Dummy baselines
    model_comp_df, baseline_comp_df, screening_folds_df, screening_oof = run_screening_and_baselines(
        X, y, folds, random_state=RANDOM_STATE
    )
    model_comp_df.to_csv(results_dir / "model_comparison.csv", index=False)
    baseline_comp_df.to_csv(results_dir / "baseline_comparison.csv", index=False)

    # 3. Nested grouped CV (5 outer x 4 inner)
    nested_df, nested_folds_df, nested_oof, nested_param_logs = run_nested_grouped_cv(
        X, y, groups, folds, random_state=RANDOM_STATE
    )
    nested_df.to_csv(results_dir / "nested_cv_results.csv", index=False)

    # 4. Class-weight diagnostic (separate protocol)
    cw_diag_df, cw_oof = run_class_weight_diagnostic(X, y, groups, folds)
    cw_diag_df.to_csv(results_dir / "class_weight_diagnostic.csv", index=False)

    # 5. Fold-level performance (combining integrity + screening + nested outer folds)
    fold_perf_df = pd.concat(
        [
            screening_folds_df,
            nested_folds_df.assign(Category="ML Classifier (Nested)", Protocol="Nested Grouped CV (5 Outer x 4 Inner)"),
        ],
        ignore_index=True,
    )
    fold_perf_df.to_csv(results_dir / "fold_performance.csv", index=False)
    fold_integrity_df.to_csv(results_dir / "fold_integrity_check.csv", index=False)

    # 6. Class-wise metrics from real OOF predictions
    oof_records: list[tuple[str, str, np.ndarray]] = []
    for name, preds in screening_oof.items():
        oof_records.append(("5-Fold Grouped Screening", name, preds))
    for name, preds in nested_oof.items():
        oof_records.append(("Nested Grouped CV (5x4)", name, preds))
    for name, preds in cw_oof.items():
        oof_records.append(("Diagnostic Class-Weight SVM (C=10, gamma=0.01)", name, preds))
    classwise_df = build_classwise_metrics_table(y, oof_records)
    classwise_df.to_csv(results_dir / "classwise_metrics.csv", index=False)

    # 7. Feature relevance
    relevance_df, corr_matrix = run_feature_relevance_analysis(X, y, folds, random_state=RANDOM_STATE)
    relevance_df.to_csv(results_dir / "feature_importance.csv", index=False)

    # 8. Feature ablation
    ablation_df = run_feature_ablation(X, y, folds)
    ablation_df.to_csv(results_dir / "feature_ablation_results.csv", index=False)

    # 9. HeartRate == 7 sensitivity
    hr_sens_df = run_heart_rate_sensitivity(df, random_state=RANDOM_STATE)
    hr_sens_df.to_csv(results_dir / "heart_rate_sensitivity.csv", index=False)

    # 10. Figures & Dashboards
    saved_figures = generate_visualizations(
        df=df,
        class_dist_df=class_dist_df,
        baseline_comp_df=baseline_comp_df,
        nested_df=nested_df,
        nested_oof=nested_oof,
        corr_matrix=corr_matrix,
        relevance_df=relevance_df,
        ablation_df=ablation_df,
        hr_sens_df=hr_sens_df,
        figures_dir=figures_dir,
    )
    saved_dashboards = generate_dashboards(
        df=df,
        baseline_comp_df=baseline_comp_df,
        nested_df=nested_df,
        nested_oof=nested_oof,
        cw_diag_df=cw_diag_df,
        relevance_df=relevance_df,
        ablation_df=ablation_df,
        hr_sens_df=hr_sens_df,
        dashboards_dir=dashboards_dir,
    )

    return {
        "df": df,
        "folds": folds,
        "fold_integrity": fold_integrity_df,
        "quality": quality_df,
        "qa_details": qa,
        "class_distribution": class_dist_df,
        "model_comparison": model_comp_df,
        "baseline_comparison": baseline_comp_df,
        "nested_cv_results": nested_df,
        "nested_param_logs": pd.DataFrame(nested_param_logs),
        "class_weight_diagnostic": cw_diag_df,
        "classwise_metrics": classwise_df,
        "feature_importance": relevance_df,
        "feature_ablation": ablation_df,
        "heart_rate_sensitivity": hr_sens_df,
        "fold_performance": fold_perf_df,
        "nested_oof": nested_oof,
        "screening_oof": screening_oof,
        "saved_figures": saved_figures,
        "saved_dashboards": saved_dashboards,
    }


if __name__ == "__main__":
    out = run_all_experiments()
    print("=== DATA QUALITY ===")
    print(out["quality"].to_string(index=False))
    print("\n=== BASELINE & MODEL SCREENING (5-FOLD GROUPED CV) ===")
    cols = [
        "Model",
        "Category",
        "Macro F1 Mean",
        "Macro F1 SD",
        "Balanced Accuracy Mean",
        "Balanced Accuracy SD",
        "High-Risk Recall Mean",
        "High-Risk Recall SD",
        "Beats Both Dummy Macro-F1",
        "Meets High-Risk Recall >= 0.80",
    ]
    print(out["baseline_comparison"][cols].round(4).to_string(index=False))
    print("\n=== NESTED GROUPED CV (5 OUTER x 4 INNER) ===")
    print(out["nested_cv_results"].round(4).to_string(index=False))
    print("\n=== FEATURE RELEVANCE ===")
    print(out["feature_importance"].round(4).to_string(index=False))
    print("\n=== FEATURE ABLATION ===")
    print(out["feature_ablation"][["Experiment", "Macro F1 Mean", "Macro F1 SD", "Balanced Accuracy Mean", "High-Risk Recall Mean", "Delta Macro F1 vs All 6"]].round(4).to_string(index=False))
    print("\n=== HEART RATE = 7 SENSITIVITY ===")
    print(out["heart_rate_sensitivity"][["Dataset", "Model", "Macro F1 Mean", "Balanced Accuracy Mean", "High-Risk Recall Mean", "Delta Macro F1 vs Full"]].round(4).to_string(index=False))
    print(f"\nGenerated {len(out['saved_figures'])} figures in {FIGURES_DIR}")
