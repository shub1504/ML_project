"""
MaternalRisk AI - Data Loading, Quality Auditing, and Preprocessing Utilities
=============================================================================
Reusable, leakage-free data loading, grouped cross-validation splitting, and
scikit-learn preprocessing pipelines for the UCI Maternal Health Risk dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# -----------------------------------------------------------------------------
# Project Paths and Constants
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "maternal_health_risk.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "assets" / "visualizations"
DASHBOARDS_DIR = PROJECT_ROOT / "assets" / "dashboards"

FEATURES = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
]
TARGET = "RiskLevel"
CLASS_ORDER = ["low risk", "mid risk", "high risk"]
RANDOM_STATE = 42


# -----------------------------------------------------------------------------
# Dataset Loading & Quality Auditing
# -----------------------------------------------------------------------------

def load_maternal_dataset(data_path: Path | str | None = None) -> pd.DataFrame:
    """
    Load the Maternal Health Risk CSV from a project-relative or explicit path
    and validate schema and target labels.
    """
    resolved_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at '{resolved_path}'. "
            "Expected project-relative file at 'data/raw/maternal_health_risk.csv'."
        )

    df = pd.read_csv(resolved_path)
    expected_cols = set(FEATURES + [TARGET])
    missing_cols = sorted(expected_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    df = df.copy()
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    unexpected_labels = sorted(set(df[TARGET].unique()) - set(CLASS_ORDER))
    if unexpected_labels:
        raise ValueError(
            f"Unexpected target labels found: {unexpected_labels}. "
            f"Expected subset of {CLASS_ORDER}."
        )

    return df


def assess_data_quality(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET,
) -> dict[str, Any]:
    """
    Compute data-quality diagnostics including missingness, exact duplicates,
    repeated feature profiles, conflicting labels, and unusual measurements.
    """
    feat_cols = list(features) if features is not None else list(FEATURES)

    profile_summary = (
        df.groupby(feat_cols, dropna=False)[target]
        .agg(
            records="size",
            unique_labels="nunique",
            observed_labels=lambda s: ", ".join(sorted(s.unique())),
        )
        .reset_index()
    )

    conflicts = profile_summary[profile_summary["unique_labels"] > 1].copy()
    hr_anomaly = df[df["HeartRate"] == 7]

    summary = {
        "total_records": int(len(df)),
        "num_columns": int(df.shape[1]),
        "num_features": int(len(feat_cols)),
        "missing_values_total": int(df[feat_cols + [target]].isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_complete_records": int(len(df.drop_duplicates())),
        "unique_feature_profiles": int(len(profile_summary)),
        "repeated_feature_profiles": int((profile_summary["records"] > 1).sum()),
        "conflicting_feature_profiles": int(len(conflicts)),
        "records_in_conflicting_profiles": int(conflicts["records"].sum()),
        "heart_rate_7_count": int(len(hr_anomaly)),
        "heart_rate_7_indices": hr_anomaly.index.tolist(),
        "age_below_15_count": int((df["Age"] < 15).sum()),
        "age_above_50_count": int((df["Age"] > 50).sum()),
        "systolic_le_diastolic_count": int((df["SystolicBP"] <= df["DiastolicBP"]).sum()),
        "body_temp_above_102_count": int((df["BodyTemp"] > 102.0).sum()),
    }

    feature_stats = (
        df[feat_cols]
        .agg(["min", "median", "mean", "std", "max"])
        .T.reset_index()
        .rename(columns={"index": "Feature"})
    )

    return {
        "summary": summary,
        "profile_summary": profile_summary,
        "conflicting_profiles": conflicts,
        "heart_rate_7_records": hr_anomaly.copy(),
        "feature_stats": feature_stats,
    }


# -----------------------------------------------------------------------------
# Grouped Cross-Validation Utilities
# -----------------------------------------------------------------------------

def compute_feature_profile_groups(
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> np.ndarray:
    """
    Assign identical integer group IDs to rows sharing exact feature vectors
    so that identical profiles never split across training and validation folds.
    """
    feat_cols = list(features) if features is not None else list(FEATURES)
    return (
        df.groupby(feat_cols, sort=False, dropna=False)
        .ngroup()
        .to_numpy()
    )


def create_grouped_cv_splits(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    """
    Create StratifiedGroupKFold splits and verify zero group-level leakage
    between training and validation partitions.
    """
    y_series = pd.Series(y).reset_index(drop=True)
    groups_arr = np.asarray(groups)

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    fold_rows: list[dict[str, Any]] = []

    for fold_num, (train_idx, val_idx) in enumerate(cv.split(X, y_series, groups=groups_arr), start=1):
        train_groups = set(groups_arr[train_idx].tolist())
        val_groups = set(groups_arr[val_idx].tolist())
        overlap = train_groups.intersection(val_groups)
        if overlap:
            raise AssertionError(
                f"Group leakage detected in fold {fold_num}: {len(overlap)} overlapping groups."
            )

        train_counts = y_series.iloc[train_idx].value_counts()
        val_counts = y_series.iloc[val_idx].value_counts()

        folds.append((train_idx, val_idx))
        fold_rows.append(
            {
                "Fold": fold_num,
                "Train records": int(len(train_idx)),
                "Validation records": int(len(val_idx)),
                "Train groups": int(len(train_groups)),
                "Validation groups": int(len(val_groups)),
                "Overlapping groups": int(len(overlap)),
                "Train classes present": int(train_counts.size),
                "Validation classes present": int(val_counts.size),
                "Val low risk": int(val_counts.get("low risk", 0)),
                "Val mid risk": int(val_counts.get("mid risk", 0)),
                "Val high risk": int(val_counts.get("high risk", 0)),
            }
        )

    return folds, pd.DataFrame(fold_rows)


# -----------------------------------------------------------------------------
# Leakage-Free Preprocessing & Model Pipelines
# -----------------------------------------------------------------------------

class EncodedMLPClassifier(ClassifierMixin, BaseEstimator):
    """
    Scikit-learn compatible MLPClassifier wrapper that handles string class labels
    internally via LabelEncoder inside each training fold.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        alpha: float = 0.0001,
        max_iter: int = 2000,
        random_state: int = RANDOM_STATE,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        self.model_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            max_iter=self.max_iter,
            early_stopping=False,
            random_state=self.random_state,
        )
        self.model_.fit(X, y_encoded)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        encoded_preds = self.model_.predict(X).astype(int)
        return self.label_encoder_.inverse_transform(encoded_preds)


def build_preprocessing_steps(
    scale: bool = True,
    impute_strategy: str = "median",
) -> list[tuple[str, Any]]:
    """
    Construct fold-safe preprocessing steps (imputation and optional scaling)
    for inclusion inside a scikit-learn Pipeline.
    """
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=impute_strategy)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def build_svm_pipeline(
    C: float = 10.0,
    gamma: float | str = 0.01,
    class_weight: dict[str, float] | str | None = None,
    impute_strategy: str = "median",
) -> Pipeline:
    """Create the RBF SVM pipeline matching the project's inference structure."""
    return Pipeline(
        build_preprocessing_steps(scale=True, impute_strategy=impute_strategy)
        + [("classifier", SVC(kernel="rbf", C=C, gamma=gamma, class_weight=class_weight))]
    )


def build_screening_pipelines(
    random_state: int = RANDOM_STATE,
    include_baselines: bool = True,
) -> dict[str, Pipeline]:
    """
    Build the comparative screening pipelines (two DummyClassifier baselines
    and five ML models) with fold-wise preprocessing inside each Pipeline.
    """
    pipelines: dict[str, Pipeline] = {}

    if include_baselines:
        pipelines["Dummy (Most Frequent)"] = Pipeline(
            build_preprocessing_steps(scale=False)
            + [("model", DummyClassifier(strategy="most_frequent"))]
        )
        pipelines["Dummy (Stratified)"] = Pipeline(
            build_preprocessing_steps(scale=False)
            + [("model", DummyClassifier(strategy="stratified", random_state=random_state))]
        )

    pipelines["Multinomial Logistic Regression"] = Pipeline(
        build_preprocessing_steps(scale=True)
        + [("model", LogisticRegression(max_iter=3000, random_state=random_state))]
    )
    pipelines["Decision Tree"] = Pipeline(
        build_preprocessing_steps(scale=False)
        + [("model", DecisionTreeClassifier(random_state=random_state))]
    )
    pipelines["k-Nearest Neighbours"] = Pipeline(
        build_preprocessing_steps(scale=True)
        + [("model", KNeighborsClassifier(n_neighbors=5))]
    )
    pipelines["RBF Support Vector Machine"] = Pipeline(
        build_preprocessing_steps(scale=True)
        + [("model", SVC(kernel="rbf"))]
    )
    pipelines["Multi-Layer Perceptron"] = Pipeline(
        build_preprocessing_steps(scale=True)
        + [
            (
                "model",
                EncodedMLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=2000,
                    random_state=random_state,
                ),
            )
        ]
    )

    return pipelines
