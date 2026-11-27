"""
MaternalRisk AI - Unit & Pipeline Reproducibility Tests
========================================================
Verifies project-relative data loading, data-quality checks, grouped CV
leakage prevention, fold-wise preprocessing, local SVM artifact loading,
and prediction validation without requiring Azure connectivity.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DEFAULT_MODEL_PATH, VALID_RISK_CLASSES, load_trained_model, predict_maternal_risk
from src.preprocessing import (
    CLASS_ORDER,
    DEFAULT_DATA_PATH,
    FEATURES,
    RANDOM_STATE,
    TARGET,
    EncodedMLPClassifier,
    assess_data_quality,
    build_preprocessing_steps,
    build_screening_pipelines,
    compute_feature_profile_groups,
    create_grouped_cv_splits,
    load_maternal_dataset,
)


def test_dataset_loads_from_project_relative_path():
    assert DEFAULT_DATA_PATH.is_file(), f"Missing dataset at {DEFAULT_DATA_PATH}"
    df = load_maternal_dataset()
    assert df.shape == (1014, 7)
    assert list(df.columns) == FEATURES + [TARGET]
    assert int(df.isna().sum().sum()) == 0
    assert set(df[TARGET].unique()) == set(CLASS_ORDER)


def test_data_quality_diagnostics():
    df = load_maternal_dataset()
    qa = assess_data_quality(df)
    s = qa["summary"]
    assert s["total_records"] == 1014
    assert s["exact_duplicate_rows"] == 562
    assert s["unique_feature_profiles"] == 416
    assert s["conflicting_feature_profiles"] == 35
    assert s["records_in_conflicting_profiles"] == 215
    assert s["heart_rate_7_count"] == 2
    assert set(s["heart_rate_7_indices"]) == {499, 908}


def test_grouped_cv_zero_profile_leakage():
    df = load_maternal_dataset()
    X = df[FEATURES]
    y = df[TARGET]
    groups = compute_feature_profile_groups(df, FEATURES)
    assert len(np.unique(groups)) == 416

    folds_a, integrity_df = create_grouped_cv_splits(X, y, groups, n_splits=5, random_state=RANDOM_STATE)
    folds_b, _ = create_grouped_cv_splits(X, y, groups, n_splits=5, random_state=RANDOM_STATE)

    assert len(folds_a) == 5
    assert (integrity_df["Overlapping groups"] == 0).all()
    assert (integrity_df["Validation classes present"] == 3).all()

    total_val = 0
    for (tr_a, va_a), (tr_b, va_b) in zip(folds_a, folds_b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert set(groups[tr_a]).isdisjoint(set(groups[va_a]))
        total_val += len(va_a)

        # Verify raw 6-feature tuples do not overlap between train and val
        train_tuples = set(map(tuple, X.iloc[tr_a].to_numpy()))
        val_tuples = set(map(tuple, X.iloc[va_a].to_numpy()))
        assert train_tuples.isdisjoint(val_tuples)

    assert total_val == len(df)


def test_fold_wise_preprocessing_handles_missing_without_leakage():
    df = load_maternal_dataset()
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = compute_feature_profile_groups(df, FEATURES)
    folds, _ = create_grouped_cv_splits(X, y, groups, n_splits=5, random_state=RANDOM_STATE)
    train_idx, val_idx = folds[0]

    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    # Inject a NaN into validation only to verify train-fitted median imputation
    X_val.iloc[0, 0] = np.nan

    from sklearn.pipeline import Pipeline

    prep = Pipeline(build_preprocessing_steps(scale=True))
    prep.fit(X_train, y.iloc[train_idx])
    expected_age_median = float(X_train["Age"].median())
    assert math.isclose(float(prep.named_steps["imputer"].statistics_[0]), expected_age_median, rel_tol=1e-9)

    X_val_t = prep.transform(X_val)
    assert not np.isnan(X_val_t).any()


def test_screening_pipelines_include_two_dummies_and_five_models():
    pipes = build_screening_pipelines(random_state=RANDOM_STATE, include_baselines=True)
    expected_names = {
        "Dummy (Most Frequent)",
        "Dummy (Stratified)",
        "Multinomial Logistic Regression",
        "Decision Tree",
        "k-Nearest Neighbours",
        "RBF Support Vector Machine",
        "Multi-Layer Perceptron",
    }
    assert set(pipes.keys()) == expected_names
    assert isinstance(pipes["Multi-Layer Perceptron"].named_steps["model"], EncodedMLPClassifier)


def test_saved_model_artifact_loads_and_predicts_locally():
    import warnings
    assert DEFAULT_MODEL_PATH.is_file(), f"Missing model artifact at {DEFAULT_MODEL_PATH}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = load_trained_model()
    assert model is not None
    sklearn_version_warnings = [w for w in caught if "InconsistentVersionWarning" in type(w.message).__name__]
    assert not sklearn_version_warnings, f"Unexpected sklearn version mismatch warning: {sklearn_version_warnings}"

    pred_low = predict_maternal_risk(
        age=25, systolic_bp=120, diastolic_bp=80, blood_sugar=7.0, body_temp=98.0, heart_rate=70
    )
    pred_high = predict_maternal_risk(
        age=35, systolic_bp=140, diastolic_bp=100, blood_sugar=15.0, body_temp=98.0, heart_rate=90
    )
    assert pred_low in VALID_RISK_CLASSES
    assert pred_high in VALID_RISK_CLASSES
    assert pred_low == "low risk"
    assert pred_high == "high risk"


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"age": float("nan"), "systolic_bp": 120, "diastolic_bp": 80, "blood_sugar": 7.0, "body_temp": 98.0, "heart_rate": 70},
        {"age": float("inf"), "systolic_bp": 120, "diastolic_bp": 80, "blood_sugar": 7.0, "body_temp": 98.0, "heart_rate": 70},
        {"age": 25, "systolic_bp": None, "diastolic_bp": 80, "blood_sugar": 7.0, "body_temp": 98.0, "heart_rate": 70},
        {"age": True, "systolic_bp": 120, "diastolic_bp": 80, "blood_sugar": 7.0, "body_temp": 98.0, "heart_rate": 70},
        {"age": "25", "systolic_bp": 120, "diastolic_bp": 80, "blood_sugar": 7.0, "body_temp": 98.0, "heart_rate": 70},
    ],
)
def test_predict_maternal_risk_rejects_invalid_inputs(bad_kwargs):
    with pytest.raises(ValueError):
        predict_maternal_risk(**bad_kwargs)


def test_streamlit_app_preserves_local_svm_workflow():
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    assert app_path.is_file()
    source = app_path.read_text(encoding="utf-8")
    assert "from src.predict import predict_maternal_risk" in source
    assert "predict_maternal_risk(" in source
    # Verify outdated Colab v1 metrics were removed and latest nested CV metrics are displayed
    for stale in ("0.6732", "0.6799", "0.8015", "0.3958", "39.58%", "80.15%"):
        assert stale not in source, f"Outdated metric {stale} still present in streamlit_app.py"
    for current in ("0.6436", "0.6563", "0.7906", "0.6447", "0.6565", "0.7904", "0.3393"):
        assert current in source, f"Missing synchronized nested CV metric {current} in streamlit_app.py"
