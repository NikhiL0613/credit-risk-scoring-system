"""
Credit Risk Scoring System - Unit Tests
========================================
Production-level tests for all pipeline components.
Run with: python -m pytest tests/test_pipeline.py -v
Or simply: python tests/test_pipeline.py
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_data_generation():
    """Test that data generator produces valid data."""
    print("  TEST 1: Data Generation...", end=" ")
    from src.data_generator import generate_credit_data
    df = generate_credit_data(n_samples=1000)

    assert len(df) == 1000, f"Expected 1000 rows, got {len(df)}"
    assert "loan_status" in df.columns, "Missing target column"
    assert df["loan_status"].isin([0, 1]).all(), "Target must be 0 or 1"
    assert df["loan_amnt"].min() >= 1000, "Loan amount too low"
    assert df["int_rate"].min() >= 5, "Interest rate too low"
    assert 0.1 < df["loan_status"].mean() < 0.5, "Default rate out of range"
    print("PASS")


def test_feature_engineering():
    """Test that feature engineering creates expected features."""
    print("  TEST 2: Feature Engineering...", end=" ")
    from src.data_generator import generate_credit_data
    from src.feature_engineering import engineer_features
    df = generate_credit_data(n_samples=500)
    df_featured, feat_names = engineer_features(df)

    expected = ["debt_to_income_ratio", "monthly_burden", "risk_composite",
                "delinquency_flag", "credit_history_years"]
    for feat in expected:
        assert feat in df_featured.columns, f"Missing feature: {feat}"

    assert len(feat_names) == 12, f"Expected 12 engineered features, got {len(feat_names)}"
    assert df_featured["delinquency_flag"].isin([0, 1]).all(), "Flag must be binary"
    print("PASS")


def test_preprocessing():
    """Test preprocessing handles missing values and encoding."""
    print("  TEST 3: Preprocessing...", end=" ")
    from src.data_generator import generate_credit_data
    from src.data_preprocessing import handle_missing_values, encode_categories

    df = generate_credit_data(n_samples=500)
    assert df.isnull().any().any(), "Test data should have missing values"

    df_clean = handle_missing_values(df)
    numeric_nulls = df_clean.select_dtypes(include=[np.number]).isnull().sum().sum()
    assert numeric_nulls == 0, f"Still have {numeric_nulls} numeric NaN values"

    df_encoded, _ = encode_categories(df_clean)
    assert "grade_encoded" in df_encoded.columns, "Missing grade encoding"
    assert "term_months" in df_encoded.columns, "Missing term encoding"
    print("PASS")


def test_risk_segmentation():
    """Test risk tiers are assigned correctly."""
    print("  TEST 4: Risk Segmentation...", end=" ")
    from src.risk_segmentation import segment_risk

    probs = np.array([0.1, 0.2, 0.4, 0.5, 0.7, 0.8, 0.95])
    df_risk, summary = segment_risk(probs)

    assert "LOW" in summary, "Missing LOW tier"
    assert "MEDIUM" in summary, "Missing MEDIUM tier"
    assert "HIGH" in summary, "Missing HIGH tier"
    assert summary["LOW"]["count"] == 2, "LOW should have 2 applicants"
    assert summary["MEDIUM"]["count"] == 2, "MEDIUM should have 2 applicants"
    assert summary["HIGH"]["count"] == 3, "HIGH should have 3 applicants"
    assert sum(s["count"] for s in summary.values()) == 7, "Counts don't add up"
    print("PASS")


def test_model_predictions():
    """Test that saved model can make predictions."""
    print("  TEST 5: Model Predictions...", end=" ")
    import joblib
    import json

    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "models", "best_model.pkl")
    features_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models", "feature_names.json")

    if not os.path.exists(model_path):
        print("SKIP (run pipeline first)")
        return

    model = joblib.load(model_path)
    with open(features_path) as f:
        feature_names = json.load(f)

    # Create dummy input
    X_dummy = np.zeros((1, len(feature_names)))
    pred = model.predict(X_dummy)
    prob = model.predict_proba(X_dummy)

    assert pred[0] in [0, 1], "Prediction must be 0 or 1"
    assert 0 <= prob[0][1] <= 1, "Probability must be between 0 and 1"
    assert prob.shape == (1, 2), f"Expected shape (1,2), got {prob.shape}"
    print("PASS")


def test_output_files():
    """Test that pipeline generates all expected output files."""
    print("  TEST 6: Output Files...", end=" ")
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

    if not os.path.exists(output_dir):
        print("SKIP (run pipeline first)")
        return

    expected_files = [
        "model_metrics.json", "risk_segmentation.json",
        "confusion_matrices.png", "roc_curves.png",
        "model_comparison.png", "feature_importance.png",
        "risk_distribution.png", "profit_curve.png",
    ]

    missing = [f for f in expected_files if not os.path.exists(os.path.join(output_dir, f))]
    assert len(missing) == 0, f"Missing files: {missing}"
    print("PASS")


def test_config_values():
    """Test configuration values are valid."""
    print("  TEST 7: Configuration...", end=" ")
    from src.config import RISK_THRESHOLDS, RANDOM_STATE, TEST_SIZE

    assert 0 < RISK_THRESHOLDS["LOW"] < RISK_THRESHOLDS["MEDIUM"], "Thresholds must increase"
    assert RISK_THRESHOLDS["MEDIUM"] < RISK_THRESHOLDS["HIGH"], "Thresholds must increase"
    assert 0 < TEST_SIZE < 1, "Test size must be between 0 and 1"
    assert isinstance(RANDOM_STATE, int), "Random state must be integer"
    print("PASS")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  RUNNING UNIT TESTS")
    print("=" * 60 + "\n")

    tests = [
        test_config_values,
        test_data_generation,
        test_feature_engineering,
        test_preprocessing,
        test_risk_segmentation,
        test_model_predictions,
        test_output_files,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"FAIL - {e}")
            failed += 1

    print(f"\n  Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    if failed == 0:
        print("  ALL TESTS PASSED!")
    print()
