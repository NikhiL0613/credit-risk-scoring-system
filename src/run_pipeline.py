"""
Credit Risk Scoring System - Master Pipeline v2.0
==================================================
Runs the ENTIRE project end-to-end with a single command:
    python src/run_pipeline.py

Pipeline: Data → SQL → Features → Preprocessing → Tuning → Training
         → Evaluation → Risk Segmentation → Bias → Explainability → Dashboard
"""

import os
import sys
import time
import json
import webbrowser
import logging

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import OUTPUT_DIR, MODEL_DIR, DATA_DIR

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(PROJECT_ROOT, "pipeline.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_pipeline(skip_tuning: bool = False) -> dict:
    """
    Execute the full credit risk scoring pipeline.

    Args:
        skip_tuning: If True, skip hyperparameter tuning (faster, ~30s vs ~3min)

    Returns:
        dict: Pipeline summary with metrics and risk distribution
    """
    start_time = time.time()

    print("\n" + "=" * 60)
    print("  CREDIT RISK SCORING & DEFAULT PREDICTION SYSTEM")
    print("  Production Pipeline v2.0")
    print("=" * 60)
    logger.info("Pipeline started")

    # STEP 1: Generate Data
    print("\n\n  [STEP 1/10] Generating Dataset...")
    from src.data_generator import generate_credit_data, save_to_database
    df_raw = generate_credit_data(n_samples=50000)
    save_to_database(df_raw)
    logger.info(f"Data generated: {len(df_raw)} records")

    # STEP 2: SQL Queries
    print("\n\n  [STEP 2/10] Running SQL Queries...")
    from src.sql_runner import run_sql_queries
    run_sql_queries()

    # STEP 3: Feature Engineering
    print("\n\n  [STEP 3/10] Engineering Features...")
    from src.feature_engineering import engineer_features
    df_featured, engineered_feature_names = engineer_features(df_raw)

    # STEP 4: Preprocess Data
    print("\n\n  [STEP 4/10] Preprocessing Data...")
    from src.data_preprocessing import (
        explore_data, handle_missing_values, remove_outliers,
        encode_categories, prepare_features, scale_and_split
    )
    explore_data(df_featured)
    df_clean = handle_missing_values(df_featured)
    df_clean = remove_outliers(df_clean)
    df_encoded, encoders = encode_categories(df_clean)
    X, y, feature_names = prepare_features(df_encoded)
    X_train, X_test, y_train, y_test, scaler = scale_and_split(X, y)

    # STEP 5: Hyperparameter Tuning (optional)
    if not skip_tuning:
        print("\n\n  [STEP 5/10] Hyperparameter Tuning...")
        from src.hyperparameter_tuning import tune_models
        tuned_models, tuning_results = tune_models(X_train, y_train)
    else:
        print("\n\n  [STEP 5/10] Skipping Tuning (use skip_tuning=False to enable)")
        tuned_models = None

    # STEP 6: Train Models
    print("\n\n  [STEP 6/10] Training Models...")
    from src.model_training import train_models
    results, trained_models, best_model_name = train_models(
        X_train, y_train, X_test, y_test, feature_names
    )

    # STEP 7: Evaluate Models
    print("\n\n  [STEP 7/10] Evaluating Models...")
    from src.model_evaluation import evaluate_models
    all_metrics = evaluate_models(results, y_test, feature_names)

    # STEP 8: Risk Segmentation
    print("\n\n  [STEP 8/10] Segmenting Risk Tiers...")
    from src.risk_segmentation import segment_risk
    best_probs = results[best_model_name]["y_prob"]
    df_risk, risk_summary = segment_risk(best_probs, y_test)

    # STEP 9: Bias Analysis
    print("\n\n  [STEP 9/10] Running Bias Analysis...")
    from src.bias_analysis import run_bias_analysis
    bias_results = run_bias_analysis(df_raw, best_probs, y_test)

    # STEP 10: Model Explainability
    print("\n\n  [STEP 10/10] Generating Model Explanations...")
    from src.model_explainability import explain_model
    best_model = results[best_model_name]["model"]
    explanation = explain_model(best_model, X_test, feature_names, best_model_name)

    # FINAL SUMMARY
    elapsed = time.time() - start_time

    print("\n\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"\n  Total runtime: {elapsed:.1f} seconds")
    print(f"\n  Best model: {best_model_name}")
    print(f"  ROC-AUC: {all_metrics[best_model_name]['roc_auc']:.4f}")
    print(f"  Accuracy: {all_metrics[best_model_name]['accuracy']:.4f}")
    print(f"  Precision: {all_metrics[best_model_name]['precision']:.4f}")
    print(f"  Recall: {all_metrics[best_model_name]['recall']:.4f}")

    print(f"\n  Risk Distribution:")
    for tier in ["LOW", "MEDIUM", "HIGH"]:
        if tier in risk_summary:
            print(f"    {tier}: {risk_summary[tier]['count']:,} ({risk_summary[tier]['percentage']:.1f}%)")

    print(f"\n  Top 3 Predictive Features:")
    for feat in explanation["top_features"][:3]:
        print(f"    {feat['feature']}: {feat['importance']:.4f}")

    print(f"\n  Output files saved to: outputs/")
    print(f"  Models saved to: models/")

    # Save summary
    summary = {
        "pipeline_version": "2.0.0",
        "total_runtime_seconds": round(elapsed, 1),
        "dataset_size": len(df_raw),
        "features_total": len(feature_names),
        "features_engineered": len(engineered_feature_names),
        "best_model": best_model_name,
        "metrics": all_metrics[best_model_name],
        "risk_distribution": risk_summary,
        "top_features": explanation["top_features"][:5],
        "hyperparameter_tuning": not skip_tuning,
    }
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "pipeline_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Pipeline completed in {elapsed:.1f}s | Best: {best_model_name} | AUC: {all_metrics[best_model_name]['roc_auc']:.4f}")

    # Auto-open dashboard in browser
    dashboard_path = os.path.join(PROJECT_ROOT, "dashboard", "index.html")
    if os.path.exists(dashboard_path):
        webbrowser.open("file:///" + dashboard_path.replace("\\", "/"))
        print(f"\n  Dashboard opened in browser!")
    else:
        print(f"\n  Dashboard not found at: {dashboard_path}")

    print(f"  To start the API: python api/app.py")

    return summary


if __name__ == "__main__":
    # Set skip_tuning=False for full FAANG-level run (takes ~3 minutes)
    # Set skip_tuning=True for quick run (takes ~30 seconds)
    run_pipeline(skip_tuning=False)