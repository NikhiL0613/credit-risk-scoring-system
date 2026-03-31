"""
Credit Risk Scoring System - Hyperparameter Tuning
===================================================
Uses GridSearchCV / RandomizedSearchCV to find optimal
model parameters. This is what separates junior from senior ML work.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE


def tune_models(X_train, y_train):
    """Run hyperparameter tuning for all 3 models."""
    print(f"\n{'='*60}")
    print(f"  HYPERPARAMETER TUNING")
    print(f"{'='*60}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tuning_results = {}

    # --- Logistic Regression ---
    print(f"\n  Tuning Logistic Regression...")
    start = time.time()
    lr_params = {
        "C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear", "saga"],
        "class_weight": ["balanced", None],
    }
    lr_search = RandomizedSearchCV(
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        lr_params, n_iter=15, cv=3, scoring="roc_auc",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    lr_search.fit(X_train, y_train)
    lr_time = time.time() - start
    tuning_results["Logistic Regression"] = {
        "best_params": lr_search.best_params_,
        "best_auc": round(lr_search.best_score_, 4),
        "time": round(lr_time, 1),
    }
    print(f"    Best AUC: {lr_search.best_score_:.4f} ({lr_time:.1f}s)")
    print(f"    Best params: {lr_search.best_params_}")

    # --- Random Forest ---
    print(f"\n  Tuning Random Forest...")
    start = time.time()
    rf_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [5, 10, 20],
        "max_features": ["sqrt", "log2"],
    }
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        rf_params, n_iter=15, cv=3, scoring="roc_auc",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf_search.fit(X_train, y_train)
    rf_time = time.time() - start
    tuning_results["Random Forest"] = {
        "best_params": rf_search.best_params_,
        "best_auc": round(rf_search.best_score_, 4),
        "time": round(rf_time, 1),
    }
    print(f"    Best AUC: {rf_search.best_score_:.4f} ({rf_time:.1f}s)")
    print(f"    Best params: {rf_search.best_params_}")

    # --- XGBoost ---
    print(f"\n  Tuning XGBoost...")
    start = time.time()
    xgb_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss"),
        xgb_params, n_iter=15, cv=3, scoring="roc_auc",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_search.fit(X_train, y_train)
    xgb_time = time.time() - start
    tuning_results["XGBoost"] = {
        "best_params": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in xgb_search.best_params_.items()},
        "best_auc": round(xgb_search.best_score_, 4),
        "time": round(xgb_time, 1),
    }
    print(f"    Best AUC: {xgb_search.best_score_:.4f} ({xgb_time:.1f}s)")
    print(f"    Best params: {xgb_search.best_params_}")

    # Save results
    with open(os.path.join(OUTPUT_DIR, "tuning_results.json"), "w") as f:
        json.dump(tuning_results, f, indent=2, default=str)

    # Return best estimators
    best_models = {
        "Logistic Regression": lr_search.best_estimator_,
        "Random Forest": rf_search.best_estimator_,
        "XGBoost": xgb_search.best_estimator_,
    }

    best_name = max(tuning_results, key=lambda k: tuning_results[k]["best_auc"])
    print(f"\n  Best overall: {best_name} (AUC: {tuning_results[best_name]['best_auc']:.4f})")

    return best_models, tuning_results