"""
Credit Risk Scoring System - Model Training
============================================
Trains 3 models: Logistic Regression, Random Forest, XGBoost.
Uses SMOTE to handle class imbalance.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import cross_val_score
import joblib
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE


def balance_data(X_train, y_train):
    """Apply SMOTE to balance the training data."""
    print(f"\n  --- Balancing Data with SMOTE ---")
    print(f"  Before SMOTE: {y_train.value_counts().to_dict()}")

    smote = SMOTE(random_state=RANDOM_STATE)
    X_balanced, y_balanced = smote.fit_resample(X_train, y_train)

    print(f"  After SMOTE:  { {0: int((y_balanced==0).sum()), 1: int((y_balanced==1).sum())} }")
    return X_balanced, y_balanced


def train_models(X_train, y_train, X_test, y_test, feature_names):
    """Train all 3 models and return results."""
    print(f"\n{'='*60}")
    print(f"  MODEL TRAINING")
    print(f"{'='*60}")

    X_balanced, y_balanced = balance_data(X_train, y_train)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=10,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, eval_metric="logloss"
        ),
    }

    results = {}
    trained_models = {}
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for name, model in models.items():
        print(f"\n  Training: {name}...")
        start = time.time()

        model.fit(X_balanced, y_balanced)
        train_time = time.time() - start

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "train_time": round(train_time, 2),
            "cv_auc_mean": round(cv_scores.mean(), 4),
            "cv_auc_std": round(cv_scores.std(), 4),
        }

        trained_models[name] = model

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODEL_DIR, f"{safe_name}.pkl"))

        print(f"    Time: {train_time:.1f}s | CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    best_name = max(results, key=lambda k: results[k]["cv_auc_mean"])
    best_model = results[best_name]["model"]
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    print(f"\n  Best model: {best_name} (AUC: {results[best_name]['cv_auc_mean']:.4f})")

    with open(os.path.join(MODEL_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f)

    return results, trained_models, best_name
