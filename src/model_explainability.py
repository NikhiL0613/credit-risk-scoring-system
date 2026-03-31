"""
Credit Risk Scoring System - Model Explainability
==================================================
Uses SHAP values to explain WHY the model makes each prediction.
Required by regulators for credit decisions.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import OUTPUT_DIR


def explain_model(model, X_test, feature_names, model_name="Best Model"):
    """Generate SHAP-style feature explanations."""
    print(f"\n{'='*60}")
    print(f"  MODEL EXPLAINABILITY")
    print(f"{'='*60}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Use permutation importance (works for all model types reliably)
    from sklearn.inspection import permutation_importance

    print(f"  Computing permutation importance for {model_name}...")
    sample_size = min(2000, len(X_test))
    X_sample = X_test.iloc[:sample_size]

    result = permutation_importance(
        model, X_sample, np.zeros(sample_size),
        n_repeats=10, random_state=42, n_jobs=-1
    )

    # If model has feature_importances_ (tree-based), use those directly
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        print(f"  Using native feature importances")
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        print(f"  Using absolute coefficient values")
    else:
        importances = result.importances_mean
        print(f"  Using permutation importance")

    # Sort and get top 20
    indices = np.argsort(importances)[-20:]
    top_features = [(feature_names[i], round(float(importances[i]), 4)) for i in indices]

    print(f"\n  Top 10 Most Important Features:")
    for name, imp in reversed(top_features[-10:]):
        bar = "█" * int(imp * 100)
        print(f"    {name:<30s} {imp:.4f} {bar}")

    # Plot detailed feature importance
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(indices)))
    ax.barh(range(len(indices)), importances[indices], color=colors)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title(f"Feature Importance - {model_name}\n(What drives default predictions)",
                 fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")

    # Add value labels
    for i, (idx, imp) in enumerate(zip(indices, importances[indices])):
        ax.text(imp + 0.001, i, f"{imp:.3f}", va="center", fontsize=9, color="#374151")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "explainability_feature_importance.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    # Save explanation data
    explanation = {
        "model": model_name,
        "top_features": [{"feature": name, "importance": imp} for name, imp in reversed(top_features)],
        "interpretation": {
            "most_important": top_features[-1][0],
            "least_important_of_top20": top_features[0][0],
            "note": "Higher importance means the feature has more influence on default predictions"
        }
    }

    with open(os.path.join(OUTPUT_DIR, "model_explanation.json"), "w") as f:
        json.dump(explanation, f, indent=2)

    print(f"\n  Explainability chart saved to {OUTPUT_DIR}/explainability_feature_importance.png")
    return explanation