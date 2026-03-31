"""
Credit Risk Scoring System - Model Evaluation
==============================================
Generates all evaluation metrics, comparison charts,
confusion matrices, ROC curves, and feature importance.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve, average_precision_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import OUTPUT_DIR


def evaluate_models(results, y_test, feature_names):
    """Evaluate all models and generate charts."""
    print(f"\n{'='*60}")
    print(f"  MODEL EVALUATION")
    print(f"{'='*60}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_metrics = {}

    for name, res in results.items():
        y_pred = res["y_pred"]
        y_prob = res["y_prob"]

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
            "avg_precision": round(average_precision_score(y_test, y_prob), 4),
            "cv_auc": res["cv_auc_mean"],
            "train_time_seconds": res["train_time"],
        }
        all_metrics[name] = metrics

        print(f"\n  {name}:")
        print(f"    Accuracy:  {metrics['accuracy']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall:    {metrics['recall']:.4f}")
        print(f"    F1 Score:  {metrics['f1_score']:.4f}")
        print(f"    ROC-AUC:   {metrics['roc_auc']:.4f}")

    with open(os.path.join(OUTPUT_DIR, "model_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Generate all charts
    _plot_confusion_matrices(results, y_test)
    _plot_roc_curves(results, y_test)
    _plot_precision_recall_curves(results, y_test)
    _plot_model_comparison(all_metrics)
    _plot_feature_importance(results, feature_names)
    _plot_score_distributions(results)
    _plot_profit_curve(results, y_test)

    print(f"\n  All charts saved to {OUTPUT_DIR}/")
    return all_metrics


def _plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Paid", "Default"], yticklabels=["Paid", "Default"])
        ax.set_title(f"{name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_roc_curves(results, y_test):
    plt.figure(figsize=(8, 6))

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        auc = roc_auc_score(y_test, res["y_prob"])
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.500)")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curves - Model Comparison", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_precision_recall_curves(results, y_test):
    plt.figure(figsize=(8, 6))

    for name, res in results.items():
        precision, recall, _ = precision_recall_curve(y_test, res["y_prob"])
        ap = average_precision_score(y_test, res["y_prob"])
        plt.plot(recall, precision, linewidth=2, label=f"{name} (AP={ap:.3f})")

    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curves", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "precision_recall_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_model_comparison(all_metrics):
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    model_names = list(all_metrics.keys())

    x = np.arange(len(metrics_to_plot))
    width = 0.25
    colors = ["#3B82F6", "#10B981", "#F59E0B"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(model_names):
        values = [all_metrics[name][m] for m in metrics_to_plot]
        ax.bar(x + i * width, values, width, label=name, color=colors[i % 3])

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison - All Metrics", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics_to_plot])
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_feature_importance(results, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, model_name in zip(axes, ["Random Forest", "XGBoost"]):
        if model_name in results:
            model = results[model_name]["model"]
            importance = model.feature_importances_
            indices = np.argsort(importance)[-15:]

            ax.barh(range(len(indices)), importance[indices], color="#3B82F6")
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
            ax.set_title(f"{model_name} - Top 15 Features", fontsize=12, fontweight="bold")
            ax.set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_score_distributions(results):
    best_name = max(results, key=lambda k: results[k].get("cv_auc_mean", 0))
    y_prob = results[best_name]["y_prob"]

    plt.figure(figsize=(8, 5))
    plt.hist(y_prob, bins=50, alpha=0.7, color="#3B82F6", edgecolor="white")
    plt.xlabel("Predicted Default Probability", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title(f"Score Distribution ({best_name})", fontsize=14, fontweight="bold")
    plt.axvline(x=0.3, color="green", linestyle="--", label="Low/Medium threshold")
    plt.axvline(x=0.6, color="red", linestyle="--", label="Medium/High threshold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "score_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_profit_curve(results, y_test):
    best_name = max(results, key=lambda k: results[k].get("cv_auc_mean", 0))
    y_prob = results[best_name]["y_prob"]

    avg_profit_per_loan = 2500
    avg_loss_per_default = 12000

    thresholds = np.arange(0.05, 0.95, 0.01)
    profits = []

    for t in thresholds:
        predicted_good = y_prob < t
        true_good_approved = ((y_test.values == 0) & predicted_good).sum()
        true_bad_approved = ((y_test.values == 1) & predicted_good).sum()
        total_profit = (true_good_approved * avg_profit_per_loan -
                        true_bad_approved * avg_loss_per_default)
        profits.append(total_profit)

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, np.array(profits) / 1e6, linewidth=2, color="#10B981")
    optimal_idx = np.argmax(profits)
    plt.axvline(x=thresholds[optimal_idx], color="red", linestyle="--",
                label=f"Optimal threshold: {thresholds[optimal_idx]:.2f}")
    plt.xlabel("Rejection Threshold", fontsize=12)
    plt.ylabel("Total Profit ($ millions)", fontsize=12)
    plt.title("Profit Curve - Business Impact Analysis", fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "profit_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()

    profit_analysis = {
        "optimal_threshold": round(float(thresholds[optimal_idx]), 2),
        "max_profit": round(float(max(profits)), 0),
    }
    with open(os.path.join(OUTPUT_DIR, "profit_analysis.json"), "w") as f:
        json.dump(profit_analysis, f, indent=2)