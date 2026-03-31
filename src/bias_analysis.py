"""
Credit Risk Scoring System - Bias & Fairness Analysis
=====================================================
Checks model fairness across demographic groups.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import OUTPUT_DIR


def run_bias_analysis(df_original, y_prob, y_test):
    """Analyze model predictions for demographic bias."""
    print(f"\n{'='*60}")
    print(f"  BIAS & FAIRNESS ANALYSIS")
    print(f"{'='*60}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    test_indices = y_test.index
    demographics = df_original.loc[test_indices].copy()
    demographics["default_probability"] = y_prob
    demographics["predicted_default"] = (y_prob >= 0.5).astype(int)
    demographics["actual_default"] = y_test.values

    results = {}

    # By Gender
    results["gender"] = _analyze_group(demographics, "gender")

    # By Age
    demographics["age_group"] = pd.cut(
        demographics["age"], bins=[20, 30, 40, 50, 60, 80],
        labels=["21-30", "31-40", "41-50", "51-60", "61+"]
    )
    results["age_group"] = _analyze_group(demographics, "age_group")

    # By Home Ownership
    results["home_ownership"] = _analyze_group(demographics, "home_ownership")

    # Disparate Impact
    print(f"\n  --- Disparate Impact Analysis ---")
    for group_name, group_data in results.items():
        if len(group_data) < 2:
            continue
        approval_rates = {k: v["approval_rate"] for k, v in group_data.items()}
        max_approval = max(approval_rates.values())
        for subgroup, rate in approval_rates.items():
            ratio = rate / max_approval if max_approval > 0 else 0
            status = "PASS" if ratio >= 0.8 else "FAIL"
            print(f"    {group_name}/{subgroup}: ratio={ratio:.3f} [{status}]")

    # Save
    serializable = {}
    for gn, gd in results.items():
        serializable[gn] = {}
        for sg, m in gd.items():
            serializable[gn][str(sg)] = {
                k: round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)
                for k, v in m.items()
            }

    with open(os.path.join(OUTPUT_DIR, "bias_analysis.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    # Chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (gn, gd) in zip(axes, results.items()):
        groups = list(gd.keys())
        approval = [gd[g]["approval_rate"] * 100 for g in groups]
        actual = [gd[g]["actual_default_rate"] * 100 for g in groups]
        x = np.arange(len(groups))
        ax.bar(x - 0.175, approval, 0.35, label="Approval %", color="#3B82F6")
        ax.bar(x + 0.175, actual, 0.35, label="Default %", color="#EF4444")
        ax.set_title(f"By {gn.replace('_', ' ').title()}", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([str(g)[:10] for g in groups], rotation=45, ha="right", fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bias_analysis_charts.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Bias analysis saved to {OUTPUT_DIR}/bias_analysis.json")
    return results


def _analyze_group(df, group_col):
    group_results = {}
    print(f"\n  By {group_col}:")
    print(f"  {'Group':<15} {'Count':>7} {'Approval%':>10} {'Avg Prob':>10} {'Actual Default':>15}")

    for group_name, group_df in df.groupby(group_col):
        if len(group_df) < 50:
            continue
        approval_rate = 1 - group_df["predicted_default"].mean()
        avg_prob = group_df["default_probability"].mean()
        actual_default = group_df["actual_default"].mean()

        group_results[group_name] = {
            "count": len(group_df),
            "approval_rate": approval_rate,
            "avg_default_probability": avg_prob,
            "actual_default_rate": actual_default,
        }
        print(f"  {str(group_name):<15} {len(group_df):>7,} {approval_rate:>9.1%} "
              f"{avg_prob:>10.3f} {actual_default:>14.1%}")

    return group_results
