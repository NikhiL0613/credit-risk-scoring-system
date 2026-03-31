"""
Credit Risk Scoring System - Risk Segmentation
===============================================
Converts model probabilities into business decisions:
LOW risk (auto-approve), MEDIUM (review), HIGH (deny).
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
from src.config import OUTPUT_DIR, RISK_THRESHOLDS


def segment_risk(y_prob, y_test=None):
    """Assign risk tiers based on predicted default probability."""
    print(f"\n{'='*60}")
    print(f"  RISK SEGMENTATION")
    print(f"{'='*60}")

    conditions = [
        y_prob < RISK_THRESHOLDS["LOW"],
        y_prob < RISK_THRESHOLDS["MEDIUM"],
        y_prob >= RISK_THRESHOLDS["MEDIUM"],
    ]
    choices = ["LOW", "MEDIUM", "HIGH"]
    risk_tiers = np.select(conditions, choices, default="HIGH")

    df_risk = pd.DataFrame({
        "default_probability": y_prob,
        "risk_tier": risk_tiers,
    })
    if y_test is not None:
        df_risk["actual_default"] = y_test.values

    summary = {}
    print(f"\n  Risk Tier Distribution:")
    print(f"  {'Tier':<10} {'Count':>8} {'Pct':>8} {'Avg Prob':>10}", end="")
    if y_test is not None:
        print(f" {'Actual Default Rate':>20}")
    else:
        print()

    for tier in ["LOW", "MEDIUM", "HIGH"]:
        mask = risk_tiers == tier
        count = mask.sum()
        pct = count / len(risk_tiers) * 100
        avg_prob = y_prob[mask].mean() if count > 0 else 0

        tier_data = {
            "count": int(count),
            "percentage": round(pct, 1),
            "avg_default_probability": round(float(avg_prob), 4),
        }

        line = f"  {tier:<10} {count:>8,} {pct:>7.1f}% {avg_prob:>10.3f}"
        if y_test is not None and count > 0:
            actual_rate = y_test.values[mask].mean()
            tier_data["actual_default_rate"] = round(float(actual_rate), 4)
            line += f" {actual_rate:>19.1%}"

        print(line)
        summary[tier] = tier_data

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    segmentation_results = {
        "thresholds": {k: float(v) for k, v in RISK_THRESHOLDS.items()},
        "distribution": summary,
        "total_applicants": int(len(y_prob)),
    }

    with open(os.path.join(OUTPUT_DIR, "risk_segmentation.json"), "w") as f:
        json.dump(segmentation_results, f, indent=2)

    # Plot donut chart
    labels = list(summary.keys())
    sizes = [summary[k]["count"] for k in labels]
    colors = ["#10B981", "#F59E0B", "#EF4444"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%",
           startangle=90, pctdistance=0.75,
           textprops={"fontsize": 12, "fontweight": "bold"})
    centre_circle = plt.Circle((0, 0), 0.50, fc="white")
    ax.add_artist(centre_circle)
    ax.set_title("Risk Tier Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "risk_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Results saved to {OUTPUT_DIR}/risk_segmentation.json")
    return df_risk, summary