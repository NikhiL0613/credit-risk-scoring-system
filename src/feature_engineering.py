"""
Credit Risk Scoring System - Feature Engineering
=================================================
Creates 12 powerful predictive features from raw data.
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import OUTPUT_DIR


def engineer_features(df):
    """Create new features from existing data."""
    df = df.copy()

    print(f"\n  --- Feature Engineering ---")
    initial_cols = len(df.columns)

    # 1. Debt-to-Income Ratio
    df["debt_to_income_ratio"] = (df["loan_amnt"] / df["annual_inc"].clip(lower=1)).round(4)

    # 2. Monthly payment burden
    df["monthly_burden"] = (df["installment"] / (df["annual_inc"].clip(lower=1) / 12) * 100).round(2)

    # 3. Credit utilization level (binned)
    df["credit_util_level"] = pd.cut(
        df["revol_util"].fillna(0),
        bins=[-1, 20, 40, 60, 80, 200],
        labels=[0, 1, 2, 3, 4]
    ).astype(float)

    # 4. Income-loan interaction
    df["income_loan_interaction"] = (np.log1p(df["annual_inc"]) * np.log1p(df["loan_amnt"])).round(4)

    # 5. Delinquency flag
    df["delinquency_flag"] = (df["delinq_2yrs"] > 0).astype(int)

    # 6. Credit history in years
    df["credit_history_years"] = (df["earliest_cr_line_months"] / 12).round(1)

    # 7. Inquiries rate
    df["inquiries_rate"] = (df["inq_last_6mths"] / df["open_acc"].clip(lower=1)).round(4)

    # 8. Account utilization ratio
    df["account_utilization"] = (df["open_acc"] / df["total_acc"].clip(lower=1)).round(4)

    # 9. Grade numeric
    grade_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
    if "grade" in df.columns:
        df["grade_numeric"] = df["grade"].map(grade_map).fillna(4)

    # 10. Risk composite score
    df["risk_composite"] = (
        0.3 * df["int_rate"] / 30 +
        0.2 * df["dti"].fillna(0) / 60 +
        0.15 * df["delinq_2yrs"] / 4 +
        0.15 * df["revol_util"].fillna(0) / 120 +
        0.1 * df["inq_last_6mths"] / 5 +
        0.1 * (1 - df["emp_length_num"].fillna(0) / 40)
    ).round(4)

    # 11. Loan amount per year of employment
    df["loan_per_emp_year"] = (
        df["loan_amnt"] / df["emp_length_num"].clip(lower=0.5)
    ).round(2)

    # 12. Public record flag
    df["pub_rec_flag"] = (df["pub_rec"] > 0).astype(int)

    new_cols = len(df.columns) - initial_cols
    print(f"  Created {new_cols} new features")
    print(f"  New shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    engineered = [
        "debt_to_income_ratio", "monthly_burden", "credit_util_level",
        "income_loan_interaction", "delinquency_flag", "credit_history_years",
        "inquiries_rate", "account_utilization", "grade_numeric",
        "risk_composite", "loan_per_emp_year", "pub_rec_flag"
    ]
    print(f"  Engineered features: {', '.join(engineered)}")

    return df, engineered


if __name__ == "__main__":
    from src.data_generator import generate_credit_data
    df = generate_credit_data(1000)
    df, features = engineer_features(df)
    print(df[features].head())