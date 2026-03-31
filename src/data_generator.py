"""
Credit Risk Scoring System - Data Generator
============================================
Generates 50,000 realistic loan applications with correlations,
missing values, and outliers - just like real bank data.
"""

import pandas as pd
import numpy as np
import sqlite3
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATA_DIR, DATABASE_PATH

np.random.seed(42)


def generate_credit_data(n_samples=50000):
    """Generate realistic credit risk dataset with 50K loan applications."""
    print(f"\n{'='*60}")
    print(f"  GENERATING CREDIT RISK DATASET ({n_samples:,} applications)")
    print(f"{'='*60}")

    # --- Applicant Demographics ---
    age = np.random.normal(38, 12, n_samples).clip(21, 75).astype(int)
    gender = np.random.choice(["Male", "Female", "Other"], n_samples, p=[0.52, 0.46, 0.02])

    # Employment length correlates with age
    emp_length = ((age - 21) * np.random.uniform(0.1, 0.6, n_samples)).clip(0, 40).astype(int)
    emp_length_str = [f"{x} years" if x > 1 else "< 1 year" for x in emp_length]

    # Income correlates with age and employment
    base_income = 25000 + age * 800 + emp_length * 1500
    annual_inc = (base_income * np.random.lognormal(0, 0.5, n_samples)).clip(8000, 500000).round(0)

    # --- Loan Characteristics ---
    loan_amnt = np.random.lognormal(9.5, 0.7, n_samples).clip(1000, 40000).round(-2)
    term = np.random.choice([" 36 months", " 60 months"], n_samples, p=[0.72, 0.28])

    # Grade distribution (A=best, G=worst)
    grade = np.random.choice(
        ["A", "B", "C", "D", "E", "F", "G"], n_samples,
        p=[0.18, 0.28, 0.22, 0.15, 0.10, 0.05, 0.02]
    )

    # Interest rate depends on grade
    grade_rates = {"A": 7.0, "B": 10.5, "C": 14.0, "D": 18.0, "E": 22.0, "F": 25.0, "G": 27.0}
    int_rate = np.array([grade_rates[g] + np.random.normal(0, 1.5) for g in grade]).clip(5, 31).round(2)

    # Monthly installment calculation
    monthly_rate = int_rate / 100 / 12
    term_months = np.array([36 if t.strip() == "36 months" else 60 for t in term])
    installment = (loan_amnt * monthly_rate / (1 - (1 + monthly_rate) ** (-term_months))).round(2)

    # --- Credit History ---
    grade_dti = {"A": -5, "B": -2, "C": 0, "D": 3, "E": 6, "F": 9, "G": 12}
    dti = np.array([np.random.normal(18 + grade_dti[g], 8) for g in grade]).clip(0, 60).round(2)

    open_acc = np.random.poisson(11, n_samples).clip(1, 50)
    total_acc = (open_acc + np.random.poisson(15, n_samples)).clip(2, 90)
    revol_bal = (annual_inc * np.random.uniform(0.02, 0.6, n_samples)).round(0)
    revol_util = (np.random.beta(2, 3, n_samples) * 100).clip(0, 120).round(1)
    pub_rec = np.random.choice([0, 1, 2, 3], n_samples, p=[0.80, 0.12, 0.05, 0.03])
    delinq_2yrs = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.70, 0.15, 0.08, 0.04, 0.03])
    inq_last_6mths = np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.35, 0.25, 0.18, 0.12, 0.06, 0.04])

    home_ownership = np.random.choice(
        ["RENT", "MORTGAGE", "OWN", "OTHER"], n_samples, p=[0.40, 0.42, 0.15, 0.03]
    )
    verification_status = np.random.choice(
        ["Verified", "Source Verified", "Not Verified"], n_samples, p=[0.35, 0.30, 0.35]
    )
    purpose = np.random.choice(
        ["debt_consolidation", "credit_card", "home_improvement",
         "major_purchase", "small_business", "car", "medical",
         "moving", "vacation", "wedding", "other"],
        n_samples,
        p=[0.40, 0.18, 0.10, 0.07, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02]
    )
    earliest_cr_line_months = (age * 12 * np.random.uniform(0.1, 0.5, n_samples)).clip(6, 600).astype(int)

    # --- TARGET: Loan Default ---
    default_score = (
        -2.5
        + 0.08 * int_rate
        + 0.03 * dti
        - 0.000008 * annual_inc
        + 0.15 * delinq_2yrs
        + 0.20 * pub_rec
        + 0.05 * inq_last_6mths
        + 0.005 * revol_util
        - 0.01 * emp_length
        + np.where(np.array(term) == " 60 months", 0.3, 0)
        + np.where(np.array(home_ownership) == "RENT", 0.15, 0)
        + np.random.normal(0, 0.5, n_samples)
    )
    default_prob = 1 / (1 + np.exp(-default_score))
    loan_status = (np.random.random(n_samples) < default_prob).astype(int)

    # --- Build DataFrame ---
    df = pd.DataFrame({
        "loan_id": [f"LN{str(i).zfill(7)}" for i in range(1, n_samples + 1)],
        "age": age,
        "gender": gender,
        "emp_length": emp_length_str,
        "emp_length_num": emp_length.astype(float),
        "annual_inc": annual_inc,
        "loan_amnt": loan_amnt,
        "term": term,
        "int_rate": int_rate,
        "installment": installment,
        "grade": grade,
        "dti": dti,
        "open_acc": open_acc,
        "total_acc": total_acc,
        "revol_bal": revol_bal,
        "revol_util": revol_util,
        "pub_rec": pub_rec,
        "delinq_2yrs": delinq_2yrs,
        "inq_last_6mths": inq_last_6mths,
        "home_ownership": home_ownership,
        "verification_status": verification_status,
        "purpose": purpose,
        "earliest_cr_line_months": earliest_cr_line_months.astype(float),
        "loan_status": loan_status
    })

    # --- Add Realistic Messiness (missing values) ---
    for col, pct in {"emp_length": 0.06, "emp_length_num": 0.06, "annual_inc": 0.01,
                      "dti": 0.03, "revol_util": 0.05, "earliest_cr_line_months": 0.02}.items():
        mask = np.random.random(n_samples) < pct
        df.loc[mask, col] = np.nan

    # A few income outliers
    outlier_mask = np.random.random(n_samples) < 0.005
    df.loc[outlier_mask, "annual_inc"] = df.loc[outlier_mask, "annual_inc"] * np.random.uniform(3, 8, outlier_mask.sum())

    print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"  Default rate: {loan_status.mean():.1%}")
    print(f"  Missing values added to {len([c for c in df.columns if df[c].isna().any()])} columns")

    return df


def save_to_database(df):
    """Save data to CSV and SQLite database with multiple tables."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # Save CSV
    csv_path = os.path.join(DATA_DIR, "credit_risk_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved CSV: {csv_path}")

    # Save to SQLite
    conn = sqlite3.connect(DATABASE_PATH)

    # Table 1: Loan Applications
    df.to_sql("loan_applications", conn, if_exists="replace", index=False)
    print(f"  Saved loan_applications table: {len(df):,} records")

    # Table 2: Payment History
    payment_records = []
    for _, row in df.sample(min(10000, len(df)), random_state=42).iterrows():
        n_payments = np.random.randint(1, 37)
        for month in range(1, n_payments + 1):
            payment_records.append({
                "loan_id": row["loan_id"],
                "payment_month": month,
                "payment_amount": round(float(row["installment"]) + np.random.normal(0, 10), 2),
                "payment_status": np.random.choice(
                    ["On Time", "Late 15-30", "Late 31-60", "Late 60+", "Missed"],
                    p=[0.85, 0.07, 0.04, 0.02, 0.02]
                )
            })
    payments_df = pd.DataFrame(payment_records)
    payments_df.to_sql("payment_history", conn, if_exists="replace", index=False)
    print(f"  Saved payment_history table: {len(payments_df):,} records")

    # Table 3: Credit Bureau Data
    bureau = df[["loan_id"]].copy()
    bureau["credit_score"] = np.random.normal(680, 80, len(df)).clip(300, 850).astype(int)
    bureau["total_debt"] = (df["annual_inc"].fillna(50000) * np.random.uniform(0.1, 0.8, len(df))).round(0)
    bureau["num_credit_lines"] = np.random.poisson(8, len(df)).clip(1, 30)
    bureau["bankruptcies"] = np.random.choice([0, 1, 2], len(df), p=[0.92, 0.06, 0.02])
    bureau.to_sql("credit_bureau", conn, if_exists="replace", index=False)
    print(f"  Saved credit_bureau table: {len(bureau):,} records")

    conn.close()
    print(f"  Database saved: {DATABASE_PATH}")


if __name__ == "__main__":
    df = generate_credit_data()
    save_to_database(df)
    print(f"\n  DONE! Data generation complete.")