"""
Credit Risk Scoring System - Data Preprocessing
================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (DATA_DIR, OUTPUT_DIR, NUMERICAL_FEATURES,
                         CATEGORICAL_FEATURES, TARGET, RANDOM_STATE, TEST_SIZE)


def load_data():
    path = os.path.join(DATA_DIR, "credit_risk_data.csv")
    df = pd.read_csv(path)
    print(f"\n{'='*60}")
    print(f"  DATA PREPROCESSING")
    print(f"{'='*60}")
    print(f"  Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def explore_data(df):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n  --- Data Exploration ---")
    print(f"  Target distribution:")
    print(f"    Paid (0):     {(df[TARGET]==0).sum():,} ({(df[TARGET]==0).mean():.1%})")
    print(f"    Default (1):  {(df[TARGET]==1).sum():,} ({(df[TARGET]==1).mean():.1%})")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"\n  Missing values:")
        for col, count in missing.items():
            print(f"    {col}: {count:,} ({count/len(df):.1%})")
    stats = {
        "total_records": int(len(df)),
        "default_rate": round(float(df[TARGET].mean()), 4),
        "defaults": int((df[TARGET] == 1).sum()),
        "non_defaults": int((df[TARGET] == 0).sum()),
    }
    with open(os.path.join(OUTPUT_DIR, "data_exploration_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def handle_missing_values(df):
    df = df.copy()
    for col in NUMERICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    if "earliest_cr_line_months" in df.columns:
        df["earliest_cr_line_months"] = df["earliest_cr_line_months"].fillna(df["earliest_cr_line_months"].median())
    # Fill ALL remaining numeric NaN values
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    print(f"  Missing values handled (filled with median/mode)")
    return df


def remove_outliers(df):
    df = df.copy()
    capped = 0
    for col in ["annual_inc", "loan_amnt", "revol_bal"]:
        if col in df.columns:
            Q1 = df[col].quantile(0.01)
            Q99 = df[col].quantile(0.99)
            before = len(df[(df[col] < Q1) | (df[col] > Q99)])
            df[col] = df[col].clip(Q1, Q99)
            capped += before
    print(f"  Outliers capped: {capped} extreme values clipped")
    return df


def encode_categories(df):
    df = df.copy()
    encoders = {}
    le = LabelEncoder()
    df["grade_encoded"] = le.fit_transform(df["grade"])
    encoders["grade"] = le
    if "term" in df.columns:
        df["term_months"] = df["term"].str.strip().str.replace(" months", "").astype(int)
    nominal = ["home_ownership", "verification_status", "purpose"]
    df = pd.get_dummies(df, columns=nominal, drop_first=True, dtype=int)
    print(f"  Categories encoded")
    print(f"  New shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df, encoders


def prepare_features(df):
    feature_cols = [
        "loan_amnt", "int_rate", "annual_inc", "dti", "open_acc",
        "revol_bal", "revol_util", "total_acc", "installment",
        "emp_length_num", "pub_rec", "delinq_2yrs", "inq_last_6mths",
        "earliest_cr_line_months", "grade_encoded", "term_months"
    ]
    ohe_cols = [c for c in df.columns if any(
        c.startswith(p) for p in ["home_ownership_", "verification_status_", "purpose_"]
    )]
    feature_cols.extend(ohe_cols)
    engineered = [
        "debt_to_income_ratio", "monthly_burden", "credit_util_level",
        "income_loan_interaction", "delinquency_flag", "credit_history_years",
        "inquiries_rate", "account_utilization", "grade_numeric",
        "risk_composite", "loan_per_emp_year", "pub_rec_flag"
    ]
    for col in engineered:
        if col in df.columns:
            feature_cols.append(col)
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols].copy()
    X = X.fillna(0)
    y = df[TARGET].copy()
    print(f"  Final feature set: {X.shape[1]} features")
    return X, y, feature_cols


def scale_and_split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    print(f"  Train set: {X_train_scaled.shape[0]:,} samples")
    print(f"  Test set:  {X_test_scaled.shape[0]:,} samples")
    print(f"  Train default rate: {y_train.mean():.1%}")
    print(f"  Test default rate:  {y_test.mean():.1%}")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
