"""
Credit Risk Scoring System - Configuration
==========================================
All project settings in one place.
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
SQL_DIR = os.path.join(PROJECT_ROOT, "sql")

# Database
DATABASE_PATH = os.path.join(DATA_DIR, "credit_risk.db")

# Model settings
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Risk thresholds
RISK_THRESHOLDS = {"LOW": 0.30, "MEDIUM": 0.60, "HIGH": 1.0}

# Features
NUMERICAL_FEATURES = [
    "loan_amnt", "int_rate", "annual_inc", "dti",
    "open_acc", "revol_bal", "revol_util", "total_acc",
    "installment", "emp_length_num"
]

CATEGORICAL_FEATURES = [
    "term", "grade", "home_ownership", "verification_status", "purpose"
]

TARGET = "loan_status"