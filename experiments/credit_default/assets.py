"""Shared dataset, domain, and pretrained model loaders for Credit Default experiments and demo."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from formalguard import Domain

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_ORDER = ["decision_tree", "random_forest", "gradient_boosting", "xgboost"]
MODEL_LABELS = {
    "decision_tree": "DecisionTreeClassifier",
    "random_forest": "RandomForestClassifier",
    "gradient_boosting": "GradientBoostingClassifier",
    "xgboost": "XGBClassifier (XGBoost)",
}

PAID = 0
DEFAULT = 1

FEATURE_DESCRIPTIONS = {
    "LIMIT_BAL": "Credit limit (NT dollars)",
    "SEX": "Gender (1=male, 2=female)",
    "EDUCATION": "Education (1=grad school, 2=university, 3=high school, 4=others, 0/5/6=unknown)",
    "MARRIAGE": "Marital status (1=married, 2=single, 3=others, 0=unknown)",
    "AGE": "Age in years",
    "PAY_0": "Repayment status Sep (-2=no use, -1=paid duly, 0=revolving, 1..8=months delayed)",
    "PAY_2": "Repayment status Aug (-2..8)",
    "PAY_3": "Repayment status Jul (-2..8)",
    "PAY_4": "Repayment status Jun (-2..8)",
    "PAY_5": "Repayment status May (-2..8)",
    "PAY_6": "Repayment status Apr (-2..8)",
    "BILL_AMT1": "Bill statement Sep (NT dollars)",
    "BILL_AMT2": "Bill statement Aug (NT dollars)",
    "BILL_AMT3": "Bill statement Jul (NT dollars)",
    "BILL_AMT4": "Bill statement Jun (NT dollars)",
    "BILL_AMT5": "Bill statement May (NT dollars)",
    "BILL_AMT6": "Bill statement Apr (NT dollars)",
    "PAY_AMT1": "Previous payment Sep (NT dollars)",
    "PAY_AMT2": "Previous payment Aug (NT dollars)",
    "PAY_AMT3": "Previous payment Jul (NT dollars)",
    "PAY_AMT4": "Previous payment Jun (NT dollars)",
    "PAY_AMT5": "Previous payment May (NT dollars)",
    "PAY_AMT6": "Previous payment Apr (NT dollars)",
}


def build_credit_domain(X: pd.DataFrame) -> Domain:
    """Build an explicit FormalGuard Domain with feature notes for Credit Default."""
    overrides = {
        col: {"note": desc}
        for col, desc in FEATURE_DESCRIPTIONS.items()
        if col in X.columns
    }
    return Domain.from_dataframe(X, overrides=overrides)


def load_credit_data() -> tuple[pd.DataFrame, pd.DataFrame, Domain]:
    """Load training features DataFrame, holdout test DataFrame, and Domain."""
    train_csv = DATA_DIR / "credit_default.csv"
    test_csv = DATA_DIR / "credit_default_test.csv"
    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(
            "Dataset not found. Run `python experiments/credit_default/01_prepare_and_train.py` first."
        )
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    X_full = train_df.drop(columns=["DEFAULT"])
    return train_df, test_df, build_credit_domain(X_full)


def load_pretrained_model(model_name: str) -> Any:
    """Load a pretrained model from `models/<model_name>.joblib`."""
    model_path = MODELS_DIR / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model '{model_path}' not found. Run `python experiments/credit_default/01_prepare_and_train.py` first."
        )
    return joblib.load(model_path)


def load_metrics() -> pd.DataFrame:
    """Load holdout evaluation metrics table if present."""
    metrics_path = MODELS_DIR / "metrics.csv"
    if not metrics_path.exists():
        return pd.DataFrame(columns=["model", "accuracy", "roc_auc"])
    return pd.read_csv(metrics_path)
