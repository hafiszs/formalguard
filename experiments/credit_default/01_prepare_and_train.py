"""Step 1: Download/prepare the Default of Credit Card Clients dataset and train models.

This script separates data preparation and model training from FormalGuard auditing:
  - Fetches UCI Default of Credit Card Clients (OpenML ID 42477, 30,000 rows).
  - Renames raw x1..x23 columns to official UCI feature names.
  - Saves clean CSV to `data/credit_default.csv` and train/test split indices.
  - Trains DecisionTree, RandomForest, GradientBoosting, and XGBoost classifiers.
  - Saves trained models to `models/` so audit demos load instantaneously.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATA_CSV = DATA_DIR / "credit_default.csv"

FEATURE_RENAMES = {
    "x1": "LIMIT_BAL",
    "x2": "SEX",
    "x3": "EDUCATION",
    "x4": "MARRIAGE",
    "x5": "AGE",
    "x6": "PAY_0",
    "x7": "PAY_2",
    "x8": "PAY_3",
    "x9": "PAY_4",
    "x10": "PAY_5",
    "x11": "PAY_6",
    "x12": "BILL_AMT1",
    "x13": "BILL_AMT2",
    "x14": "BILL_AMT3",
    "x15": "BILL_AMT4",
    "x16": "BILL_AMT5",
    "x17": "BILL_AMT6",
    "x18": "PAY_AMT1",
    "x19": "PAY_AMT2",
    "x20": "PAY_AMT3",
    "x21": "PAY_AMT4",
    "x22": "PAY_AMT5",
    "x23": "PAY_AMT6",
    "y": "DEFAULT",
}


def load_or_download_dataset() -> pd.DataFrame:
    if DATA_CSV.exists():
        print(f"[1/4] Using cached clean dataset: {DATA_CSV}")
        return pd.read_csv(DATA_CSV)

    print("[1/4] Downloading Default of Credit Card Clients (OpenML ID 42477)...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = DATA_DIR / ".cache"
    raw = fetch_openml(data_id=42477, as_frame=True, parser="auto", data_home=str(cache_dir))
    df = raw.frame.rename(columns=FEATURE_RENAMES)
    df["DEFAULT"] = df["DEFAULT"].astype(int)

    df.to_csv(DATA_CSV, index=False)
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"      Saved clean dataset to {DATA_CSV} ({len(df):,} rows, {df.shape[1]} columns)")
    return df


def main():
    df = load_or_download_dataset()
    X = df.drop(columns=["DEFAULT"])
    y = df["DEFAULT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n[2/4] Training tree-based models (depth/size tuned for interactive SMT verification)...")
    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=10, max_depth=4, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=15, max_depth=3, random_state=42),
        "xgboost": xgb.XGBClassifier(n_estimators=15, max_depth=3, learning_rate=0.1, random_state=42),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = []

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        metrics.append({"model": name, "accuracy": acc, "roc_auc": auc})

        out_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(clf, out_path)
        print(f"      - {name:<18} | Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f} | Saved -> {out_path.name}")

    # Save test split for consistent auditing across notebooks/scripts
    test_df = X_test.copy()
    test_df["DEFAULT"] = y_test
    test_df.to_csv(DATA_DIR / "credit_default_test.csv", index=False)

    print("\n[3/4] Saving evaluation summary...")
    pd.DataFrame(metrics).to_csv(MODELS_DIR / "metrics.csv", index=False)

    print("[4/4] Done! Next, run `02_cross_model_audit.py` or `03_shap_vs_formal.py`.")


if __name__ == "__main__":
    main()
