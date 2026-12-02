"""Smoke tests for public package exports, domain schema assets, and live demo compilation."""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import formalguard

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_public_exports_present():
    for symbol in formalguard.__all__:
        assert hasattr(formalguard, symbol), f"Missing exported symbol: {symbol}"


def test_credit_default_assets_metadata():
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from experiments.credit_default.assets import FEATURE_DESCRIPTIONS, MODEL_ORDER

    assert len(FEATURE_DESCRIPTIONS) == 23
    assert MODEL_ORDER == ["decision_tree", "random_forest", "gradient_boosting", "xgboost"]


def test_app_compiles_cleanly():
    app_path = ROOT_DIR / "app.py"
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)
