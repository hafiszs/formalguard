"""Fidelity and integration tests for XGBClassifier."""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.datasets import load_breast_cancer, load_iris

from formalguard import (
    Domain,
    abductive_explanation,
    compile_model,
    compile_xgboost,
    verify,
    verify_robustness,
)


def _xgb_predict(clf, cols, rows32):
    return clf.predict(pd.DataFrame(np.asarray(rows32, dtype=np.float32), columns=cols)).tolist()


def _z3_predict(enc, rows32):
    cols = enc.domain.names
    return [enc.evaluate({c: float(v) for c, v in zip(cols, r)}) for r in rows32]


@pytest.fixture(scope="module")
def xgb_bc():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = xgb.XGBClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


@pytest.fixture(scope="module")
def xgb_iris():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    clf = xgb.XGBClassifier(n_estimators=4, max_depth=2, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


def test_xgboost_training_rows(xgb_bc):
    clf, X, domain, enc = xgb_bc
    rows = X.to_numpy(dtype=np.float32)[:150]
    assert _xgb_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_xgboost_random_samples(xgb_bc):
    clf, X, domain, enc = xgb_bc
    rows = domain.sample(300, seed=101).to_numpy(dtype=np.float32)
    assert _xgb_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_xgboost_multiclass_iris(xgb_iris):
    clf, X, domain, enc = xgb_iris
    rows = X.to_numpy(dtype=np.float32)
    assert _xgb_predict(clf, domain.names, rows) == _z3_predict(enc, rows)
    sampled = domain.sample(200, seed=202).to_numpy(dtype=np.float32)
    assert _xgb_predict(clf, domain.names, sampled) == _z3_predict(enc, sampled)


def test_xgboost_custom_base_score_and_logitraw():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = xgb.XGBClassifier(
        n_estimators=3, max_depth=2, base_score=0.3, objective="binary:logitraw", random_state=0
    ).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_xgboost(clf, domain)
    rows = X.to_numpy(dtype=np.float32)[:100]
    assert _xgb_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_xgboost_strict_lt_threshold_semantics():
    """XGBoost splits left on strictly less than (`x < threshold`), unlike sklearn (`<=`)."""
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = [0, 0, 1, 1]
    clf = xgb.XGBClassifier(n_estimators=1, max_depth=1, base_score=0.5, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(clf, domain)

    # Evaluate across exact training values and midpoints
    for val in [1.0, 2.0, 2.5, 3.0, 4.0]:
        row = pd.DataFrame({"x": [np.float32(val)]})
        assert enc.evaluate({"x": val}) == int(clf.predict(row)[0])


def test_xgboost_int_and_bool_features():
    X = pd.DataFrame({
        "age": [20, 25, 40, 60],
        "is_smoker": [False, True, False, True],
    })
    y = [0, 0, 1, 1]
    clf = xgb.XGBClassifier(n_estimators=2, max_depth=2, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(clf, domain)
    for row in X.to_dict(orient="records"):
        assert enc.evaluate(row) == int(clf.predict(pd.DataFrame([row]))[0])


def test_xgboost_verification_and_explanation(xgb_iris):
    clf, X, domain, enc = xgb_iris
    res = verify(
        enc,
        given=lambda x: x["petal width (cm)"] <= 0.2,
        always=lambda x: enc.predicts(0),
    )
    assert res.status in ("PROVED", "VIOLATED")

    sample = X.iloc[0].to_dict()
    res_rob = verify_robustness(enc, sample, epsilon={"petal width (cm)": 0.05})
    assert res_rob.status in ("PROVED", "VIOLATED")

    exp = abductive_explanation(enc, sample)
    assert exp.prediction == int(clf.predict(pd.DataFrame([sample]))[0])
    assert exp.minimal
