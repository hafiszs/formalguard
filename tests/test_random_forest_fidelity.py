"""Fidelity and integration tests for RandomForestClassifier and ExtraTreesClassifier."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from formalguard import (
    Domain,
    abductive_explanation,
    compile_model,
    compile_random_forest,
    verify,
    verify_robustness,
)


def _sk_predict(clf, cols, rows32):
    return clf.predict(pd.DataFrame(np.asarray(rows32, dtype=np.float32), columns=cols)).tolist()


def _z3_predict(enc, rows32):
    cols = enc.domain.names
    return [enc.evaluate({c: float(v) for c, v in zip(cols, r)}) for r in rows32]


@pytest.fixture(scope="module")
def rf_bc():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


@pytest.fixture(scope="module")
def rf_iris():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    clf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


def test_random_forest_training_rows(rf_bc):
    clf, X, domain, enc = rf_bc
    rows = X.to_numpy(dtype=np.float32)[:150]
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_random_forest_random_samples(rf_bc):
    clf, X, domain, enc = rf_bc
    rows = domain.sample(300, seed=123).to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_random_forest_multiclass_iris(rf_iris):
    clf, X, domain, enc = rf_iris
    rows = X.to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)
    sampled = domain.sample(200, seed=456).to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, sampled) == _z3_predict(enc, sampled)


def test_extra_trees_classifier():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    clf = ExtraTreesClassifier(n_estimators=4, max_depth=3, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(clf, domain)
    rows = X.to_numpy(dtype=np.float32)[:50]
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_random_forest_string_labels():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y = ["low", "low", "low", "high", "high", "high"]
    clf = RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_random_forest(clf, domain)
    assert enc.classes == ["high", "low"] or enc.classes == ["low", "high"]
    assert enc.evaluate({"x": 1.0}) == "low"
    assert enc.evaluate({"x": 6.0}) == "high"


def test_random_forest_verification_integration(rf_iris):
    clf, X, domain, enc = rf_iris
    # Extreme petal width <= 0.2 is setosa in iris
    res = verify(
        enc,
        given=lambda x: x["petal width (cm)"] <= 0.2,
        always=lambda x: enc.predicts(0),
    )
    assert res.status in ("PROVED", "VIOLATED")

    sample = X.iloc[0].to_dict()
    res_rob = verify_robustness(enc, sample, epsilon={"petal width (cm)": 0.05})
    assert res_rob.status in ("PROVED", "VIOLATED")


def test_random_forest_explanation_integration(rf_iris):
    clf, X, domain, enc = rf_iris
    sample = X.iloc[0].to_dict()
    exp = abductive_explanation(enc, sample)
    assert exp.prediction == clf.predict(pd.DataFrame([sample]))[0]
    assert exp.minimal
