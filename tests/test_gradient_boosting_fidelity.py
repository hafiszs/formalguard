"""Fidelity and integration tests for GradientBoostingClassifier."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import GradientBoostingClassifier

from formalguard import (
    Domain,
    abductive_explanation,
    compile_gradient_boosting,
    compile_model,
    verify,
    verify_robustness,
)


def _sk_predict(clf, cols, rows32):
    return clf.predict(pd.DataFrame(np.asarray(rows32, dtype=np.float32), columns=cols)).tolist()


def _z3_predict(enc, rows32):
    cols = enc.domain.names
    return [enc.evaluate({c: float(v) for c, v in zip(cols, r)}) for r in rows32]


@pytest.fixture(scope="module")
def gb_bc():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


@pytest.fixture(scope="module")
def gb_iris():
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    clf = GradientBoostingClassifier(n_estimators=4, max_depth=2, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


def test_gradient_boosting_training_rows(gb_bc):
    clf, X, domain, enc = gb_bc
    rows = X.to_numpy(dtype=np.float32)[:150]
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_gradient_boosting_random_samples(gb_bc):
    clf, X, domain, enc = gb_bc
    rows = domain.sample(300, seed=99).to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_gradient_boosting_multiclass_iris(gb_iris):
    clf, X, domain, enc = gb_iris
    rows = X.to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)
    sampled = domain.sample(200, seed=77).to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, sampled) == _z3_predict(enc, sampled)


def test_gradient_boosting_zero_init():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = GradientBoostingClassifier(n_estimators=3, max_depth=2, init="zero", random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_gradient_boosting(clf, domain)
    rows = X.to_numpy(dtype=np.float32)[:100]
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_gradient_boosting_string_labels():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y = ["benign", "benign", "benign", "malignant", "malignant", "malignant"]
    clf = GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_gradient_boosting(clf, domain)
    assert enc.evaluate({"x": 1.0}) == "benign"
    assert enc.evaluate({"x": 6.0}) == "malignant"


def test_gradient_boosting_verification_and_explanation(gb_iris):
    clf, X, domain, enc = gb_iris
    sample = X.iloc[0].to_dict()

    res_rob = verify_robustness(enc, sample, epsilon={"petal width (cm)": 0.05})
    assert res_rob.status in ("PROVED", "VIOLATED")

    exp = abductive_explanation(enc, sample)
    assert exp.prediction == clf.predict(pd.DataFrame([sample]))[0]
    assert exp.minimal
