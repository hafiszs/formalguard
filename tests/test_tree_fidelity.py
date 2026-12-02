"""Fidelity test: Z3 encoding must match model.predict.

Note: scikit-learn rounds inputs to float32. Therefore, values passed to Z3
are also rounded to float32 (then converted to exact float) for a fair comparison.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.tree import DecisionTreeClassifier

from formalguard import Domain, compile_model


def _sk_predict(clf, cols, rows32):
    return clf.predict(pd.DataFrame(np.asarray(rows32, dtype=np.float32), columns=cols)).tolist()


def _z3_predict(enc, rows32):
    cols = enc.domain.names
    return [enc.evaluate({c: float(v) for c, v in zip(cols, r)}) for r in rows32]


@pytest.fixture(scope="module", params=[3, 5, 8])
def bc(request):
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = DecisionTreeClassifier(max_depth=request.param, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    return clf, X, domain, compile_model(clf, domain)


def test_random_samples_in_domain(bc):
    clf, X, domain, enc = bc
    rows = domain.sample(1000, seed=1).to_numpy(dtype=np.float32)
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_training_rows(bc):
    clf, X, domain, enc = bc
    rows = X.to_numpy(dtype=np.float32)[:300]
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_values_at_every_threshold(bc):
    """For each node: take a training row that passes through that node, then set the node's
    feature to values exactly at/around the threshold. This section catches bugs most frequently."""
    clf, X, domain, enc = bc
    t = clf.tree_
    X32 = X.to_numpy(dtype=np.float32)
    path = clf.decision_path(X).toarray()

    rows = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            continue
        hits = np.flatnonzero(path[:, i])
        if len(hits) == 0:
            continue
        f, v0 = t.feature[i], np.float32(t.threshold[i])
        for v in (np.nextafter(v0, np.float32(-np.inf)), v0, np.nextafter(v0, np.float32(np.inf))):
            r = X32[hits[0]].copy()
            r[f] = v
            rows.append(r)

    assert rows, "no internal nodes were tested"
    assert _sk_predict(clf, domain.names, rows) == _z3_predict(enc, rows)


def test_tiny_tree_exact_semantics():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 1, 1])
    assert clf.tree_.threshold[0] == 2.5
    enc = compile_model(clf, Domain.from_dataframe(X))
    assert enc.evaluate({"x": 2.5}) == 0          # <= branches left
    assert enc.evaluate({"x": 2.5000001}) == 1


def test_iris_known_points():
    X = load_iris(as_frame=True).data[["petal length (cm)", "petal width (cm)"]]
    y = load_iris(as_frame=True).target
    clf = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    enc = compile_model(clf, Domain.from_dataframe(X))
    cases = [((1.4, 0.2), 0), ((4.0, 1.3), 1), ((5.5, 2.0), 2)]
    for (pl, pw), expected in cases:
        got = enc.evaluate({"petal length (cm)": pl, "petal width (cm)": pw})
        assert got == expected
        assert _sk_predict(clf, X.columns, [[pl, pw]]) == [expected]


def test_string_labels_are_preserved():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, ["benign", "benign", "malignant", "malignant"])
    enc = compile_model(clf, Domain.from_dataframe(X))
    assert enc.evaluate({"x": 1.0}) == "benign"
    assert enc.evaluate({"x": 4.0}) == "malignant"


def test_feature_order_mismatch_raises():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 1, 1])
    wrong = Domain.from_dataframe(X[["b", "a"]])
    with pytest.raises(ValueError):
        compile_model(clf, wrong)


def test_fresh_copy_is_independent_but_equivalent():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 1, 1])
    enc = compile_model(clf, Domain.from_dataframe(X))
    enc2 = enc.fresh_copy("_b")
    assert enc2.inputs["x"].decl().name() == "x_b"
    assert enc2.evaluate({"x": 1.0}) == 0
    assert enc2.evaluate({"x": 4.0}) == 1


def test_int_and_bool_features_compile_and_match():
    X = pd.DataFrame({
        "age": [20, 25, 40, 60],
        "is_smoker": [False, True, False, True],
    })
    y = [0, 0, 1, 1]
    clf = DecisionTreeClassifier(random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(clf, domain)
    for row in X.to_dict(orient="records"):
        assert enc.evaluate(row) == clf.predict(pd.DataFrame([row]))[0]
