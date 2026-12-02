import numpy as np
import pandas as pd
import z3
from sklearn.tree import DecisionTreeClassifier

from formalguard import Domain, compile_model, extract_sample, replay


def test_replay_agrees_away_from_threshold():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 1, 1])
    enc = compile_model(clf, Domain.from_dataframe(X))
    r = replay(clf, enc, {"x": 1.2})
    assert r.agree and r.z3_label == r.model_label == 0


def test_extract_sample_from_solver_roundtrip():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 1, 1])
    enc = compile_model(clf, Domain.from_dataframe(X))
    s = z3.Solver()
    s.add(*enc.domain_constraints())
    s.add(enc.output == enc.class_index(1))
    assert s.check() == z3.sat
    sample = extract_sample(s.model(), enc)
    assert enc.evaluate(sample) == 1


def test_replay_detects_float32_mismatch():
    """Two training points chosen so threshold (midpoint) cannot be exactly represented in float32.

    At exact x = threshold, Z3 (exact Real) branches left (x <= t). Scikit-learn rounds x
    to float32 first; if the rounded value exceeds t, scikit-learn branches right.
    Therefore: agree <=> float32(t) <= t.
    """
    X = pd.DataFrame({"x": [1.0, 1.0 + 3 * 2**-23]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 1])
    enc = compile_model(clf, Domain.from_dataframe(X))

    t = float(clf.tree_.threshold[0])
    r = replay(clf, enc, {"x": t})
    assert r.z3_label == 0
    assert r.agree == (float(np.float32(t)) <= t)
