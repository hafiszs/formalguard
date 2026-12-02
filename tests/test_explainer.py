import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier

from formalguard import (
    Domain, abductive_explanation, check_sufficient, compile_model, format_explanation,
)


# ---------- small reference model (known ground truth) ----------

def test_only_signature_needed_when_score_is_irrelevant(claim_enc):
    exp = abductive_explanation(claim_enc, {"signature": 0, "score": 7.0})
    assert exp.prediction == "REJECT"
    assert exp.features == {"signature": 0}
    assert exp.dropped == ["score"]
    assert exp.minimal


def test_valid_prediction_needs_both_features(claim_enc):
    exp = abductive_explanation(claim_enc, {"signature": 1, "score": 7.0})
    assert exp.prediction == "VALID"
    assert exp.features == {"signature": 1, "score": 7.0}
    assert exp.dropped == []


def test_order_changes_which_minimal_explanation_is_found(claim_enc):
    inst = {"signature": 0, "score": 2.0}   # REJECT; signature=0 OR score=2 is sufficient
    a = abductive_explanation(claim_enc, inst)                              # try dropping signature first
    b = abductive_explanation(claim_enc, inst, order=["score", "signature"])  # try dropping score first
    assert a.features == {"score": 2.0}
    assert b.features == {"signature": 0}
    # both are indeed sufficient
    assert check_sufficient(claim_enc, inst, list(a.features)).status == "PROVED"
    assert check_sufficient(claim_enc, inst, list(b.features)).status == "PROVED"


def test_check_sufficient_proved_and_violated(claim_enc):
    inst = {"signature": 1, "score": 7.0}   # VALID
    ok = check_sufficient(claim_enc, inst, ["signature", "score"])
    assert ok.status == "PROVED"

    only_sig = check_sufficient(claim_enc, inst, ["signature"])
    assert only_sig.status == "VIOLATED"
    assert only_sig.counterexample["signature"] == 1      # locked features remain fixed
    assert only_sig.prediction == "REJECT"                # decision flips

    nothing = check_sufficient(claim_enc, inst, [])
    assert nothing.status == "VIOLATED"


def test_explanation_can_be_empty_for_constant_model():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 0])
    enc = compile_model(clf, Domain.from_dataframe(X))
    exp = abductive_explanation(enc, {"x": 2.0})
    assert exp.features == {}
    assert exp.dropped == ["x"]
    assert "ALL inputs" in format_explanation(exp)


def test_input_validation(claim_enc):
    inst = {"signature": 0, "score": 2.0}
    with pytest.raises(ValueError):
        abductive_explanation(claim_enc, inst, order=["signature"])            # incomplete
    with pytest.raises(ValueError):
        abductive_explanation(claim_enc, inst, order=["signature", "signature"])
    with pytest.raises(ValueError):
        abductive_explanation(claim_enc, {"signature": 0, "score": 99.0})      # outside domain
    with pytest.raises(ValueError):
        check_sufficient(claim_enc, inst, ["nonexistent"])


def test_format_explanation(claim_enc):
    exp = abductive_explanation(claim_enc, {"signature": 0, "score": 7.0})
    text = format_explanation(exp)
    assert "signature = 0" in text
    assert "subset-minimal" in text
    assert "REJECT" in text


# ---------- real model: sufficiency, minimality, and random testing ----------

@pytest.fixture(scope="module")
def bc():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    clf = DecisionTreeClassifier(max_depth=5, random_state=0).fit(X, y)
    domain = Domain.from_dataframe(X)
    return X, domain, compile_model(clf, domain)


@pytest.mark.parametrize("row", [0, 50, 100, 300, 500])
def test_breast_cancer_explanations_are_sufficient_and_minimal(bc, row):
    X, domain, enc = bc
    inst = X.iloc[row].to_dict()

    exp = abductive_explanation(enc, inst)
    assert exp.minimal
    assert len(exp.features) < len(X.columns)      # some features are proven irrelevant
    kept = list(exp.features)

    # 1. sufficient: proved by Z3
    assert check_sufficient(enc, inst, kept).status == "PROVED"

    # 2. minimal: dropping any feature allows decision to change
    for f in kept:
        others = [k for k in kept if k != f]
        assert check_sufficient(enc, inst, others).status != "PROVED"

    # 3. independent random check: lock explanation features, randomize others across domain
    for _, r in domain.sample(300, seed=7).iterrows():
        sample = r.to_dict()
        sample.update(exp.features)
        assert enc.evaluate(sample) == exp.prediction
