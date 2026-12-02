import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from formalguard import Domain, compile_model, verify, verify_robustness
from formalguard._numeric import exact_real


# ---------- global rules ----------

def test_known_proved_rule(claim_enc):
    enc = claim_enc
    # Empty signature -> always REJECT, regardless of score
    res = verify(enc,
                 given=lambda x: x["signature"] == 0,
                 always=lambda x: enc.predicts("REJECT"))
    assert res.status == "PROVED"


def test_another_proved_rule(claim_enc):
    enc = claim_enc
    res = verify(enc,
                 given=lambda x: (x["signature"] == 1) & (x["score"] >= 5),
                 always=lambda x: enc.predicts("VALID"))
    assert res.status == "PROVED"


def test_known_violated_rule_returns_counterexample(claim_enc):
    enc = claim_enc
    # Flawed rule: "high score is always VALID" (even though empty signature still leads to REJECT)
    res = verify(enc,
                 given=lambda x: x["score"] >= 8,
                 always=lambda x: enc.predicts("VALID"))
    assert res.status == "VIOLATED"
    assert res.counterexample["signature"] == 0
    assert res.counterexample["score"] >= 8
    assert res.prediction == "REJECT"
    assert res.replay_check.agree


def test_verify_requires_always(claim_enc):
    with pytest.raises(ValueError):
        verify(claim_enc, given=lambda x: x["score"] >= 1)


def test_violation_without_attached_model_skips_replay(claim_enc):
    enc = dataclasses.replace(claim_enc, model=None)
    res = verify(enc, given=lambda x: x["score"] >= 8, always=lambda x: enc.predicts("VALID"))
    assert res.status == "VIOLATED"
    assert res.replay_check is None


# ---------- local robustness ----------

INSTANCE = {"signature": 1, "score": 5.0}   # VALID, threshold at 4.5


def test_robust_within_small_epsilon(claim_enc):
    res = verify_robustness(claim_enc, INSTANCE, epsilon={"score": 0.4})   # [4.6, 5.4]
    assert res.status == "PROVED"


def test_not_robust_with_larger_epsilon(claim_enc):
    res = verify_robustness(claim_enc, INSTANCE, epsilon={"score": 0.6})   # [4.4, 5.6]
    assert res.status == "VIOLATED"
    assert res.counterexample["signature"] == 1          # unmentioned features remain fixed
    assert res.counterexample["score"] <= 4.5
    assert res.prediction == "REJECT"


def test_targeted_robustness(claim_enc):
    res = verify_robustness(claim_enc, INSTANCE, epsilon={"score": 0.6}, target="REJECT")
    assert res.status == "VIOLATED"
    bad_target = verify_robustness(claim_enc, INSTANCE, epsilon={"score": 0.4}, target="REJECT")
    assert bad_target.status == "PROVED"


def test_robustness_input_validation(claim_enc):
    with pytest.raises(ValueError):
        verify_robustness(claim_enc, INSTANCE, epsilon={"nonexistent": 1})
    with pytest.raises(ValueError):
        verify_robustness(claim_enc, {"signature": 1, "score": 99.0}, epsilon={"score": 1})
    with pytest.raises(ValueError):
        verify_robustness(claim_enc, INSTANCE, epsilon={"score": 1}, target="VALID")


# ---------- float32: false claims must not pass ----------

def test_float32_boundary_is_not_reported_as_false_violation():
    """Z3 is forced to choose x = exact threshold. If float32(threshold) > threshold,
    sklearn predicts differently, so the result must be UNCERTAIN, not VIOLATED."""
    X = pd.DataFrame({"x": [1.0, 1.0 + 3 * 2**-23]})
    clf = DecisionTreeClassifier(random_state=0).fit(X, [0, 1])
    enc = compile_model(clf, Domain.from_dataframe(X))
    t = float(clf.tree_.threshold[0])

    res = verify(enc,
                 given=lambda v: v["x"] == exact_real(t),
                 always=lambda v: enc.predicts(1))

    expected = "UNCERTAIN" if float(np.float32(t)) > t else "VIOLATED"
    assert res.status == expected
    assert res.counterexample is not None
