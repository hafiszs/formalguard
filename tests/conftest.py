"""Small reference model with known ground truth used across tests.

Ground truth rule: VALID if signature == 1 AND score >= 5, else REJECT.
Trained tree: signature <= 0.5 -> REJECT; then score <= 4.5 -> REJECT, else VALID.
"""
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from formalguard import Domain, compile_model


@pytest.fixture(scope="session")
def claim_setup():
    rows = [(s, float(sc)) for s in (0, 1) for sc in range(0, 11)]
    X = pd.DataFrame(rows, columns=["signature", "score"])
    y = ["VALID" if (s == 1 and sc >= 5) else "REJECT" for s, sc in rows]
    clf = DecisionTreeClassifier(random_state=0).fit(X, y)
    return clf, X


@pytest.fixture(scope="session")
def claim_enc(claim_setup):
    clf, X = claim_setup
    return compile_model(clf, Domain.from_dataframe(X))
