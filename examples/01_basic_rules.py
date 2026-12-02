"""Interactive demo to showcase all core features of FormalGuard-XAI."""
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from formalguard import (
    Domain,
    abductive_explanation,
    check_sufficient,
    compile_model,
    format_explanation,
    format_result,
    verify,
    verify_robustness,
)


def main():
    print("=" * 70)
    print(" DEMO FORMALGUARD-XAI: Compilation, Verification & Abductive XAI ")
    print("=" * 70)

    # 1. Create simple dataset for claim approval:
    # Business rule: Claim is VALID if signature == 1 AND score >= 5.
    print("\n[1] Training DecisionTreeClassifier on claim rule dataset...")
    rows = [(s, float(sc)) for s in (0, 1) for sc in range(0, 11)]
    X = pd.DataFrame(rows, columns=["signature", "score"])
    y = ["VALID" if (s == 1 and sc >= 5) else "REJECT" for s, sc in rows]
    clf = DecisionTreeClassifier(random_state=0).fit(X, y)

    # 2. Define domain with notes for auditor
    domain = Domain.from_dataframe(
        X,
        overrides={
            "signature": {"note": "1 if signature present, 0 if missing"},
            "score": {"note": "document completeness score (scale 0 - 10)"},
        },
    )
    enc = compile_model(clf, domain)
    print("    - Model successfully compiled to Z3!")

    # 3. Feature 1: Safety Verification - Global Rule
    print("\n" + "-" * 70)
    print("[2] Feature 1: Global Safety Rule ('Missing signature must always REJECT')...")
    res_global = verify(
        enc,
        given=lambda x: x["signature"] == 0,
        always=lambda x: enc.predicts("REJECT"),
    )
    print(format_result(res_global, enc.domain))

    # 4. Feature 2: Local Robustness
    print("\n" + "-" * 70)
    print("[3] Feature 2: Local Robustness Test at (signature=1, score=5.0)...")
    res_robust = verify_robustness(
        enc,
        instance={"signature": 1, "score": 5.0},
        epsilon={"score": 0.6},
    )
    print(format_result(res_robust, enc.domain))

    # 5. Feature 3: Abductive Explanation (Formal XAI)
    # Case: signature=0, score=2.0 (Prediction: REJECT)
    # Question: Which minimal subset of features locks the REJECT decision?
    print("\n" + "-" * 70)
    print("[4] Feature 3: Abductive Explanation for instance (signature=0, score=2.0)...")
    instance = {"signature": 0, "score": 2.0}
    exp = abductive_explanation(enc, instance)
    print(format_explanation(exp))

    # 6. Feature 3b: Feature Sufficiency Check
    print("\n" + "-" * 70)
    print("[5] Feature Sufficiency Check (check_sufficient)...")
    suff = check_sufficient(enc, instance, features=["score"])
    print(f"Is feature subset ['score'] sufficient to lock prediction? Status: {suff.status}")

    print("\n" + "=" * 70)
    print(" All core FormalGuard-XAI features executed successfully! ")
    print("=" * 70)


if __name__ == "__main__":
    main()
