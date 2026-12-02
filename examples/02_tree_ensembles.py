"""FormalGuard-XAI Ensemble Example: Tree Ensemble Models (Random Forest, Gradient Boosting & XGBoost).

Demonstrating compilation, global rule verification, local robustness, and abductive
explanation on ensemble models:
  1. RandomForestClassifier (multiclass soft voting argmax)
  2. GradientBoostingClassifier (additive margin stages)
  3. XGBClassifier (XGBoost binary/multiclass additive trees)
"""
import xgboost as xgb
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from formalguard import (
    Domain,
    abductive_explanation,
    compile_model,
    format_explanation,
    format_result,
    verify,
    verify_robustness,
)


def demo_random_forest():
    print("\n" + "=" * 70)
    print(" PART 1: RANDOM FOREST CLASSIFIER (Soft-Voting Ensemble) ")
    print("=" * 70)

    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target.map({0: "setosa", 1: "versicolor", 2: "virginica"})

    rf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(rf, domain)
    print("1. Trained and compiled RandomForestClassifier (5 trees) into Z3.")

    res_global = verify(
        enc,
        given=lambda x: x["petal width (cm)"] <= 0.2,
        always=lambda x: enc.predicts("setosa"),
    )
    print("\n[Global Rule Check: petal width <= 0.2 -> must be setosa]")
    print(format_result(res_global, domain))

    sample = X.iloc[0].to_dict()
    exp = abductive_explanation(enc, sample)
    print("[Abductive Explanation for sample 0 (setosa)]")
    print(format_explanation(exp))


def demo_gradient_boosting():
    print("\n" + "=" * 70)
    print(" PART 2: GRADIENT BOOSTING CLASSIFIER (Additive Stage Margins) ")
    print("=" * 70)

    data = load_breast_cancer(as_frame=True)
    X = data.data[["mean radius", "mean texture", "mean perimeter", "mean area"]]
    y = data.target.map({0: "malignant", 1: "benign"})

    gb = GradientBoostingClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(gb, domain)
    print("1. Trained and compiled GradientBoostingClassifier (5 stages) into Z3.")

    sample = X.iloc[0].to_dict()
    pred = enc.evaluate(sample)
    print(f"\n2. Instance 0 prediction: {pred}")

    res_rob = verify_robustness(enc, sample, epsilon={"mean radius": 0.5})
    print("\n[Local Robustness: mean radius shift +-0.5]")
    print(format_result(res_rob, domain))


def demo_xgboost():
    print("\n" + "=" * 70)
    print(" PART 3: XGBOOST CLASSIFIER (XGBClassifier) ")
    print("=" * 70)

    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target

    clf = xgb.XGBClassifier(n_estimators=4, max_depth=2, random_state=42).fit(X, y)
    domain = Domain.from_dataframe(X)
    enc = compile_model(clf, domain)
    print("1. Trained and compiled XGBClassifier (4 rounds x 3 classes) into Z3.")

    sample = X.iloc[0].to_dict()
    print(f"\n2. Instance 0 predicted class index: {enc.evaluate(sample)} ({iris.target_names[enc.evaluate(sample)]})")

    res_rob = verify_robustness(enc, sample, epsilon={"petal length (cm)": 0.2})
    print("\n[Local Robustness: petal length shift +-0.2]")
    print(format_result(res_rob, domain))

    exp = abductive_explanation(enc, sample)
    print("[Abductive Explanation for sample 0]")
    print(format_explanation(exp))


def main():
    print("=" * 70)
    print(" FORMALGUARD-XAI: TREE ENSEMBLES EXAMPLE ")
    print("=" * 70)
    demo_random_forest()
    demo_gradient_boosting()
    demo_xgboost()
    print("\n" + "=" * 70)
    print(" TREE ENSEMBLES EXAMPLE COMPLETE ")
    print("=" * 70)


if __name__ == "__main__":
    main()
