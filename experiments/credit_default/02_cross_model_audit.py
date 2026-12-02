"""Cross-Model Formal Audit on UCI Credit Card Default (all 4 pretrained models).

Evaluates DecisionTree, RandomForest, GradientBoosting, and XGBoost uniformly on:
  1. Risk Compliance A: PAY_0 >= 3 AND PAY_2 >= 3 => DEFAULT
  2. Strict Compliance B: PAY_0 >= 4 AND PAY_2 >= 4 AND PAY_AMT1 == 0 => DEFAULT
  3. Counterfactual Gender Fairness: flipping SEX (1 <-> 2) holding 22 other features identical
  4. Anti-Gaming Robustness: perturbing PAY_AMT1 within +-5,000 NT dollars on a consensus DEFAULT client
  5. Abductive Explanation Size: subset-minimal feature set locking DEFAULT decision

Saves results table to `experiments/credit_default/results/cross_model_audit.csv`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import z3

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.credit_default.assets import (  # noqa: E402
    DEFAULT,
    MODEL_ORDER,
    RESULTS_DIR,
    load_credit_data,
    load_metrics,
    load_pretrained_model,
)
from formalguard import (  # noqa: E402
    abductive_explanation,
    compile_model,
    replay,
    verify,
    verify_robustness,
)


def audit_gender_fairness(enc, timeout_ms: int = 15_000) -> dict:
    """Check whether flipping SEX (1 <-> 2) alone can alter predictions within the domain."""
    t0 = time.perf_counter()
    enc_b = enc.fresh_copy("_b")
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*enc.domain_constraints(), *enc_b.domain_constraints())

    for name in enc.domain.names:
        if name == "SEX":
            s.add(enc.inputs["SEX"] == 1, enc_b.inputs["SEX"] == 2)
        else:
            s.add(enc.inputs[name] == enc_b.inputs[name])
    s.add(enc.output != enc_b.output)

    verdict = s.check()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if verdict == z3.unsat:
        return {"status": "PROVED", "time_ms": elapsed_ms, "detail": "Invariant to SEX"}
    if verdict != z3.sat:
        return {"status": "UNKNOWN", "time_ms": elapsed_ms, "detail": str(s.reason_unknown())}

    m = s.model()
    profile_a = {
        f.name: m.eval(enc.inputs[f.name], model_completion=True).as_long()
        for f in enc.domain.features
    }
    profile_b = dict(profile_a)
    profile_b["SEX"] = 2

    rr_a = replay(enc.model, enc, profile_a)
    rr_b = replay(enc.model, enc, profile_b)
    if rr_a.agree and rr_b.agree and rr_a.model_label != rr_b.model_label:
        return {
            "status": "VIOLATED",
            "time_ms": elapsed_ms,
            "detail": f"SEX=1->{rr_a.model_label}, SEX=2->{rr_b.model_label}",
        }
    return {
        "status": "UNCERTAIN",
        "time_ms": elapsed_ms,
        "detail": "Boundary disagreement under float32 replay",
    }


def select_consensus_default_client(models: dict, X_test: pd.DataFrame) -> tuple[int, dict]:
    """Find the first holdout test client where all 4 models predict DEFAULT."""
    preds_by_model = {name: clf.predict(X_test) for name, clf in models.items()}
    for idx in range(len(X_test)):
        if all(int(preds_by_model[m][idx]) == DEFAULT for m in MODEL_ORDER):
            return idx, X_test.iloc[idx].to_dict()
    raise RuntimeError("No consensus DEFAULT client found in holdout test set")


def main() -> pd.DataFrame:
    print("=" * 82)
    print(" CROSS-MODEL FORMAL AUDIT: UCI CREDIT CARD DEFAULT (DT / RF / GB / XGBOOST) ")
    print("=" * 82)

    _, test_df, domain = load_credit_data()
    X_test = test_df.drop(columns=["DEFAULT"])
    metrics_df = load_metrics().set_index("model")

    models = {name: load_pretrained_model(name) for name in MODEL_ORDER}
    sample_idx, sample = select_consensus_default_client(models, X_test)
    print(f"\nConsensus DEFAULT test client index: #{sample_idx} (PAY_0={sample['PAY_0']}, "
          f"PAY_2={sample['PAY_2']}, BILL_AMT1={sample['BILL_AMT1']}, PAY_AMT1={sample['PAY_AMT1']})")

    rows = []
    for name in MODEL_ORDER:
        clf = models[name]
        t0 = time.perf_counter()
        enc = compile_model(clf, domain)
        compile_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        res_comp_a = verify(
            enc,
            given=lambda x: z3.And(x["PAY_0"] >= 3, x["PAY_2"] >= 3),
            always=lambda x: enc.predicts(DEFAULT),
            timeout_ms=15_000,
        )
        comp_a_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        res_comp_b = verify(
            enc,
            given=lambda x: z3.And(x["PAY_0"] >= 4, x["PAY_2"] >= 4, x["PAY_AMT1"] == 0),
            always=lambda x: enc.predicts(DEFAULT),
            timeout_ms=15_000,
        )
        comp_b_ms = (time.perf_counter() - t2) * 1000.0

        fair = audit_gender_fairness(enc, timeout_ms=15_000)

        t3 = time.perf_counter()
        res_rob = verify_robustness(enc, sample, epsilon={"PAY_AMT1": 5000}, timeout_ms=15_000)
        rob_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        exp = abductive_explanation(enc, sample, timeout_ms=15_000)
        axp_ms = (time.perf_counter() - t4) * 1000.0

        acc = float(metrics_df.loc[name, "accuracy"]) if name in metrics_df.index else float("nan")
        auc = float(metrics_df.loc[name, "roc_auc"]) if name in metrics_df.index else float("nan")

        rows.append({
            "model": name,
            "accuracy": round(acc, 4),
            "roc_auc": round(auc, 4),
            "compile_ms": round(compile_ms, 1),
            "rule_3mo_status": res_comp_a.status,
            "rule_3mo_ms": round(comp_a_ms, 1),
            "rule_4mo_nopay_status": res_comp_b.status,
            "rule_4mo_nopay_ms": round(comp_b_ms, 1),
            "sex_fairness_status": fair["status"],
            "sex_fairness_ms": round(fair["time_ms"], 1),
            "robust_pay_amt1_5k": res_rob.status,
            "robust_ms": round(rob_ms, 1),
            "axp_size": len(exp.features),
            "axp_minimal": exp.minimal,
            "axp_ms": round(axp_ms, 1),
            "axp_features": ", ".join(exp.features.keys()),
        })

    out_df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "cross_model_audit.csv"
    out_df.to_csv(out_csv, index=False)

    print("\n--- Comparative Formal Audit Matrix ---")
    display_cols = [
        "model", "accuracy", "roc_auc",
        "rule_3mo_status", "rule_4mo_nopay_status",
        "sex_fairness_status", "robust_pay_amt1_5k", "axp_size",
    ]
    print(out_df[display_cols].to_string(index=False))
    print(f"\nSaved full results -> {out_csv}")
    return out_df


if __name__ == "__main__":
    main()
