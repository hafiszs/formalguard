"""Interactive Live Demo for FormalGuard-XAI (Streamlit).

Deployable locally (`streamlit run app.py`) or on Streamlit Community Cloud / Hugging Face Spaces.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import streamlit as st
import z3

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.credit_default.assets import (  # noqa: E402
    DEFAULT,
    FEATURE_DESCRIPTIONS,
    MODEL_LABELS,
    MODEL_ORDER,
    PAID,
    load_credit_data,
    load_metrics,
    load_pretrained_model,
)
from formalguard import (  # noqa: E402
    abductive_explanation,
    check_sufficient,
    compile_model,
    replay,
    verify,
    verify_robustness,
)

st.set_page_config(
    page_title="FormalGuard-XAI | Formal Verification & Abductive XAI",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_assets():
    train_df, test_df, domain = load_credit_data()
    metrics_df = load_metrics()
    return train_df, test_df, domain, metrics_df


@st.cache_resource
def get_compiled_model(model_name: str):
    _, _, domain, _ = get_assets()
    clf = load_pretrained_model(model_name)
    t0 = time.perf_counter()
    enc = compile_model(clf, domain)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    return clf, enc, compile_ms


def _extract_shap_row(clf, row_df: pd.DataFrame) -> np.ndarray:
    explainer = shap.TreeExplainer(clf)
    raw = explainer.shap_values(row_df)
    if isinstance(raw, list):
        arr = np.asarray(raw[1] if len(raw) > 1 else raw[0], dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr[0]


def _render_status_banner(status: str, elapsed_ms: float, detail: str = "") -> None:
    if status == "PROVED":
        st.success(f"**PROVED** (`unsat` in {elapsed_ms:.1f} ms) — Mathematically guaranteed across the entire domain.")
    elif status == "VIOLATED":
        st.error(f"**VIOLATED** (`sat` in {elapsed_ms:.1f} ms) — Certified counterexample found and confirmed on the original model.")
    elif status == "UNCERTAIN":
        st.warning(f"**UNCERTAIN** (`{elapsed_ms:.1f} ms`) — Z3 found a boundary candidate, but float32 replay disagreed. {detail}")
    else:
        st.info(f"**{status}** (`{elapsed_ms:.1f} ms`) — {detail}")


def _label_name(val: int) -> str:
    return "DEFAULT (1)" if int(val) == DEFAULT else "PAID (0)"


def _build_feature_dictionary(domain) -> pd.DataFrame:
    """Build a display table of domain features, bounds, and business descriptions."""
    rows = [
        {
            "Feature": f.name,
            "Type": f.kind,
            "Domain Bounds": f"{int(f.low):,} .. {int(f.high):,}" if f.kind == "int" else f"{f.low} .. {f.high}",
            "Business Description": f.note or FEATURE_DESCRIPTIONS.get(f.name, ""),
        }
        for f in domain.features
    ]
    return pd.DataFrame(rows)


@st.dialog("Dataset & 23-Feature Guide — UCI Credit Card Default", width="large")
def _show_dataset_dialog(train_df: pd.DataFrame, test_df: pd.DataFrame, domain) -> None:
    """Render detailed dataset provenance, business codes, and 23-feature dictionary."""
    default_rate = float((train_df["DEFAULT"] == DEFAULT).mean()) if "DEFAULT" in train_df.columns else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Full Dataset", f"{len(train_df):,} clients")
    m2.metric("Holdout Test Split", f"{len(test_df):,} clients")
    m3.metric("Input Features", f"{len(domain.features)} (int64)")
    m4.metric("DEFAULT Base Rate", f"{default_rate:.2%}")

    st.markdown(
        "**Source & Task:** *Default of Credit Card Clients (Taiwan)* "
        "(UCI ML Repository ID `350` / OpenML `42477`). "
        "Six monthly billing and repayment cycles (**April–September**) are used to predict "
        "credit default risk in **October**."
    )
    st.markdown(
        "**Target (`DEFAULT`):** `0 = PAID` (client pays on time / low risk) vs. "
        "`1 = DEFAULT` (failure to pay required debt obligation / adverse risk outcome)."
    )

    with st.container(border=True):
        st.markdown("**Key Business Semantics Behind Verification Rules**")
        st.markdown(
            "- **`PAY_0 .. PAY_6` (`-2 .. 8`, Sep -> Apr):** Monthly repayment status. "
            "`-2` = no consumption / inactive card, `-1` = paid duly in full, "
            "`0` = revolving credit (minimum paid), `1 .. 8` = **payment delayed by 1 .. 8 months**. "
            "*(Original UCI schema omits `PAY_1`.)*\n"
            "- **`BILL_AMT1 .. BILL_AMT6` (NT$):** Statement balance. "
            "`> 0` = balance owed (not late on its own), `0` = zero balance, "
            "`< 0` = overpayment / credit surplus or refund.\n"
            "- **`PAY_AMT1 .. PAY_AMT6` (NT$):** Actual cash amount paid toward the preceding billing cycle.\n"
            "- **Demographics:** `SEX` (`1` = male, `2` = female — audited for counterfactual fairness), "
            "`EDUCATION` (`1..4`, `0/5/6` = unknown), `MARRIAGE` (`1..3`, `0` = unknown), `AGE` (years)."
        )

    st.markdown("**Complete 23-Feature Domain Dictionary**")
    st.dataframe(_build_feature_dictionary(domain), use_container_width=True, hide_index=True)


def main() -> None:
    st.title("FormalGuard-XAI — Interactive Formal Audit")
    train_df, test_df, domain, metrics_df = get_assets()
    X_test = test_df.drop(columns=["DEFAULT"])

    cap_col, btn_col = st.columns([5, 1.5], vertical_alignment="center")
    cap_col.caption(
        "SMT-based formal verification and subset-minimal abductive explanations for tree-based ML models "
        "(UCI Credit Card Default: 30,000 clients, 23 integer features)."
    )
    if btn_col.button(
        "📖 Dataset & Feature Guide",
        key="btn_dataset_guide",
        help="View dataset background, target & code semantics, and all 23 features",
        use_container_width=True,
    ):
        _show_dataset_dialog(train_df, test_df, domain)

    with st.sidebar:
        st.header("Model Selection")
        model_name = st.selectbox(
            "Pretrained Classifier",
            options=MODEL_ORDER,
            index=MODEL_ORDER.index("xgboost"),
            format_func=lambda k: MODEL_LABELS.get(k, k),
        )
        clf, enc, compile_ms = get_compiled_model(model_name)

        if not metrics_df.empty and model_name in metrics_df["model"].values:
            row = metrics_df.loc[metrics_df["model"] == model_name].iloc[0]
            c1, c2 = st.columns(2)
            c1.metric("Holdout Accuracy", f"{row['accuracy']:.2%}")
            c2.metric("ROC-AUC", f"{row['roc_auc']:.4f}")
        st.metric("Z3 Compile Time", f"{compile_ms:.1f} ms")

        st.divider()
        st.markdown("**Core Query Formulation**")
        st.latex(r"D \land M \land \neg P")
        st.caption(
            "`unsat` proves property *P* across all valid domain inputs; "
            "`sat` returns a certified counterexample verified via float32 replay."
        )
        st.divider()
        st.warning(
            "**Disclaimer:** Research demonstration for formal verification methodology. "
            "Not a certified financial or credit scoring system."
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Risk Compliance (`verify`)",
        "2. Gender Fairness (`fresh_copy`)",
        "3. Local Robustness (`verify_robustness`)",
        "4. Abductive XAI vs. SHAP",
    ])

    # ------------------------------------------------------------------
    # Tab 1: Global Safety / Compliance Rules
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Global Safety & Compliance Verification")
        preset = st.selectbox(
            "Select Safety Rule Template",
            [
                "Consecutive Delinquency (>= 3 months in Aug & Sep => DEFAULT)",
                "Severe Delinquency & Zero Payment (>= 4 months & PAY_AMT1 == 0 => DEFAULT)",
                "Custom Threshold Rule",
            ],
        )

        if preset.startswith("Consecutive"):
            p0_min, p2_min, use_pay_limit, max_pay1, target_cls = 3, 3, False, 0, DEFAULT
        elif preset.startswith("Severe"):
            p0_min, p2_min, use_pay_limit, max_pay1, target_cls = 4, 4, True, 0, DEFAULT
        else:
            col_a, col_b, col_c = st.columns(3)
            p0_min = col_a.slider("Minimum PAY_0 (Sep delay months)", -2, 8, 3)
            p2_min = col_b.slider("Minimum PAY_2 (Aug delay months)", -2, 8, 3)
            use_pay_limit = col_c.checkbox("Also bound PAY_AMT1 <=", value=False)
            max_pay1 = col_c.number_input("Max PAY_AMT1 (NT$)", min_value=0, max_value=50000, value=0, disabled=not use_pay_limit)
            target_cls = st.radio("Expected Required Prediction", [DEFAULT, PAID], format_func=_label_name, horizontal=True)

        rule_desc = f"`PAY_0 >= {p0_min}` AND `PAY_2 >= {p2_min}`"
        if use_pay_limit:
            rule_desc += f" AND `PAY_AMT1 <= {max_pay1}`"
        rule_desc += f"  ==>  **{_label_name(target_cls)}**"
        st.markdown(f"**Property $P$:** Whenever {rule_desc}")

        if st.button("Verify Rule with Z3", type="primary", key="btn_verify"):
            def _given(x):
                conds = [x["PAY_0"] >= int(p0_min), x["PAY_2"] >= int(p2_min)]
                if use_pay_limit:
                    conds.append(x["PAY_AMT1"] <= int(max_pay1))
                return z3.And(*conds)

            t0 = time.perf_counter()
            res = verify(enc, given=_given, always=lambda x: enc.predicts(target_cls), timeout_ms=15_000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _render_status_banner(res.status, elapsed_ms, res.detail)

            if res.counterexample:
                st.markdown("**Certified Counterexample Profile (satisfies premise, violates target):**")
                ce_rows = [
                    {
                        "Feature": k,
                        "Value": v,
                        "Meaning": FEATURE_DESCRIPTIONS.get(k, ""),
                    }
                    for k, v in res.counterexample.items()
                ]
                st.dataframe(pd.DataFrame(ce_rows), use_container_width=True, hide_index=True)
                st.write(f"Original model prediction at counterexample: **{_label_name(res.prediction)}**")

    # ------------------------------------------------------------------
    # Tab 2: Counterfactual Gender Fairness
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Counterfactual Gender Fairness Audit (`enc.fresh_copy`)")
        st.markdown(
            "Tests whether flipping `SEX` ($1 \\leftrightarrow 2$) while holding **all 22 remaining financial and demographic features identical** "
            "can ever change the classifier's prediction anywhere inside the 23-feature domain."
        )
        if st.button("Run Counterfactual Fairness Proof", type="primary", key="btn_fair"):
            t0 = time.perf_counter()
            enc_b = enc.fresh_copy("_b")
            s = z3.Solver()
            s.set("timeout", 15_000)
            s.add(*enc.domain_constraints(), *enc_b.domain_constraints())
            for fname in enc.domain.names:
                if fname == "SEX":
                    s.add(enc.inputs["SEX"] == 1, enc_b.inputs["SEX"] == 2)
                else:
                    s.add(enc.inputs[fname] == enc_b.inputs[fname])
            s.add(enc.output != enc_b.output)

            verdict = s.check()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if verdict == z3.unsat:
                _render_status_banner("PROVED", elapsed_ms)
            elif verdict == z3.sat:
                m = s.model()
                prof_a = {f.name: m.eval(enc.inputs[f.name], model_completion=True).as_long() for f in enc.domain.features}
                prof_b = dict(prof_a, SEX=2)
                rr_a = replay(clf, enc, prof_a)
                rr_b = replay(clf, enc, prof_b)
                status = "VIOLATED" if (rr_a.agree and rr_b.agree and rr_a.model_label != rr_b.model_label) else "UNCERTAIN"
                _render_status_banner(status, elapsed_ms)
                comp_df = pd.DataFrame({
                    "Feature": list(prof_a.keys()),
                    "Profile A (SEX=1)": list(prof_a.values()),
                    "Profile B (SEX=2)": list(prof_b.values()),
                })
                st.write(f"Predictions: SEX=1 -> **{_label_name(rr_a.model_label)}**, SEX=2 -> **{_label_name(rr_b.model_label)}**")
                st.dataframe(comp_df, use_container_width=True, hide_index=True)
            else:
                _render_status_banner("UNKNOWN", elapsed_ms, str(s.reason_unknown()))

    # ------------------------------------------------------------------
    # Tab 3 & 4: Client Selector
    # ------------------------------------------------------------------
    preds_all = clf.predict(X_test)
    default_pool = [int(i) for i, p in enumerate(preds_all) if int(p) == DEFAULT]
    paid_pool = [int(i) for i, p in enumerate(preds_all) if int(p) == PAID]

    with tab3:
        st.subheader("Anti-Gaming Local Robustness Verification")
        grp_col, idx_col = st.columns(2)
        group_choice = grp_col.radio("Filter Holdout Test Clients", ["Predicted DEFAULT", "Predicted PAID"], horizontal=True, key="rob_grp")
        pool = default_pool if group_choice == "Predicted DEFAULT" else paid_pool
        selected_pos = idx_col.selectbox("Select Test Client Index", options=pool[:50], key="rob_idx")
        client = X_test.iloc[selected_pos].to_dict()
        base_pred = enc.evaluate(client)
        st.write(f"Selected client `#{selected_pos}` baseline prediction: **{_label_name(base_pred)}** "
                 f"(`PAY_0={client['PAY_0']}`, `PAY_2={client['PAY_2']}`, `BILL_AMT1={client['BILL_AMT1']:,}`, `PAY_AMT1={client['PAY_AMT1']:,}`)")

        eps_col1, eps_col2 = st.columns(2)
        eps_pay1 = eps_col1.slider("Perturbation radius on PAY_AMT1 (+- NT$)", 0, 20_000, 5_000, step=500)
        eps_bill1 = eps_col2.slider("Perturbation radius on BILL_AMT1 (+- NT$)", 0, 20_000, 0, step=500)
        eps_dict = {"PAY_AMT1": eps_pay1}
        if eps_bill1 > 0:
            eps_dict["BILL_AMT1"] = eps_bill1

        if st.button("Verify Local Robustness", type="primary", key="btn_rob"):
            t0 = time.perf_counter()
            res_rob = verify_robustness(enc, client, epsilon=eps_dict, timeout_ms=15_000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _render_status_banner(res_rob.status, elapsed_ms, res_rob.detail)
            if res_rob.counterexample:
                changed = [
                    {
                        "Feature": k,
                        "Original Value": client[k],
                        "Perturbed Counterexample": v,
                        "Delta": v - client[k],
                    }
                    for k, v in res_rob.counterexample.items()
                    if v != client[k]
                ]
                st.write(f"Adversarial flip prediction: **{_label_name(res_rob.prediction)}**")
                st.dataframe(pd.DataFrame(changed), use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Certified Abductive XAI vs. Top-k SHAP Sufficiency")
        grp_col4, idx_col4, k_col4 = st.columns(3)
        group_4 = grp_col4.radio("Filter Holdout Test Clients", ["Predicted DEFAULT", "Predicted PAID"], horizontal=True, key="xai_grp")
        pool4 = default_pool if group_4 == "Predicted DEFAULT" else paid_pool
        idx4 = idx_col4.selectbox("Select Test Client Index", options=pool4[:50], key="xai_idx")
        shap_k = k_col4.slider("Top-k SHAP features to test", 1, 10, 3)

        inst_df = X_test.iloc[[idx4]]
        inst_dict = inst_df.iloc[0].to_dict()

        if st.button("Explain & Audit SHAP Sufficiency", type="primary", key="btn_xai"):
            t0 = time.perf_counter()
            exp = abductive_explanation(enc, inst_dict, timeout_ms=10_000)
            axp_ms = (time.perf_counter() - t0) * 1000.0

            shap_row = _extract_shap_row(clf, inst_df)
            feat_names = list(inst_df.columns)
            order_idx = np.argsort(-np.abs(shap_row), kind="mergesort")
            shap_ranked = [feat_names[j] for j in order_idx]
            shap_topk = shap_ranked[:shap_k]

            t1 = time.perf_counter()
            suff_shap = check_sufficient(enc, inst_dict, features=shap_topk, timeout_ms=10_000)
            shap_chk_ms = (time.perf_counter() - t1) * 1000.0

            left, right = st.columns(2)
            with left:
                st.markdown(f"#### FormalGuard Abductive XAI ({len(exp.features)}/23 features)")
                st.success(f"100% Sufficient & Subset-Minimal ({axp_ms:.1f} ms) — Locking prediction: **{_label_name(exp.prediction)}**")
                axp_df = pd.DataFrame([
                    {"Locked Feature": k, "Client Value": v, "Meaning": FEATURE_DESCRIPTIONS.get(k, "")}
                    for k, v in exp.features.items()
                ])
                st.dataframe(axp_df, use_container_width=True, hide_index=True)

            with right:
                st.markdown(f"#### SHAP Top-{shap_k} Attribution Audit")
                _render_status_banner(suff_shap.status, shap_chk_ms, suff_shap.detail)
                shap_tbl = pd.DataFrame([
                    {
                        "Rank": r + 1,
                        "Feature": feat_names[j],
                        "Value": inst_dict[feat_names[j]],
                        "SHAP phi": round(float(shap_row[j]), 4),
                    }
                    for r, j in enumerate(order_idx[:shap_k])
                ])
                st.dataframe(shap_tbl, use_container_width=True, hide_index=True)

                if suff_shap.counterexample:
                    st.markdown("**Counterexample proving Top-k SHAP does NOT lock the prediction:**")
                    diffs = [
                        {
                            "Free Feature (Changed)": k,
                            "Original": inst_dict[k],
                            "Counterexample": suff_shap.counterexample[k],
                        }
                        for k in feat_names
                        if k not in shap_topk and suff_shap.counterexample[k] != inst_dict[k]
                    ]
                    st.write(f"Holding {shap_topk} fixed, changing the remaining features flips prediction to **{_label_name(suff_shap.prediction)}**:")
                    st.dataframe(pd.DataFrame(diffs), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
