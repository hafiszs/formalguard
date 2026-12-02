"""Quantitative Experiment: Heuristic SHAP Explanations vs. Certified Abductive XAI.

Evaluates whether Top-k SHAP features (`shap.TreeExplainer`) are formally sufficient to lock
XGBoost predictions when checked by FormalGuard's Z3 solver (`check_sufficient`).

Protocol (on N stratified holdout clients from `credit_default_test.csv`):
  1. Compute exact Shapley values via `shap.TreeExplainer` for the pretrained XGBClassifier.
  2. Compute a subset-minimal abductive explanation S_AXp via `abductive_explanation`.
  3. Test sufficiency (`check_sufficient`) for:
       - Top-k SHAP features for k in {1, 3, 5, 7}
       - Budget-matched Top-k SHAP where k = |S_AXp| for that exact client
       - FormalGuard AXp S_AXp (100% sufficient by construction)

Outputs:
  - `experiments/credit_default/results/shap_vs_formal_cases.csv`
  - `experiments/credit_default/results/shap_vs_formal_summary.csv`
  - `experiments/credit_default/results/shap_vs_formal.png`
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.credit_default.assets import (  # noqa: E402
    DEFAULT,
    PAID,
    RESULTS_DIR,
    load_credit_data,
    load_pretrained_model,
)
from formalguard import (  # noqa: E402
    abductive_explanation,
    check_sufficient,
    compile_model,
    replay,
)

TOP_KS = (1, 3, 5, 7)


def compute_shap_matrix(clf, X_eval: pd.DataFrame) -> np.ndarray:
    """Return a 2D array (n_samples, n_features) of per-feature SHAP importances."""
    explainer = shap.TreeExplainer(clf)
    raw = explainer.shap_values(X_eval)
    if isinstance(raw, list):
        arr = np.asarray(raw[1] if len(raw) > 1 else raw[0], dtype=float)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr


def select_stratified_clients(
    clf,
    enc,
    X_test: pd.DataFrame,
    n_total: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Select n_total clients balanced across predicted DEFAULT (1) and PAID (0)."""
    preds = clf.predict(X_test)
    rng = np.random.default_rng(seed)

    half = n_total // 2
    idx_default = np.where(preds == DEFAULT)[0]
    idx_paid = np.where(preds == PAID)[0]
    rng.shuffle(idx_default)
    rng.shuffle(idx_paid)

    chosen = []
    for pool, quota in ((idx_default, half), (idx_paid, n_total - half)):
        count = 0
        for idx in pool:
            row_dict = X_test.iloc[int(idx)].to_dict()
            if replay(clf, enc, row_dict).agree:
                chosen.append(int(idx))
                count += 1
                if count >= quota:
                    break
    return X_test.iloc[chosen].copy()


def run_experiment(n_samples: int = 100, timeout_ms: int = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=" * 80)
    print(f" EXPERIMENT: TOP-K SHAP VS FORMALGUARD ABDUCTIVE XAI (N={n_samples}) ")
    print("=" * 80)

    _, test_df, domain = load_credit_data()
    X_test = test_df.drop(columns=["DEFAULT"])
    clf = load_pretrained_model("xgboost")
    enc = compile_model(clf, domain)

    X_eval = select_stratified_clients(clf, enc, X_test, n_total=n_samples, seed=42)
    shap_vals = compute_shap_matrix(clf, X_eval)
    feature_names = list(X_eval.columns)

    records = []
    t_start = time.perf_counter()
    for i, (test_idx, row) in enumerate(X_eval.iterrows()):
        sample = row.to_dict()
        pred = enc.evaluate(sample)

        # Rank features by |SHAP| descending
        abs_phi = np.abs(shap_vals[i])
        ranked_idx = np.argsort(-abs_phi, kind="mergesort")
        shap_ranked = [feature_names[j] for j in ranked_idx]

        # 1. Exact subset-minimal Abductive Explanation
        t0 = time.perf_counter()
        exp = abductive_explanation(enc, sample, timeout_ms=timeout_ms)
        axp_ms = (time.perf_counter() - t0) * 1000.0
        axp_size = len(exp.features)

        rec: dict = {
            "test_index": int(test_idx),
            "prediction": int(pred),
            "axp_size": axp_size,
            "axp_minimal": bool(exp.minimal),
            "axp_ms": round(axp_ms, 1),
            "axp_features": ", ".join(exp.features.keys()),
            "shap_top3": ", ".join(shap_ranked[:3]),
        }

        # 2. Check formal sufficiency of fixed Top-k SHAP subsets
        for k in TOP_KS:
            res = check_sufficient(enc, sample, features=shap_ranked[:k], timeout_ms=timeout_ms)
            rec[f"shap_top{k}_status"] = res.status

        # 3. Size-matched budget check: Top-(|AXp|) SHAP vs FormalGuard AXp
        matched_res = check_sufficient(enc, sample, features=shap_ranked[:axp_size], timeout_ms=timeout_ms)
        rec["shap_matched_status"] = matched_res.status

        axp_verify = check_sufficient(enc, sample, features=list(exp.features.keys()), timeout_ms=timeout_ms)
        rec["axp_verify_status"] = axp_verify.status

        records.append(rec)
        if (i + 1) % 20 == 0 or (i + 1) == len(X_eval):
            elapsed = time.perf_counter() - t_start
            print(f"  Processed {i + 1:>3}/{len(X_eval)} clients ({elapsed:.1f}s)...")

    cases_df = pd.DataFrame(records)

    # Summarize results cleanly
    summary_rows = []
    methods = [
        ("SHAP Top-1", "shap_top1_status", 1.0),
        ("SHAP Top-3", "shap_top3_status", 3.0),
        ("SHAP Top-5", "shap_top5_status", 5.0),
        ("SHAP Top-7", "shap_top7_status", 7.0),
        ("SHAP Top-|AXp| (budget-matched)", "shap_matched_status", float(cases_df["axp_size"].mean())),
        ("FormalGuard AXp (ours)", "axp_verify_status", float(cases_df["axp_size"].mean())),
    ]
    for label, col, mean_k in methods:
        vc = cases_df[col].value_counts()
        n = len(cases_df)
        n_proved = int(vc.get("PROVED", 0))
        n_violated = int(vc.get("VIOLATED", 0))
        n_uncertain = int(vc.get("UNCERTAIN", 0))
        n_unknown = int(vc.get("UNKNOWN", 0))
        summary_rows.append({
            "method": label,
            "avg_features": round(mean_k, 2),
            "n_clients": n,
            "proved": n_proved,
            "violated": n_violated,
            "uncertain": n_uncertain,
            "unknown": n_unknown,
            "sufficient_rate_pct": round(100.0 * n_proved / n, 1),
            "failure_rate_pct": round(100.0 * n_violated / n, 1),
        })
    summary_df = pd.DataFrame(summary_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases_csv = RESULTS_DIR / "shap_vs_formal_cases.csv"
    summary_csv = RESULTS_DIR / "shap_vs_formal_summary.csv"
    plot_path = RESULTS_DIR / "shap_vs_formal.png"

    cases_df.to_csv(cases_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    save_comparison_plot(cases_df, summary_df, plot_path)

    print("\n--- Summary: SHAP Heuristics vs. Certified Abductive Explanations ---")
    print(summary_df[["method", "avg_features", "proved", "violated", "sufficient_rate_pct", "failure_rate_pct"]].to_string(index=False))
    print(f"\nMean minimal AXp size: {cases_df['axp_size'].mean():.2f} +/- {cases_df['axp_size'].std():.2f} "
          f"(median={cases_df['axp_size'].median():.1f}, min={cases_df['axp_size'].min()}, max={cases_df['axp_size'].max()})")
    print(f"Saved results -> {summary_csv}, {cases_csv}, {plot_path}")
    return cases_df, summary_df


def save_comparison_plot(cases_df: pd.DataFrame, summary_df: pd.DataFrame, out_path: Path) -> None:
    """Create a two-panel publication chart comparing SHAP insufficiency vs AXp cardinality."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)

    labels = [
        "SHAP\nTop-1",
        "SHAP\nTop-3",
        "SHAP\nTop-5",
        "SHAP\nTop-7",
        "SHAP\nTop-|AXp|",
        "FormalGuard\nAXp",
    ]
    fail_rates = summary_df["failure_rate_pct"].tolist()
    colors = ["#c0392b", "#d35400", "#e67e22", "#f39c12", "#8e44ad", "#1f77b4"]
    bars = ax1.bar(labels, fail_rates, color=colors, width=0.62, edgecolor="#222222", linewidth=0.6)
    ax1.set_ylim(0, max(fail_rates + [15]) * 1.18)
    ax1.set_ylabel("Formally Insufficient Explanations (%)")
    ax1.set_title("Heuristic SHAP Failure Rate under Z3 Check")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    for bar, val in zip(bars, fail_rates):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    paid_sizes = cases_df.loc[cases_df["prediction"] == PAID, "axp_size"]
    def_sizes = cases_df.loc[cases_df["prediction"] == DEFAULT, "axp_size"]
    bins = np.arange(cases_df["axp_size"].min() - 0.5, cases_df["axp_size"].max() + 1.5, 1.0)
    ax2.hist([paid_sizes, def_sizes], bins=bins, label=["PAID (0)", "DEFAULT (1)"],
             color=["#2e86ab", "#d95f02"], edgecolor="#222222", alpha=0.85)
    ax2.set_xlabel("Minimal Abductive Explanation Size |S_AXp| (out of 23 features)")
    ax2.set_ylabel("Number of Holdout Clients")
    ax2.set_title(f"Certified |S_AXp| Distribution (N={len(cases_df)})")
    ax2.legend(frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="SHAP vs FormalGuard Sufficiency Experiment")
    parser.add_argument("--n-samples", type=int, default=100, help="Total stratified test clients")
    parser.add_argument("--timeout-ms", type=int, default=10_000, help="Z3 solver timeout per query (ms)")
    args = parser.parse_args()
    run_experiment(n_samples=args.n_samples, timeout_ms=args.timeout_ms)


if __name__ == "__main__":
    main()
