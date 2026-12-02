"""SMT Scaling Benchmark for FormalGuard-XAI.

Measures Z3 compilation latency, global safety verification time, local robustness check time,
and abductive explanation runtime as tree depth and ensemble size increase.

Outputs:
  - `experiments/benchmarks/results/scaling_results.csv`
  - `experiments/benchmarks/results/scaling_plot.png`
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import xgboost as xgb
import z3
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.credit_default.assets import DEFAULT, load_credit_data  # noqa: E402
from formalguard import (  # noqa: E402
    abductive_explanation,
    compile_model,
    verify,
    verify_robustness,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _benchmark_model(
    family: str,
    param_name: str,
    param_value: int,
    clf,
    domain,
    sample: dict,
    verify_timeout_ms: int = 8_000,
    axp_step_timeout_ms: int = 1_500,
) -> dict:
    """Compile and benchmark a fitted classifier on standard verification & XAI tasks."""
    t0 = time.perf_counter()
    enc = compile_model(clf, domain)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_global = verify(
        enc,
        given=lambda x: z3.And(x["PAY_0"] >= 3, x["PAY_2"] >= 3),
        always=lambda x: enc.predicts(DEFAULT),
        timeout_ms=verify_timeout_ms,
    )
    verify_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    res_rob = verify_robustness(
        enc, sample, epsilon={"PAY_AMT1": 5000}, timeout_ms=verify_timeout_ms
    )
    robust_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    exp = abductive_explanation(enc, sample, timeout_ms=axp_step_timeout_ms)
    axp_ms = (time.perf_counter() - t3) * 1000.0

    return {
        "family": family,
        "param_name": param_name,
        "param_value": param_value,
        "compile_ms": round(compile_ms, 1),
        "verify_ms": round(verify_ms, 1),
        "verify_status": res_global.status,
        "robust_ms": round(robust_ms, 1),
        "robust_status": res_rob.status,
        "axp_ms": round(axp_ms, 1),
        "axp_size": len(exp.features),
        "axp_minimal": exp.minimal,
    }


def save_scaling_plot(df: pd.DataFrame, out_path: Path) -> None:
    """Plot scaling behavior for DecisionTree depth and Ensemble estimator count."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)

    dt_df = df[df["family"] == "DecisionTree"]
    ax1.plot(dt_df["param_value"], dt_df["compile_ms"], marker="o", label="Compile", linewidth=2)
    ax1.plot(dt_df["param_value"], dt_df["verify_ms"], marker="s", label="Verify Rule", linewidth=2)
    ax1.plot(dt_df["param_value"], dt_df["robust_ms"], marker="^", label="Robustness", linewidth=2)
    ax1.plot(dt_df["param_value"], dt_df["axp_ms"], marker="D", label="Abductive XAI", linewidth=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("DecisionTree max_depth")
    ax1.set_ylabel("Wall-clock Time (ms, log scale)")
    ax1.set_title("Depth Scaling: DecisionTreeClassifier (23 features)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend()

    ens_families = [
        ("RandomForest", "#2ca02c", "o"),
        ("GradientBoosting", "#ff7f0e", "s"),
        ("XGBoost", "#1f77b4", "D"),
    ]
    for fam, color, marker in ens_families:
        sub = df[df["family"] == fam]
        ax2.plot(
            sub["param_value"],
            sub["verify_ms"],
            marker=marker,
            color=color,
            linewidth=2,
            label=f"{fam} (Verify)",
        )
        ax2.plot(
            sub["param_value"],
            sub["axp_ms"],
            marker=marker,
            color=color,
            linestyle="--",
            alpha=0.65,
            label=f"{fam} (AXp)",
        )
    ax2.set_yscale("log")
    ax2.set_ylim(5, float(df["axp_ms"].max()) * 8.0)
    ax2.set_xlabel("Number of Trees (n_estimators, max_depth=3)")
    ax2.set_ylabel("Wall-clock Time (ms, log scale)")
    ax2.set_title("Ensemble Size Scaling: Verify vs. AXp")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, ncol=2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> pd.DataFrame:
    print("=" * 80)
    print(" FORMALGUARD-XAI SMT SCALING BENCHMARK (CREDIT DEFAULT, 23 FEATURES) ")
    print("=" * 80)

    train_df, test_df, domain = load_credit_data()
    X_train = train_df.drop(columns=["DEFAULT"])
    y_train = train_df["DEFAULT"]
    sample = test_df.drop(columns=["DEFAULT"]).iloc[0].to_dict()

    rows = []

    print("\n[1/2] Benchmarking DecisionTreeClassifier max_depth scaling...")
    for depth in (2, 4, 6, 8, 10, 12):
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        row = _benchmark_model("DecisionTree", "max_depth", depth, clf, domain, sample)
        rows.append(row)
        print(f"  depth={depth:>2} | compile={row['compile_ms']:>6.1f}ms | "
              f"verify={row['verify_ms']:>7.1f}ms ({row['verify_status']}) | "
              f"axp={row['axp_ms']:>7.1f}ms (k={row['axp_size']}, min={row['axp_minimal']})")

    print("\n[2/2] Benchmarking Ensemble n_estimators scaling (max_depth=3)...")
    for n_est in (1, 5, 10, 15, 25, 40):
        specs = [
            ("RandomForest", RandomForestClassifier(n_estimators=n_est, max_depth=3, random_state=42)),
            ("GradientBoosting", GradientBoostingClassifier(n_estimators=n_est, max_depth=3, random_state=42)),
            ("XGBoost", xgb.XGBClassifier(n_estimators=n_est, max_depth=3, learning_rate=0.1, random_state=42)),
        ]
        for fam, clf in specs:
            clf.fit(X_train, y_train)
            row = _benchmark_model(fam, "n_estimators", n_est, clf, domain, sample)
            rows.append(row)
            print(f"  {fam:<16} n={n_est:>2} | compile={row['compile_ms']:>7.1f}ms | "
                  f"verify={row['verify_ms']:>7.1f}ms ({row['verify_status']}) | "
                  f"axp={row['axp_ms']:>8.1f}ms (min={row['axp_minimal']})")

    out_df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "scaling_results.csv"
    plot_path = RESULTS_DIR / "scaling_plot.png"
    out_df.to_csv(csv_path, index=False)
    save_scaling_plot(out_df, plot_path)

    print(f"\nSaved scaling results -> {csv_path} & {plot_path}")
    return out_df


if __name__ == "__main__":
    main()
