# FormalGuard-XAI Empirical Experiments

Reproducible empirical evaluations and SMT scaling benchmarks accompanying **FormalGuard-XAI**.

---

## 1. Credit Card Default Case Study ([`credit_default/`](credit_default/README.md))

End-to-end formal audit on the **UCI Default of Credit Card Clients** dataset (30,000 clients, 23 integer features; 80/20 stratified train/holdout split):

- **Data Dictionary, Domain Semantics & Script Guide:** [`credit_default/README.md`](credit_default/README.md)
- **Cross-Model Audit ([`02_cross_model_audit.py`](credit_default/02_cross_model_audit.py)):** Uniform audit across `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` on delinquency rules, counterfactual `SEX` fairness (`fresh_copy()`), `PAY_AMT1` robustness, and AXp size $\rightarrow$ [`credit_default/results/cross_model_audit.csv`](credit_default/results/cross_model_audit.csv).
- **SHAP vs. Formal AXp ([`03_shap_vs_formal.py`](credit_default/03_shap_vs_formal.py)):** Quantitative sufficiency check (`check_sufficient`) of Top-$k$ `shap.TreeExplainer` features vs. `abductive_explanation` across 100 stratified holdout clients $\rightarrow$ [`credit_default/results/shap_vs_formal_summary.csv`](credit_default/results/shap_vs_formal_summary.csv) & [`credit_default/results/shap_vs_formal.png`](credit_default/results/shap_vs_formal.png).
- **Interactive Notebook ([`case_study.ipynb`](credit_default/case_study.ipynb)):** Executed showcase notebook with rendered tables, counterexamples, and comparison figures.

---

## 2. SMT Scaling Benchmarks ([`benchmarks/scaling.py`](benchmarks/scaling.py))

Measures wall-clock latency (`compile_ms`, `verify_ms`, `robust_ms`, `axp_ms`), solver verdicts, and explanation minimality across the 23-feature Credit Default domain:

- **Single-Tree Depth Sweep:** `DecisionTreeClassifier` across `max_depth` $\in \{2, 4, 6, 8, 10, 12\}$.
- **Ensemble Size Sweep (`max_depth=3`):** `RandomForestClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` across `n_estimators` $\in \{1, 5, 10, 15, 25, 40\}$.
- **Outputs:** [`benchmarks/results/scaling_results.csv`](benchmarks/results/scaling_results.csv) and [`benchmarks/results/scaling_plot.png`](benchmarks/results/scaling_plot.png).

---

## Running All Experiments

Pretrained models and cleaned CSVs are already included in `credit_default/`. Run all evaluations from the repository root:

```bash
# Run cross-model audit, SHAP vs. AXp study, and scaling benchmarks
make experiments
```

Or execute individual tracks manually:

```bash
python experiments/credit_default/02_cross_model_audit.py
python experiments/credit_default/03_shap_vs_formal.py
python experiments/benchmarks/scaling.py
```

---

**Navigation:** [Repository Overview (Root)](../README.md) · [Credit Default Guide](credit_default/README.md) · [Examples](../examples/README.md) · [Technical Blueprint](../docs/BLUEPRINT.md)
