# FormalGuard-XAI empirical experiments

Reproducible evaluations and SMT scaling benchmarks accompanying FormalGuard-XAI.

## 1. Credit Card Default case study ([`credit_default/`](credit_default/README.md))

End-to-end formal audit on the UCI Default of Credit Card Clients dataset (30,000 clients, 23 integer features; 80/20 stratified train/holdout split):

- Data dictionary, domain semantics, and script guide: [`credit_default/README.md`](credit_default/README.md)
- Cross-model audit ([`02_cross_model_audit.py`](credit_default/02_cross_model_audit.py)): audits `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` on delinquency rules, counterfactual `SEX` fairness (`fresh_copy()`), `PAY_AMT1` robustness, and AXp size, writing results to [`credit_default/results/cross_model_audit.csv`](credit_default/results/cross_model_audit.csv).
- SHAP vs. formal AXp ([`03_shap_vs_formal.py`](credit_default/03_shap_vs_formal.py)): runs `check_sufficient` on Top-$k$ `shap.TreeExplainer` features vs. `abductive_explanation` across 100 stratified holdout clients, saving outputs to [`credit_default/results/shap_vs_formal_summary.csv`](credit_default/results/shap_vs_formal_summary.csv) and [`credit_default/results/shap_vs_formal.png`](credit_default/results/shap_vs_formal.png).
- Interactive notebook ([`case_study.ipynb`](credit_default/case_study.ipynb)): executed notebook with rendered tables, counterexamples, and comparison figures.

## 2. SMT scaling benchmarks ([`benchmarks/scaling.py`](benchmarks/scaling.py))

Measures wall-clock latency (`compile_ms`, `verify_ms`, `robust_ms`, `axp_ms`), solver verdicts, and explanation minimality across the 23-feature Credit Default domain:

- Single-tree depth sweep: `DecisionTreeClassifier` across `max_depth` $\in \{2, 4, 6, 8, 10, 12\}$.
- Ensemble size sweep (`max_depth=3`): `RandomForestClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` across `n_estimators` $\in \{1, 5, 10, 15, 25, 40\}$.
- Outputs: [`benchmarks/results/scaling_results.csv`](benchmarks/results/scaling_results.csv) and [`benchmarks/results/scaling_plot.png`](benchmarks/results/scaling_plot.png).

## Running all experiments

Pretrained models and cleaned CSVs are already included in `credit_default/`. Run all evaluations from the repository root:

```bash
# Run cross-model audit, SHAP vs. AXp study, and scaling benchmarks
make experiments
```

Or run individual scripts manually:

```bash
python experiments/credit_default/02_cross_model_audit.py
python experiments/credit_default/03_shap_vs_formal.py
python experiments/benchmarks/scaling.py
```

See also: [repository overview](../README.md), [Credit Default guide](credit_default/README.md), [examples](../examples/README.md), and [technical blueprint](../docs/BLUEPRINT.md).
