# FormalGuard-XAI Quickstart Examples

Self-contained scripts using built-in/synthetic data (no external downloads required), ordered from single trees to ensembles.

## Scripts (Recommended Order)

| Script | Dataset & Models | Concepts Demonstrated |
|---|---|---|
| [`01_basic_rules.py`](01_basic_rules.py) | Synthetic claim approval (`signature`, `score`), `DecisionTreeClassifier` | Defining `Domain` bounds + auditor notes, global safety `verify`, local `verify_robustness`, subset-minimal `abductive_explanation`, and `check_sufficient`. |
| [`02_tree_ensembles.py`](02_tree_ensembles.py) | Built-in `iris` and `breast_cancer` (`RandomForestClassifier`, `GradientBoostingClassifier`, `XGBClassifier`) | Multiclass soft voting compilation, additive margin stages, local $\ell_\infty$ robustness, and formal ensemble explanations. |

## How to Run

Run from the repository root after installing the package (`pip install -e ".[all]"`):

```bash
python examples/01_basic_rules.py
python examples/02_tree_ensembles.py
```

Both scripts print formatted verification statuses (`PROVED` / `VIOLATED`), certified counterexamples when rules fail, and subset-minimal locking features from `abductive_explanation`.

---

**Navigation:** [Repository Overview (Root)](../README.md) · [Core Library](../src/formalguard/README.md) · [API Reference](../docs/API_REFERENCE.md) · [Empirical Experiments](../experiments/README.md)
