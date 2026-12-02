# FormalGuard-XAI Blueprint

## 1. Core SMT Formulation
Every verification and explanation query reduces to a unified SMT satisfiability problem:

```text
D ∧ M ∧ ¬P
```

- **`M` (Model Logic)**: Exact symbolic translation of fitted tree-based classifiers (`DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`) over Z3 variables.
- **`D` (Domain Constraints)**: Valid numerical types (`real`, `int`, `bool`) and explicit lower/upper feature bounds (`low <= x <= high`), augmented with optional scenario constraints (`D_scenario`) or relational copies (`fresh_copy()`).
- **`P` (Target Property)**: Global safety invariants, local robustness balls, or prediction invariance under missing features.
- **`unsat`**: No valid counterexample exists; property **`P` is mathematically PROVED** inside `D`.
- **`sat`**: A concrete violating assignment was synthesized by Z3.

---

## 2. Numerical Precision & Replay Soundness (`float32` vs Exact Rationals)
Tree libraries (`scikit-learn` and `XGBoost`) evaluate split comparisons using IEEE-754 `float32` inputs, whereas Z3 reasons over exact rational numbers (`Real`). If a solver counterexample lies extraordinarily close to a tree split threshold (`x == threshold` or within ~1 ULP), Z3 and the underlying runtime may disagree.

To eliminate false counterexamples:
1. Every `sat` assignment returned by Z3 passes through `replay(model, enc, sample)` in `src/formalguard/replay.py`.
2. Predictions are verified against the exact float32-cast runtime prediction of `enc.model`.
3. Outcomes follow a strict 4-valued status semantics:
   - **`PROVED`**: Z3 returned `unsat`.
   - **`VIOLATED`**: Z3 returned `sat` **and** `replay()` confirmed the counterexample violates `P` on the original model.
   - **`UNCERTAIN`**: Z3 returned `sat`, **but** `replay()` shows float32 rounding disagrees with the violation (never falsely reported as `VIOLATED`).
   - **`UNKNOWN`**: Z3 timed out or returned unknown.

---

## 3. Verification & Explanation Modalities
- **Global Safety Rules (`verify`)**: For all `x ∈ D`, `given(x) => always(x)`.
- **Local Perturbation Robustness (`verify_robustness`)**: Fixes unmentioned features and constrains perturbed features to `[x_i - eps_i, x_i + eps_i]`; checks whether `output != orig` (or reaches `target`).
- **Relational Properties (`enc.fresh_copy`)**: Clones model variables (`x` and `x'`) sharing identical weights for counterfactual fairness (`SEX=1` vs `SEX=2` with all else equal) or monotonicity guarantees.
- **Subset-Minimal Abductive Explanation (`abductive_explanation`)**: Deletion-based algorithm using Z3 activation flags (`__fix__<feature>`) to reuse solver state incrementally:
  ```text
  S = all_features
  for f in order:
      candidate = S - {f}
      if unsat(D ∧ fix(candidate) ∧ M ∧ prediction != original_class):
          S = candidate
  return S
  ```
  - Guarantees **formal sufficiency** (`check_sufficient(enc, x, S) == PROVED`) and **subset minimality** (removing any `f ∈ S` breaks invariance).
  - Note: Subset-minimal does not imply global minimum cardinality; removal `order` selects among minimal subsets.

---

## 4. Domain Modeling Boundaries: Box vs. Relational Constraints
Currently, `Domain` defines a **hyper-rectangular (box) domain**: each feature is bounded independently (`low <= x <= high`), without cross-feature invariants.

- **Practically Unrealistic vs. "False" Counterexamples**: In datasets with geometric or derived formulas (e.g., *Breast Cancer Wisconsin*, where Z3 can synthesize `mean radius = 28.0`, `mean area = 143.5`, and `worst radius = 8.0 < mean radius`), Z3 is faithfully satisfying $D$ rather than malfunctioning, and `replay()` confirms the model truly emits the violating label at that point. The counterexample is **not solver-erroneous**, but **practically unrealistic** because domain coupling is absent from $D$.
- **Implication for Case-Study Design**: The UCI Credit Card Default benchmark was chosen because its 23 financial/repayment features lack rigid deterministic algebraic identities across columns, keeping certified counterexamples realistic within box bounds.
- **Over-Tightening Risk & Soundness Scope**: A `PROVED` verdict holds strictly within the declared domain $D$. Adding overly rigid relational equations (e.g., assuming biological cells are exact circles `area == pi * r^2`) narrows $D$ artificially, hiding real model failures and weakening `PROVED` claims. Every cross-feature constraint should carry an explicit source or rationale (`note`).

### Cross-Feature Constraint Taxonomy & Z3 Feasibility
| Relationship Class | Example | Z3 Solver Cost & Strategy |
|---|---|---|
| Linear inequalities | `worst_radius >= mean_radius` | Cheap and fast; almost zero solver overhead. |
| Linear sums / differences | `systolic > diastolic` | Cheap and fast (`LIRA` / `LIA`). |
| Exact linear derived features | Derived weighted sum of inputs | Fast and exact in linear arithmetic. |
| Nonlinear algebraic formulas | `area ≈ pi * r^2` | Supported in Z3 nonlinear theories, but significantly slower and prone to `UNKNOWN` timeouts; prefer conservative linear envelopes when exactness is unnecessary. |
| Loose statistical correlations | Age vs. pregnancy count | Cannot be encoded as strict equations; approximate conservatively with explicit domain ranges and document via `note`. |

### Planned Research Extensions
1. **`Domain.add_constraint(fn, note=...)` Propagation**: Write relational invariants once with provenance `note`s so they propagate automatically into `verify`, `verify_robustness`, `abductive_explanation`, `fresh_copy()` (e.g., monotonicity proofs), and `report.py` output.
2. **Nonlinear SMT Latency Evaluation**: Measure solver runtime and `UNKNOWN` timeout behavior when adding nonlinear domain invariants.
3. **Counterexample Realism Diagnostics**: Investigate proximity scoring against the empirical training distribution so verification reports warn auditors when a `sat` counterexample is out-of-distribution.

---

## 5. Supported Models & Scope (`Single-Output Classification Only`)
FormalGuard-XAI currently compiles **4 tree-based model families** (`DecisionTree`, `RandomForest` / `ExtraTrees`, `GradientBoosting`, `XGBoost`) strictly for **classification over numerical/boolean features**:

| Model | Compiler Module | Implementation Semantics |
|---|---|---|
| `DecisionTreeClassifier` | `compiler/decision_tree.py` | `x <= threshold`, exact class index at leaf |
| `RandomForestClassifier` / `ExtraTreesClassifier` | `compiler/random_forest.py` | Soft voting (`sum(leaf_probs)` + `z3_argmax`) |
| `GradientBoostingClassifier` | `compiler/gradient_boosting.py` | Constant `init` + `learning_rate * sum(trees)` |
| `XGBClassifier` (XGBoost) | `compiler/xgboost.py` | Strict `< threshold`, float32 split casts, logit/logitraw/softmax margins |
| LightGBM / CatBoost | *Future extension* | Not yet implemented |
| Categorical splits & Regression | *Future extension* | Numerical features & classification only |

---

## 6. Milestones
1. Repo setup & baseline datasets — **Completed**
2. Decision Tree compiler + fidelity suite — **Completed**
3. Verifier (global safety, robustness, float32 replay verification) — **Completed**
4. Explainer (incremental abductive minimal explanations, sufficiency checks) — **Completed**
5. Tree Ensembles (`RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`) — **Completed**
6. Quantitative evaluation: Cross-model audit & Top-k SHAP vs. certified abductive XAI (`experiments/credit_default/`) — **Completed**
7. Research polish: Scaling benchmarks (`experiments/benchmarks/`), Streamlit demo (`app.py`), CI, & publication docs — **Completed**
