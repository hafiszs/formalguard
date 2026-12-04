# FormalGuard-XAI blueprint

## 1. Core SMT formulation

Every verification and explanation query reduces to a unified SMT satisfiability problem:

```text
D ∧ M ∧ ¬P
```

- `M` (model logic): exact symbolic translation of fitted tree-based classifiers (`DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`) over Z3 variables.
- `D` (domain constraints): valid numerical types (`real`, `int`, `bool`) and explicit lower/upper feature bounds (`low <= x <= high`), augmented with optional scenario constraints (`D_scenario`) or relational copies (`fresh_copy()`).
- `P` (target property): global safety invariants, local robustness balls, or prediction invariance under missing features.
- `unsat`: no valid counterexample exists; property `P` is proved across `D`.
- `sat`: Z3 found a concrete violating assignment.

## 2. Numerical precision and replay soundness (`float32` vs. exact rationals)

Tree libraries (`scikit-learn` and `XGBoost`) evaluate split comparisons with IEEE-754 `float32` inputs, whereas Z3 reasons over exact rational numbers (`Real`). If a solver counterexample lies very close to a tree split threshold (`x == threshold` or within ~1 ULP), Z3 and the underlying runtime may disagree.

To eliminate false counterexamples:

1. Every `sat` assignment returned by Z3 passes through `replay(model, enc, sample)` in `src/formalguard/replay.py`.
2. Predictions are checked against the `float32`-cast runtime prediction of `enc.model`.
3. Outcomes use a four-valued status:
   - `PROVED`: Z3 returned `unsat`.
   - `VIOLATED`: Z3 returned `sat` and `replay()` confirmed the counterexample violates `P` on the original model.
   - `UNCERTAIN`: Z3 returned `sat`, but `replay()` shows `float32` rounding disagrees with the violation, so it is never reported as `VIOLATED`.
   - `UNKNOWN`: Z3 timed out or returned unknown.

## 3. Verification and explanation modalities

- Global safety rules (`verify`): checks that for all `x ∈ D`, `given(x) => always(x)`.
- Local perturbation robustness (`verify_robustness`): fixes unmentioned features, constrains perturbed features to `[x_i - eps_i, x_i + eps_i]`, and checks whether `output != orig` (or reaches `target`).
- Relational properties (`enc.fresh_copy`): clones model variables (`x` and `x'`) with identical weights for counterfactual fairness (`SEX=1` vs. `SEX=2` with all else equal) or monotonicity checks.
- Subset-minimal abductive explanation (`abductive_explanation`): deletion-based algorithm using Z3 activation flags (`__fix__<feature>`) to reuse solver state incrementally:
  ```text
  S = all_features
  for f in order:
      candidate = S - {f}
      if unsat(D ∧ fix(candidate) ∧ M ∧ prediction != original_class):
          S = candidate
  return S
  ```
  This guarantees formal sufficiency (`check_sufficient(enc, x, S) == PROVED`) and subset minimality (removing any `f ∈ S` breaks invariance). Subset-minimal does not imply global minimum cardinality; removal `order` selects among minimal subsets.

## 4. Domain modeling boundaries: box vs. relational constraints

`Domain` currently defines a hyper-rectangular (box) domain where each feature is bounded independently (`low <= x <= high`), without cross-feature invariants.

- Unrealistic counterexamples on coupled features: in datasets with geometric or derived formulas (for example, Breast Cancer Wisconsin, where Z3 can synthesize `mean radius = 28.0`, `mean area = 143.5`, and `worst radius = 8.0 < mean radius`), Z3 is following $D$, and `replay()` confirms the model really emits the violating label at that point. The counterexample is valid under the box bounds, yet unrealistic in practice because domain coupling is absent from $D$.
- Case-study design choice: the empirical study uses UCI Credit Card Default because its 23 financial and repayment features lack rigid deterministic algebraic identities across columns, keeping certified counterexamples realistic within box bounds.
- Over-tightening risk and soundness scope: a `PROVED` verdict holds strictly within the declared domain $D$. Adding overly rigid relational equations (such as assuming biological cells are exact circles `area == pi * r^2`) narrows $D$ artificially, which can hide real model failures and weaken `PROVED` claims. Every cross-feature constraint should carry an explicit source or rationale (`note`).

### Cross-feature constraint taxonomy and Z3 feasibility

| Relationship class | Example | Z3 solver cost and strategy |
|---|---|---|
| Linear inequalities | `worst_radius >= mean_radius` | Cheap and fast; almost zero solver overhead. |
| Linear sums / differences | `systolic > diastolic` | Cheap and fast (`LIRA` / `LIA`). |
| Exact linear derived features | Derived weighted sum of inputs | Fast and exact in linear arithmetic. |
| Nonlinear algebraic formulas | `area ≈ pi * r^2` | Supported in Z3 nonlinear theories, but slower and prone to `UNKNOWN` timeouts; prefer conservative linear envelopes when exactness is unnecessary. |
| Loose statistical correlations | Age vs. pregnancy count | Cannot be encoded as strict equations; approximate conservatively with explicit domain ranges and document via `note`. |

### Planned research extensions

1. `Domain.add_constraint(fn, note=...)` propagation: declare relational invariants once with provenance `note`s so they propagate automatically into `verify`, `verify_robustness`, `abductive_explanation`, `fresh_copy()` (for monotonicity proofs), and `report.py` output.
2. Nonlinear SMT latency evaluation: measure solver runtime and `UNKNOWN` timeout behavior when adding nonlinear domain invariants.
3. Counterexample realism diagnostics: investigate proximity scoring against the empirical training distribution so verification reports warn auditors when a `sat` counterexample is out of distribution.

## 5. Supported models and scope (single-output classification only)

FormalGuard-XAI currently compiles four tree-based model families (`DecisionTree`, `RandomForest` / `ExtraTrees`, `GradientBoosting`, `XGBoost`) strictly for classification over numerical and boolean features:

| Model | Compiler module | Implementation semantics |
|---|---|---|
| `DecisionTreeClassifier` | `compiler/decision_tree.py` | `x <= threshold`, exact class index at leaf |
| `RandomForestClassifier` / `ExtraTreesClassifier` | `compiler/random_forest.py` | Soft voting (`sum(leaf_probs)` + `z3_argmax`) |
| `GradientBoostingClassifier` | `compiler/gradient_boosting.py` | Constant `init` + `learning_rate * sum(trees)` |
| `XGBClassifier` (XGBoost) | `compiler/xgboost.py` | Strict `< threshold`, `float32` split casts, logit/logitraw/softmax margins |
| LightGBM / CatBoost | Future extension | Not yet implemented |
| Categorical splits & Regression | Future extension | Numerical features and classification only |

## 6. Milestones

All seven planned milestones are completed:

1. Repo setup and baseline datasets
2. Decision Tree compiler and fidelity suite
3. Verifier (global safety, robustness, `float32` replay verification)
4. Explainer (incremental abductive minimal explanations, sufficiency checks)
5. Tree ensembles (`RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`)
6. Quantitative evaluation: cross-model audit and Top-k SHAP vs. certified abductive XAI (`experiments/credit_default/`)
7. Research polish: scaling benchmarks (`experiments/benchmarks/`), Streamlit demo (`app.py`), CI, and documentation
