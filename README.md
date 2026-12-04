# FormalGuard-XAI

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Solver: Z3 SMT](https://img.shields.io/badge/solver-Z3%20SMT-orange.svg)](https://github.com/Z3Prover/z3)

FormalGuard-XAI is a Python library for formal verification and subset-minimal abductive explanations (Formal XAI) of tree-based classifiers using the Z3 SMT solver. It checks global safety rules, counterfactual fairness, and local adversarial robustness.

To try the interactive web demo, run `streamlit run app.py` or `docker compose up demo` (ready for Streamlit Community Cloud; includes four tabs for `verify`, `fresh_copy`, `verify_robustness`, and `abductive_explanation` vs. SHAP plus an on-demand `Dataset & Feature Guide` modal), or inspect [`experiments/credit_default/case_study.ipynb`](experiments/credit_default/case_study.ipynb).

## Core concepts and capabilities

Standard ML evaluation checks accuracy on finite test samples, and attribution methods such as SHAP assign heuristic feature weights without formal guarantees. FormalGuard-XAI translates trained classifiers into exact quantifier-free Z3 formulas over `Real`, `Int`, and `Bool` domains so properties can be checked across the full input space:

| Capability | What it checks | API |
|---|---|---|
| Exact tree-to-Z3 compilers | Preserves split inequalities (`<=` vs. `<`), soft-voting margins, base priors, and `numpy.argmax` tie-breaking across `DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, and `XGBoost`. | `compile_model`, [`compiler/`](src/formalguard/README.md) |
| Refutation verification | Encodes model $M$ and safety property $P$ over domain $D$. An `unsat` verdict proves $P$ across 100% of $D$. | $D \land M \land \neg P$ via `verify` |
| Fairness and local robustness | Checks counterfactual demographic invariance across cloned symbolic networks and $\ell_\infty$-ball stability around a specific client. | `fresh_copy`, `verify_robustness` |
| Subset-minimal abductive XAI | Uses incremental Z3 activation assumptions to compute a minimal feature subset that locks a prediction across all of $D$, and checks whether candidate explanations such as SHAP are sufficient. | `abductive_explanation`, `check_sufficient` |
| Float32 replay soundness | Re-evaluates every Z3 `sat` counterexample on the original `float32` runtime before reporting `VIOLATED`, isolating numeric boundary discrepancies as `UNCERTAIN`. | [`replay.py`](src/formalguard/replay.py) |

See the [technical blueprint](docs/BLUEPRINT.md) for the mathematical formulation, deletion algorithm, and box-domain assumptions.

## Architecture and soundness pipeline

Every verification and explanation query reduces to checking unsatisfiability of $D \land M \land \neg P$:

```mermaid
flowchart LR
    D["Domain (D)\nTypes, Bounds & Notes"] --> COMP["Tree-to-Z3 Compiler\n(DT, RF, ET, GB, XGBoost)"]
    COMP --> ENC["Encoding (M)\nInputs, Z3 Output, Model"]
    ENC --> Q["Z3 Query: D ∧ M ∧ ¬P\n(verify / robustness / AXp / fresh_copy)"]
    Q -- "unsat" --> PROVED["PROVED\n(Mathematically Guaranteed)"]
    Q -- "unknown / timeout" --> UNK["UNKNOWN"]
    Q -- "sat (candidate x*)" --> REP["Float32 Replay Check\nZ3 vs. Original Runtime"]
    REP -- "agree" --> VIOL["VIOLATED\n(Certified Counterexample)"]
    REP -- "disagree (float32 boundary)" --> UNC["UNCERTAIN\n(No False Positive)"]
```

## Quickstart

```bash
pip install -e ".[all]"
pytest -v
```

```python
import z3
from formalguard import (
    Domain,
    abductive_explanation,
    check_sufficient,
    compile_model,
    verify,
    verify_robustness,
)

# 1. Define explicit feature domain and compile tree-based classifier
domain = Domain.from_dataframe(X_train)
enc = compile_model(clf, domain)

# 2. Global safety verification (D ∧ M ∧ ¬P)
res = verify(
    enc,
    given=lambda x: z3.And(x["PAY_0"] >= 3, x["PAY_2"] >= 3),
    always=lambda x: enc.predicts(1),
)
print(res.status, res.counterexample)

# 3. Local evasion robustness within epsilon radius
rob = verify_robustness(enc, sample, epsilon={"PAY_AMT1": 5000})

# 4. Subset-minimal abductive explanation & heuristic sufficiency check
exp = abductive_explanation(enc, sample)
suff = check_sufficient(enc, sample, features=["LIMIT_BAL", "AGE", "BILL_AMT1"])
```

Runnable scripts live in [`examples/`](examples/README.md). Full function signatures, parameters, return types, and relational property recipes are in the [API reference](docs/API_REFERENCE.md).

## Repository structure

| Path | Role | Contents and guide |
|---|---|---|
| [`src/formalguard/`](src/formalguard/README.md) | Core Python library | Domain bounds, Z3 tree compilers (`compiler/`), verification, abductive XAI, `float32` replay, and reporting ([module map](src/formalguard/README.md)) |
| [`docs/`](docs/API_REFERENCE.md) | Reference and theory | [API reference](docs/API_REFERENCE.md) (all 20 public exports) and [technical blueprint](docs/BLUEPRINT.md) |
| [`examples/`](examples/README.md) | Quickstart scripts | Self-contained demos for single trees (`01_basic_rules.py`) and ensembles (`02_tree_ensembles.py`) |
| [`experiments/`](experiments/README.md) | Empirical evaluations | [UCI Credit Card Default study](experiments/credit_default/README.md) (23-feature data card, scripts, `case_study.ipynb`) and [SMT scaling benchmarks](experiments/benchmarks/scaling.py) |
| [`tests/`](tests/README.md) | Verification suite | 72 unit, threshold-fidelity, replay, and smoke tests ([test guide](tests/README.md)) |
| [`app.py`](app.py) | Interactive Streamlit UI | 4 interactive audit tabs plus an on-demand `Dataset & Feature Guide` modal |

## Supported models and current scope

FormalGuard-XAI currently supports single-output classification for four tree-based model families (`DecisionTree`, `RandomForest` / `ExtraTrees`, `GradientBoosting`, and `XGBoost`) over numeric (`real`, `int`) and `bool` features:

| Compiler family | Supported estimators | Module | Semantics preserved |
|---|---|---|---|
| Single decision tree | `DecisionTreeClassifier` | `formalguard.compiler.decision_tree` | `x <= threshold`, exact leaf `argmax` |
| Bagging / random forest | `RandomForestClassifier`, `ExtraTreesClassifier` | `formalguard.compiler.random_forest` | Soft voting over leaf class probabilities + `z3_argmax` |
| Gradient boosting (sklearn) | `GradientBoostingClassifier` | `formalguard.compiler.gradient_boosting` | Constant init prior + scaled additive stage trees |
| XGBoost classifier | `XGBClassifier` | `formalguard.compiler.xgboost` | Strict `x < threshold`, `float32` split casts, logit/logitraw/softmax margins |

> [!NOTE]
> Regression estimators, neural/linear/kernel models, `LightGBM`, `CatBoost`, and native categorical splits are not supported in this release. Unsupported estimators raise `NotImplementedError`, and non-numeric columns raise `TypeError`.

## Empirical case study: UCI Credit Card Default ($n = 30{,}000$, $d = 23$)

The scripts, data dictionary, and datasets are in [`experiments/credit_default/`](experiments/credit_default/README.md). All four classifiers were trained on a stratified 80/20 split (24,000 train, 6,000 holdout).

### 1. Cross-model formal audit: high accuracy vs. safety and fairness

| Model | Holdout Acc | ROC-AUC | Rule A (`>=3mo` Delay $\Rightarrow$ Default) | Rule B (`>=4mo` & `PAY_AMT1==0`) | Gender Fairness (`SEX` $1 \leftrightarrow 2$) | Robustness (`PAY_AMT1` $\pm 5{,}000$) | Minimal AXp Size |
|---|---:|---:|:---:|:---:|:---:|:---:|---:|
| `DecisionTreeClassifier` | 0.8172 | 0.7423 | `VIOLATED` (103.9 ms) | `VIOLATED` (35.3 ms) | `PROVED` (52.1 ms) | `PROVED` (35.8 ms) | 4 / 23 |
| `RandomForestClassifier` | 0.8043 | 0.7623 | `VIOLATED` (55.1 ms) | `VIOLATED` (60.8 ms) | `VIOLATED` (221.2 ms) | `PROVED` (53.1 ms) | 10 / 23 |
| `GradientBoostingClassifier` | 0.8182 | 0.7635 | `VIOLATED` (21.4 ms) | `VIOLATED` (29.8 ms) | `PROVED` (16.8 ms) | `PROVED` (34.1 ms) | 6 / 23 |
| `XGBClassifier` | 0.8192 | 0.7641 | `VIOLATED` (29.5 ms) | `VIOLATED` (28.2 ms) | `PROVED` (17.2 ms) | `PROVED` (26.3 ms) | 7 / 23 |

The highest-accuracy model (`XGBClassifier`, 0.8192) still violates both delinquency compliance rules: Z3 produces severe-delay profiles that the model predicts as `PAID`. In `RandomForestClassifier`, flipping `SEX` alone can reverse the credit decision (`VIOLATED`), while Z3 proved gender invariance across the full domain (`PROVED`) for `XGBoost`, `GradientBoosting`, and `DecisionTree`.

### 2. Heuristic explanations (SHAP) vs. certified abductive explanations ($N = 100$)

Across 100 stratified holdout clients (50 predicted `DEFAULT`, 50 predicted `PAID`) on `XGBClassifier`, we tested whether fixing the Top-$k$ features ranked by `shap.TreeExplainer` guarantees prediction invariance (`check_sufficient`):

| Explanation Method | Avg Features | Formally Sufficient (`PROVED`) | Violated (`VIOLATED`) | Insufficiency / Failure Rate |
|---|---:|---:|---:|---:|
| SHAP Top-1 | 1.00 | 46 / 100 | 54 / 100 | 54.0% |
| SHAP Top-3 | 3.00 | 50 / 100 | 50 / 100 | 50.0% |
| SHAP Top-5 | 5.00 | 50 / 100 | 50 / 100 | 50.0% |
| SHAP Top-7 | 7.00 | 50 / 100 | 50 / 100 | 50.0% |
| SHAP Top-$\|AXp\|$ (equal budget) | 3.83 | 50 / 100 | 50 / 100 | 50.0% |
| FormalGuard AXp (ours) | 3.83 | 100 / 100 | 0 / 100 | 0.0% |

![SHAP Top-k Failure Rate vs FormalGuard Abductive Explanations](experiments/credit_default/results/shap_vs_formal.png)

Splitting the results by predicted class explains the 50% failure rate. Top-3 SHAP locks all 50 of the 50 favorable `PAID` predictions, whereas Top-7 SHAP and budget-matched SHAP Top-$|AXp|$ fail on all 50 of the 50 adverse `DEFAULT` predictions because they leave out conjunctive split guards (such as `EDUCATION` or `BILL_AMT1`) that let off-manifold leaf combinations flip the classification. By contrast, `abductive_explanation` certifies every explanation with 0% failure using a mean of 3.83 ± 2.31 features.

## SMT scaling benchmarks

Evaluated on the 23-feature Credit Default domain (`experiments/benchmarks/scaling.py`, `max_depth=3` for ensembles):

| Model / Scale | Compile (ms) | Verify Rule (ms) | Robustness (ms) | Abductive XAI (ms) | Minimal? |
|---|---:|---:|---:|---:|:---:|
| `DecisionTree` (`max_depth=4`) | 6.3 | 15.4 | 10.9 | 29.2 | Yes |
| `DecisionTree` (`max_depth=12`) | 155.6 | 379.4 | 389.0 | 62.4 | Yes |
| `RandomForest` (`n=15` trees) | 79.3 | 42.0 | 27.5 | 549.7 | Yes |
| `RandomForest` (`n=40` trees) | 312.2 | 117.6 | 66.3 | 2603.4 | Yes |
| `GradientBoosting` (`n=40` trees) | 99.2 | 49.2 | 42.1 | 654.7 | Yes |
| `XGBoost` (`n=40` trees) | 99.9 | 30.7 | 36.6 | 409.8 | Yes |

![FormalGuard-XAI SMT Scaling Benchmarks](experiments/benchmarks/results/scaling_plot.png)

Soft-voting `RandomForest` scales steeper in Z3 than binary additive trees because it sums normalized per-class leaf probabilities across every tree before applying `z3_argmax`.

## Running the demo, tests, and Docker

```bash
# Run unit and fidelity test suite (72 tests)
pytest -v

# Reproduce empirical tables and figures
make experiments

# Launch interactive Streamlit web application locally
streamlit run app.py

# Or run isolated services via Docker
docker compose run --rm test
docker compose up demo      # Streamlit UI at http://localhost:8501
docker compose up jupyter   # Jupyter Lab at http://localhost:8888
```

## System limitations and research roadmap

### Current limitations

1. Independent box domains (`low <= x <= high`). `Domain` constrains each input independently without encoding relationships across columns. On datasets with coupled measurements, such as Breast Cancer Wisconsin, Z3 can produce inputs like `mean radius = 28.0` alongside `mean area = 143.5` or `worst radius = 8.0 < mean radius`. Z3 is following $D$, and `replay()` confirms that the model really predicts the violating class at that point; the issue is that the input is unrealistic in practice because cross-feature invariants are omitted from $D$. A `PROVED` verdict holds strictly inside the declared domain $D$, so undeclared dependencies can yield unrealistic counterexamples, while overly tight rules (such as enforcing exact `area == pi * r^2` on non-circular biological shapes) shrink $D$, hide real failures, and weaken `PROVED` claims.
2. Four tree-based classification families only. This release supports single-output classification over `DecisionTreeClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` with numerical and boolean inputs. Regression tasks, native categorical splits, `LightGBM`, `CatBoost`, and non-tree models are out of scope.
3. No automated realism diagnostics and order-dependent AXp size. `format_result` does not yet warn when a `sat` counterexample lies far outside the training distribution. `abductive_explanation` certifies a subset-minimal explanation that depends on the feature removal `order` and does not guarantee global minimum cardinality.
4. Worst-case SMT scaling on massive ensembles. Exact encoding cost scales steeply as forest depth and estimator count grow into hundreds of trees, especially for soft-voting probability sums in `RandomForest`. Hard instances rely on per-query timeouts (`UNKNOWN` or sound, non-minimal explanations).

### Research roadmap

1. Add auditable cross-feature constraints (`Domain.add_constraint(fn, note=...)`) so invariants can be declared once with a mandatory source `note` and propagated automatically into `verify`, `verify_robustness`, `abductive_explanation`, `fresh_copy()` (for monotonicity and relational checks), and formatted reports.
2. Benchmark Z3 solver latency and `UNKNOWN` timeout rates across cheap linear inequalities (`worst >= mean`, `systolic > diastolic`), nonlinear equations (`area ≈ pi * r^2`), and conservative upper and lower bounds for loose statistical correlations (detailed in [`docs/BLUEPRINT.md`](docs/BLUEPRINT.md)).
3. Investigate distribution-distance diagnostics against training data so `format_result` can flag implausible out-of-distribution counterexamples.
4. Add `LightGBM` and `CatBoost` compilers, native categorical splits, bounded-error regression verification, optional minimum-cardinality AXp search, and tree pruning or abstraction for larger forests.

## Research context, author, and disclaimer

Author: [Hafizh Satria Buana](https://github.com/hafiszs). Released under the [MIT License](LICENSE).

FormalGuard-XAI was developed as a formal verification and explainability toolkit inspired by research on formal guarantees for machine learning and trustworthy data science. All datasets, models, and rules included in this repository are research demonstrations, not certified financial, credit underwriting, or clinical tools.
