# FormalGuard-XAI

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Solver: Z3 SMT](https://img.shields.io/badge/solver-Z3%20SMT-orange.svg)](https://github.com/Z3Prover/z3)

**FormalGuard-XAI** is a Python library for exact **formal safety verification**, **counterfactual fairness auditing**, **adversarial robustness certification**, and **subset-minimal abductive explanation (Formal XAI)** of tree-based machine learning models using the **Z3 SMT solver**.

> **Interactive Showcase:** Run `streamlit run app.py` or `docker compose up demo` (ready for Streamlit Community Cloud; 4 interactive tabs for `verify`, `fresh_copy`, `verify_robustness`, and `abductive_explanation` vs. SHAP + on-demand `Dataset & Feature Guide` modal), or inspect [`experiments/credit_default/case_study.ipynb`](experiments/credit_default/case_study.ipynb).

---

## Core Concepts & Capabilities

Conventional ML evaluation checks finite test samples, while attribution methods such as SHAP assign heuristic feature weights without formal guarantees. **FormalGuard-XAI** translates trained classifiers into exact Z3 quantifier-free formulas over `Real`, `Int`, and `Bool` domains to certify behavior across the *entire* input domain:

| Pillar | What It Solves | Core Mechanism / API |
|---|---|---|
| **Exact Tree-to-Z3 Compilers** | Preserves exact split inequalities (`<=` vs. `<`), soft-voting margins, base priors, and `numpy.argmax` tie-breaking across `DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, and `XGBoost`. | `compile_model`, [`compiler/`](src/formalguard/README.md) |
| **Refutation Verification** | Encodes model $M$ and safety property $P$ over domain $D$; **`unsat` mathematically proves $P$ across 100% of $D$**. | $D \land M \land \neg P$ via `verify` |
| **Fairness & Local Robustness** | Audits counterfactual demographic invariance across cloned symbolic networks and $\ell_\infty$-ball stability around specific clients. | `fresh_copy`, `verify_robustness` |
| **Subset-Minimal Abductive XAI** | Uses incremental Z3 activation assumptions to compute a minimal feature subset locking the prediction across all of $D$, and audits candidate explanations such as SHAP. | `abductive_explanation`, `check_sufficient` |
| **Float32 Replay Soundness** | Re-evaluates every Z3 `sat` counterexample on the original `float32` runtime before reporting `VIOLATED`, isolating numeric boundary discrepancies as `UNCERTAIN`. | [`replay.py`](src/formalguard/replay.py) |

For exact mathematical formulations, deletion-algorithm mechanics, and box-domain assumptions, see the [**Technical Blueprint**](docs/BLUEPRINT.md).

---

## Architecture & Soundness Pipeline

All verification and explanation queries reduce to checking unsatisfiability of $D \land M \land \neg P$:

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

---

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

Runnable quickstart scripts live in [`examples/`](examples/README.md). For full function signatures, parameters, return types, and relational property recipes, see the [**API Reference**](docs/API_REFERENCE.md).

---

## Repository Structure

Each top-level folder provides targeted documentation and local usage instructions:

| Path | Role | Contents & Guide |
|---|---|---|
| [`src/formalguard/`](src/formalguard/README.md) | Core Python library | Domain bounds, Z3 tree compilers (`compiler/`), verification, abductive XAI, `float32` replay, and reporting ([Module Map](src/formalguard/README.md)) |
| [`docs/`](docs/API_REFERENCE.md) | Reference & theory | [API Reference](docs/API_REFERENCE.md) (all 20 public exports) and [Technical Blueprint](docs/BLUEPRINT.md) |
| [`examples/`](examples/README.md) | Quickstart scripts | Self-contained demos for single trees (`01_basic_rules.py`) and ensembles (`02_tree_ensembles.py`) |
| [`experiments/`](experiments/README.md) | Empirical evaluations | [UCI Credit Card Default study](experiments/credit_default/README.md) (23-feature Data Card, scripts, `case_study.ipynb`) and [SMT scaling benchmarks](experiments/benchmarks/scaling.py) |
| [`tests/`](tests/README.md) | Verification suite | 72 unit, threshold-fidelity, replay, and smoke tests ([Test Guide](tests/README.md)) |
| [`app.py`](app.py) | Interactive Streamlit UI | 4 interactive audit tabs plus an on-demand `Dataset & Feature Guide` modal |

---

## Supported Models & Current Scope

FormalGuard-XAI currently targets **single-output classification only** across **4 compiled tree-based model families** (`DecisionTree`, `RandomForest` / `ExtraTrees`, `GradientBoosting`, and `XGBoost`) over numeric (`real`, `int`) and `bool` features:

| Compiler Family | Supported Estimator(s) | Module | Key Semantics Preserved |
|---|---|---|---|
| **Single Decision Tree** | `DecisionTreeClassifier` | `formalguard.compiler.decision_tree` | `x <= threshold`, exact leaf `argmax` |
| **Bagging / Random Forest** | `RandomForestClassifier`, `ExtraTreesClassifier` | `formalguard.compiler.random_forest` | Soft voting over leaf class probabilities + `z3_argmax` |
| **Gradient Boosting (sklearn)** | `GradientBoostingClassifier` | `formalguard.compiler.gradient_boosting` | Constant init prior + scaled additive stage trees |
| **XGBoost Classifier** | `XGBClassifier` | `formalguard.compiler.xgboost` | Strict `x < threshold`, `float32` split casts, logit/logitraw/softmax margins |

> [!NOTE]
> **Explicit Scope Boundary:** Regression estimators, neural/linear/kernel models, `LightGBM`, `CatBoost`, and native categorical splits are **not supported in the current release** (unsupported estimators raise `NotImplementedError`, and non-numeric columns raise `TypeError`).

---

## Empirical Case Study: UCI Credit Card Default ($n = 30{,}000$, $d = 23$)

Reproducible scripts, data dictionary, and datasets reside in [`experiments/credit_default/`](experiments/credit_default/README.md). All four classifiers were trained on a stratified 80/20 split (24,000 train / 6,000 holdout).

### 1. Cross-Model Formal Audit: High Accuracy $\neq$ Safety or Fairness

| Model | Holdout Acc | ROC-AUC | Rule A (`>=3mo` Delay $\Rightarrow$ Default) | Rule B (`>=4mo` & `PAY_AMT1==0`) | Gender Fairness (`SEX` $1 \leftrightarrow 2$) | Robustness (`PAY_AMT1` $\pm 5{,}000$) | Minimal AXp Size |
|---|---:|---:|:---:|:---:|:---:|:---:|---:|
| `DecisionTreeClassifier` | 0.8172 | 0.7423 | `VIOLATED` (103.9 ms) | `VIOLATED` (35.3 ms) | `PROVED` (52.1 ms) | `PROVED` (35.8 ms) | 4 / 23 |
| `RandomForestClassifier` | 0.8043 | 0.7623 | `VIOLATED` (55.1 ms) | `VIOLATED` (60.8 ms) | **`VIOLATED`** (221.2 ms) | `PROVED` (53.1 ms) | 10 / 23 |
| `GradientBoostingClassifier` | 0.8182 | 0.7635 | `VIOLATED` (21.4 ms) | `VIOLATED` (29.8 ms) | `PROVED` (16.8 ms) | `PROVED` (34.1 ms) | 6 / 23 |
| `XGBClassifier` | **0.8192** | **0.7641** | `VIOLATED` (29.5 ms) | `VIOLATED` (28.2 ms) | `PROVED` (17.2 ms) | `PROVED` (26.3 ms) | 7 / 23 |

**Key Findings:**
- Even the highest-accuracy model (`XGBClassifier`, 81.92%) violates common-sense delinquency compliance rules (Z3 synthesizes concrete severe-delay loophole profiles predicted as `PAID`).
- Z3 uncovered **counterfactual gender unfairness** (`VIOLATED`) in `RandomForestClassifier`—flipping `SEX` alone reverses the credit decision—while formally proving **100% domain-wide gender invariance** (`PROVED`) for `XGBoost`, `GradientBoosting`, and `DecisionTree`.

### 2. Heuristic Explanations (SHAP) vs. Certified Abductive Explanations (`N = 100`)

Across 100 stratified holdout clients (50 predicted `DEFAULT`, 50 predicted `PAID`) on `XGBClassifier`, we tested whether fixing the Top-$k$ features ranked by `shap.TreeExplainer` guarantees prediction invariance (`check_sufficient`):

| Explanation Method | Avg Features | Formally Sufficient (`PROVED`) | Violated (`VIOLATED`) | Insufficiency / Failure Rate |
|---|---:|---:|---:|---:|
| SHAP Top-1 | 1.00 | 46 / 100 | 54 / 100 | **54.0%** |
| SHAP Top-3 | 3.00 | 50 / 100 | 50 / 100 | **50.0%** |
| SHAP Top-5 | 5.00 | 50 / 100 | 50 / 100 | **50.0%** |
| SHAP Top-7 | 7.00 | 50 / 100 | 50 / 100 | **50.0%** |
| SHAP Top-$\|AXp\|$ (equal budget) | 3.83 | 50 / 100 | 50 / 100 | **50.0%** |
| **FormalGuard AXp (ours)** | **3.83** | **100 / 100** | **0 / 100** | **0.0%** |

![SHAP Top-k Failure Rate vs FormalGuard Abductive Explanations](experiments/credit_default/results/shap_vs_formal.png)

> **Critical Insight on Adverse Decisions:** Disaggregating by predicted class reveals an asymmetric failure mode: while Top-3 SHAP locks `50/50` (`100%`) of favorable `PAID` predictions, **Top-7 SHAP and budget-matched SHAP Top-$|AXp|$ fail on `50/50` (`100%`) of adverse `DEFAULT` predictions**—omitting conjunctive split guards (such as `EDUCATION` or `BILL_AMT1`) that allow off-manifold leaf combinations to reverse the classification. By contrast, `abductive_explanation` certifies every explanation with **0% failure** using a mean of `3.83 ± 2.31` features.

---

## SMT Scaling Benchmarks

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

*(Note: Soft-voting `RandomForest` scales steeper in Z3 than binary additive trees because it sums normalized per-class leaf probabilities across every tree before applying `z3_argmax`.)*

---

## Running the Demo, Tests & Docker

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

---

## System Limitations & Research Roadmap

### Current System Limitations

1. **Independent Box Domains (`low <= x <= high`) vs. Cross-Feature Dependencies**:
   `Domain` currently constrains each input independently without encoding relationships across columns. On datasets with coupled measurements (e.g., *Breast Cancer Wisconsin*, where Z3 can synthesize `mean radius = 28.0` alongside `mean area = 143.5` or `worst radius = 8.0 < mean radius`), Z3 is obeying $D$ rather than malfunctioning, and `replay()` confirms the model truly predicts the violating class there — meaning the counterexample is **not false**, but **practically unrealistic** because cross-feature invariants are omitted from $D$.
   > **Scope of `PROVED` Guarantees:** A `PROVED` verdict holds strictly inside the declared domain $D$, and $D$ is only as faithful as the domain knowledge encoded into it. Undeclared feature dependencies can yield unrealistic counterexamples, while overly tight rules (e.g., enforcing exact `area == pi * r^2` on imperfect biological shapes) shrink $D$, hide real failures, and weaken `PROVED` claims.
2. **Restricted to 4 Tree-Based Classification Families**:
   The current release supports only single-output classification over `DecisionTreeClassifier`, `RandomForestClassifier`/`ExtraTreesClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` with numerical/boolean inputs. Regression tasks, native categorical splits, `LightGBM`, `CatBoost`, and non-tree models are out of scope.
3. **No Automated Realism Diagnostics & Order-Dependent AXp Size**:
   `format_result` does not yet warn when a `sat` counterexample lies far outside the empirical training distribution, and `abductive_explanation` certifies **subset-minimal** explanations (sensitive to feature removal `order`) rather than guaranteeing global minimum cardinality.
4. **Worst-Case SMT Scaling on Massive Ensembles**:
   Exact encoding complexity scales steeply when forest depth and estimator count grow into hundreds of trees (especially soft-voting probability sums in `RandomForest`), falling back to per-query timeouts (`UNKNOWN` / sound non-minimal explanations) on intractable instances.

### Research & Development Roadmap

1. **Auditable Cross-Feature Constraints (`Domain.add_constraint(fn, note=...)`)**:
   Future versions will let users declare cross-feature invariants once alongside mandatory justification `note`s, automatically propagating them into `verify`, `verify_robustness`, `abductive_explanation`, `fresh_copy()` (for monotonicity/relational checks), and formatted reports.
2. **Constraint Taxonomy & Nonlinear SMT Overhead Studies**:
   Systematic benchmarking is planned to quantify solver latency and `UNKNOWN` timeout rates across cheap linear inequalities (`worst >= mean`, `systolic > diastolic`) versus nonlinear equations (`area ≈ pi * r^2`) and safe upper/lower bounds for loose statistical correlations (detailed in [`docs/BLUEPRINT.md`](docs/BLUEPRINT.md)).
3. **Counterexample Realism Scoring**:
   Future work will investigate empirical distribution-distance diagnostics against training data to flag practically implausible counterexamples directly in verification reports.
4. **Expanded Models, Tasks & Large-Ensemble Scalability**:
   Planned extensions include `LightGBM` and `CatBoost` compilers, native categorical splits, bounded-error regression verification, optional minimum-cardinality AXp search, and tree-pruning/abstraction techniques for larger forests.

---

## Research Context, Author & Disclaimer

**Author:** [Hafizh Satria Buana](https://github.com/hafiszs) · Released under the [MIT License](LICENSE).

FormalGuard-XAI was developed as a practical formal-methods verification and explainability toolkit inspired by research on formal guarantees for machine learning and trustworthy data science. **All datasets, models, and rules included in this repository are research demonstrations only—not certified financial, credit underwriting, or clinical tools.**
