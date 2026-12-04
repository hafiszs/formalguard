# `formalguard` core library architecture

Core implementation of FormalGuard-XAI: exact SMT compilation, formal safety and robustness verification, `float32` replay checking, and subset-minimal abductive explanations for tree-based classifiers.

For public API signatures and examples, see the [API reference](../../docs/API_REFERENCE.md). For the SMT formulation, `float32` boundary design, and box-domain limits, see the [technical blueprint](../../docs/BLUEPRINT.md).

## Core modules

| Module | Role | Exports |
|---|---|---|
| [`__init__.py`](__init__.py) | Public package surface (20 exports) | `__all__`, `__version__` |
| [`domain.py`](domain.py) | Input space $D$ (`real`, `int`, `bool` intervals) and Z3 variable factory | `Feature`, `Domain` |
| [`encoding.py`](encoding.py) | Compiled model contract $M$ and multi-copy cloning | `Encoding`, `predicts`, `evaluate`, `fresh_copy` |
| [`_numeric.py`](_numeric.py) | Exact rational (`z3.Q`) vs. IEEE-754 `float32` conversion helpers | `exact_real`, `to_float32` |
| [`verifier.py`](verifier.py) | Global rule verification and local $\ell_\infty$-ball robustness | `Status`, `Result`, `verify`, `verify_robustness` |
| [`explainer.py`](explainer.py) | Incremental deletion-based AXp and candidate sufficiency audit | `Explanation`, `abductive_explanation`, `check_sufficient` |
| [`replay.py`](replay.py) | Runtime validation of Z3 `sat` counterexamples on original `float32` models | `ReplayResult`, `extract_sample`, `replay` |
| [`report.py`](report.py) | Human-readable result, domain, and explanation formatting | `format_domain`, `format_result`, `format_explanation` |

## Tree-to-Z3 compilers (`compiler/`)

| Module | Supported models | Exact semantics preserved |
|---|---|---|
| [`compiler/__init__.py`](compiler/__init__.py) | Dispatcher | `compile_model(model, domain)` auto-selection |
| [`compiler/_tree_base.py`](compiler/_tree_base.py) | Shared compiler primitives | `validate_tree_model`, `compile_indexed_tree`, `compile_sklearn_tree`, `z3_argmax` |
| [`compiler/decision_tree.py`](compiler/decision_tree.py) | `DecisionTreeClassifier` | `x <= threshold`, leaf `argmax` |
| [`compiler/random_forest.py`](compiler/random_forest.py) | `RandomForestClassifier`, `ExtraTreesClassifier` | Soft-voting leaf probability sums + `z3_argmax` |
| [`compiler/gradient_boosting.py`](compiler/gradient_boosting.py) | `GradientBoostingClassifier` | Constant init prior + scaled additive stage trees |
| [`compiler/xgboost.py`](compiler/xgboost.py) | `XGBClassifier` | Strict `x < threshold`, `float32` casts, JSON `base_score`, binary/multiclass margins |

## Extending with a new model compiler

1. Validate fitted state, `feature_names_in_`, and `domain` ordering with `validate_tree_model`.
2. Reuse `compile_indexed_tree`, `exact_real`, and `z3_argmax` to return an [`Encoding`](encoding.py) bound to `model`.
3. Register the classifier in [`compile_model`](compiler/__init__.py) and add threshold and random parity tests under [`tests/`](../../tests/README.md).

See also: [repository overview](../../README.md), [examples](../../examples/README.md), [experiments](../../experiments/README.md), and [test suite](../../tests/README.md).
