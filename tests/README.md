# FormalGuard-XAI test suite

Automated verification and compiler fidelity suite (72 tests across 10 test modules) built with `pytest`. Shared claim-rule fixtures live in [`conftest.py`](conftest.py).

## Test coverage map

| Group | Modules | Tests | What is verified |
|---|---|---:|---|
| Compiler fidelity | [`test_tree_fidelity.py`](test_tree_fidelity.py), [`test_random_forest_fidelity.py`](test_random_forest_fidelity.py), [`test_gradient_boosting_fidelity.py`](test_gradient_boosting_fidelity.py), [`test_xgboost_fidelity.py`](test_xgboost_fidelity.py) | 35 | Exact prediction parity between Z3 formulas and fitted models (`DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`) on random points, training rows, exact split thresholds (`<=` vs. `<`), multiclass, string labels, and `fresh_copy`. |
| Domain, verifier, and replay | [`test_domain.py`](test_domain.py), [`test_verifier.py`](test_verifier.py), [`test_replay.py`](test_replay.py) | 20 | Bounds and type validation, global `verify` (`PROVED`/`VIOLATED`), local and targeted `verify_robustness`, `extract_sample` roundtrips, and `float32` boundary `UNCERTAIN` isolation. |
| Formal XAI and reporting | [`test_explainer.py`](test_explainer.py), [`test_report.py`](test_report.py) | 14 | Sufficiency and subset-minimality of `abductive_explanation` (including Breast Cancer checks), drop `order` sensitivity, `check_sufficient`, and human-readable reports. |
| Package and app smoke | [`test_package_and_smoke.py`](test_package_and_smoke.py) | 3 | All 20 exports in `formalguard.__all__`, 23-feature Credit Default asset metadata, and `py_compile` for [`app.py`](../app.py). |

## Running tests

Run from the repository root:

```bash
# Run all 72 tests
pytest -v

# Run a targeted compiler or module suite
pytest tests/test_xgboost_fidelity.py -v

# Run inside isolated Docker container
docker compose run --rm test
```

See also: [repository overview](../README.md), [core library](../src/formalguard/README.md), and [API reference](../docs/API_REFERENCE.md).
