# FormalGuard-XAI Test Suite

Automated verification and compiler fidelity suite (**72 tests across 10 test modules**) built with `pytest`. Shared claim-rule fixtures live in [`conftest.py`](conftest.py).

## Test Coverage Map

| Group | Modules | Tests | What Is Verified |
|---|---|---:|---|
| **Compiler Fidelity** | [`test_tree_fidelity.py`](test_tree_fidelity.py), [`test_random_forest_fidelity.py`](test_random_forest_fidelity.py), [`test_gradient_boosting_fidelity.py`](test_gradient_boosting_fidelity.py), [`test_xgboost_fidelity.py`](test_xgboost_fidelity.py) | 35 | Exact prediction parity between Z3 formulas and fitted models (`DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`) on random points, training rows, exact split thresholds (`<=` vs. `<`), multiclass, string labels, and `fresh_copy`. |
| **Domain, Verifier & Replay** | [`test_domain.py`](test_domain.py), [`test_verifier.py`](test_verifier.py), [`test_replay.py`](test_replay.py) | 20 | Bounds/type validation, global `verify` (`PROVED`/`VIOLATED`), local & targeted `verify_robustness`, `extract_sample` roundtrips, and `float32` boundary `UNCERTAIN` isolation. |
| **Formal XAI & Reporting** | [`test_explainer.py`](test_explainer.py), [`test_report.py`](test_report.py) | 14 | Sufficiency & subset-minimality of `abductive_explanation` (including Breast Cancer checks), drop `order` sensitivity, `check_sufficient`, and human-readable reports. |
| **Package & App Smoke** | [`test_package_and_smoke.py`](test_package_and_smoke.py) | 3 | All 20 exports in `formalguard.__all__`, 23-feature Credit Default asset metadata, and `py_compile` for [`app.py`](../app.py). |

## Running Tests

Run from the repository root:

```bash
# Run all 72 tests
pytest -v

# Run a targeted compiler or module suite
pytest tests/test_xgboost_fidelity.py -v

# Run inside isolated Docker container
docker compose run --rm test
```

---

**Navigation:** [Repository Overview (Root)](../README.md) · [Core Library](../src/formalguard/README.md) · [API Reference](../docs/API_REFERENCE.md)
