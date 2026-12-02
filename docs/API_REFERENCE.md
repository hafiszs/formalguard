# FormalGuard-XAI API Reference

Complete reference for all 20 public symbols exported by `formalguard` (`formalguard.__all__`).

## Mental Model & Workflow

Every workflow follows four steps corresponding to $D \land M \land \neg P$:

1. **Define Domain ($D$):** Build a [`Domain`](#domain) describing valid feature types (`real`, `int`, `bool`) and lower/upper bounds.
2. **Compile Model ($M$):** Translate a fitted tree-based classifier into an [`Encoding`](#encoding) using [`compile_model`](#compile_model).
3. **Verify Properties ($\neg P$):** Audit global rules ([`verify`](#verify)), local perturbations ([`verify_robustness`](#verify_robustness)), or relational properties ([`Encoding.fresh_copy`](#fresh_copy)) with Z3 and `float32` replay verification.
4. **Explain Formally:** Compute subset-minimal locking reasons via [`abductive_explanation`](#abductive_explanation) or audit candidate explanations via [`check_sufficient`](#check_sufficient).

```python
from formalguard import (
    Domain,
    Feature,
    compile_model,
    verify,
    verify_robustness,
    abductive_explanation,
    check_sufficient,
    format_result,
    format_explanation,
)
```

---

## 1. Domain Specification (`formalguard.domain`)

### `Feature`

```python
Feature(
    name: str,
    kind: Literal["real", "int", "bool"],
    low: float | None = None,
    high: float | None = None,
    note: str | None = None,
)
```

Defines one input variable in the domain.

- **`name`**: Must match the training feature name expected by the ML model.
- **`kind`**:
  - `"real"`: Encoded as `z3.Real`; `low`/`high` cast to `float`.
  - `"int"`: Encoded as `z3.Int`; `low` is rounded via `math.ceil` and `high` via `math.floor`.
  - `"bool"`: Encoded as `z3.Int` automatically constrained to `[0, 1]` (passed `low`/`high` are ignored).
- **`note`**: Optional auditor comment printed by `format_domain` and `format_result`.
- **Raises `ValueError`**: If `kind` is invalid, `low` or `high` is missing for numeric features, or `low > high`.

---

### `Domain`

```python
Domain(features: list[Feature])
```

Container for an ordered list of unique `Feature` objects. Raises `ValueError` if duplicate feature names are provided.

#### Class Method: `Domain.from_dataframe`

```python
Domain.from_dataframe(df: pd.DataFrame, overrides: dict | None = None) -> Domain
```

Automatically infers `Feature` kinds and empirical min/max bounds from `df` columns.

- **`df`**: Training feature DataFrame (without target column). Rejects `NaN` values (`ValueError`) and non-numeric/non-boolean dtypes (`TypeError`).
- **`overrides`**: Optional dictionary `{col_name: Feature | dict(kind=..., low=..., high=..., note=...)}` to attach notes or widen empirical min/max bounds to realistic domain limits.

```python
domain = Domain.from_dataframe(
    X_train,
    overrides={
        "AGE": {"low": 18, "high": 100, "note": "Valid adult applicant range"},
        "SEX": {"note": "1=male, 2=female"},
    },
)
```

#### Attributes & Methods
- **`domain.names -> list[str]`**: Ordered list of feature names.
- **`domain.z3_vars(suffix: str = "") -> dict[str, z3.ArithRef]`**: Creates fresh Z3 symbolic variables keyed by feature name (appending `suffix` to variable names).
- **`domain.constraints(variables: dict[str, Any]) -> list[z3.BoolRef]`**: Returns exact `low <= x <= high` Z3 constraints for all features.
- **`domain.sample(n: int, seed: int = 0) -> pd.DataFrame`**: Generates uniform random samples inside the domain bounds (useful for fidelity checks).

---

## 2. Model Compilation & Encoding (`formalguard.compiler`, `formalguard.encoding`)

### `compile_model`

```python
compile_model(model, domain: Domain) -> Encoding
```

Auto-detects the classifier type and compiles it into an exact Z3 [`Encoding`](#encoding).

Supported classifiers:
- `sklearn.tree.DecisionTreeClassifier` $\rightarrow$ `compile_decision_tree`
- `sklearn.ensemble.RandomForestClassifier` / `ExtraTreesClassifier` $\rightarrow$ `compile_random_forest`
- `sklearn.ensemble.GradientBoostingClassifier` $\rightarrow$ `compile_gradient_boosting`
- `xgboost.XGBClassifier` $\rightarrow$ `compile_xgboost`

Raises `NotImplementedError` for unsupported types or non-constant gradient boosting `init_` / XGBoost categorical splits, and `ValueError` if feature count or `feature_names_in_` order mismatches `domain`.

### Specific Model Compilers

All compiler functions share the signature:

```python
compile_decision_tree(clf, domain: Domain, suffix: str = "") -> Encoding
compile_random_forest(clf, domain: Domain, suffix: str = "") -> Encoding
compile_gradient_boosting(clf, domain: Domain, suffix: str = "") -> Encoding
compile_xgboost(clf, domain: Domain, suffix: str = "") -> Encoding
```

- **`suffix`**: Optional suffix appended to created Z3 input variable names.

---

### `Encoding`

Dataclass representing the compiled model contract passed to verification and explanation routines.

#### Attributes
- **`domain`**: The [`Domain`](#domain) used during compilation.
- **`inputs`**: `dict[str, z3.ArithRef]` mapping feature name $\rightarrow$ Z3 variable.
- **`output`**: Pure `z3.Int` expression equal to the predicted class index in `classes`.
- **`classes`**: List of original class labels (e.g., `[0, 1]` or `["REJECT", "VALID"]`).
- **`model`**: Original ML estimator attached for `float32` replay verification (or `None`).

#### Methods
- **`enc.class_index(label) -> int`**: Returns integer class index of `label` (raises `ValueError` if missing).
- **`enc.predicts(label) -> z3.BoolRef`**: Returns Z3 predicate `enc.output == class_index(label)` for defining safety rules.
- **`enc.domain_constraints() -> list`**: Returns `domain.constraints(self.inputs)`.
- **`enc.evaluate(sample: dict) -> Any`**: Evaluates exact rational Z3 prediction at concrete point `sample` and returns the original class label. Does not check domain bounds.
- **`enc.fresh_copy(suffix: str = "_2") -> Encoding`**: Clones `Encoding` with renamed symbolic variables sharing the exact compiled model structure. Essential for relational properties across pairs of inputs (`x` vs. `x'`):

```python
# Counterfactual fairness: identical features except protected attribute SEX
enc_b = enc.fresh_copy("_b")
s = z3.Solver()
s.add(*enc.domain_constraints(), *enc_b.domain_constraints())
for name in enc.domain.names:
    if name == "SEX":
        s.add(enc.inputs["SEX"] == 1, enc_b.inputs["SEX"] == 2)
    else:
        s.add(enc.inputs[name] == enc_b.inputs[name])
s.add(enc.output != enc_b.output)  # sat => fairness violation
```

---

## 3. Formal Safety & Robustness Verification (`formalguard.verifier`)

### `Result`

Returned by `verify`, `verify_robustness`, and `check_sufficient`.

#### Attributes
- **`status`**: `"PROVED" | "VIOLATED" | "UNCERTAIN" | "UNKNOWN"`
  - `"PROVED"`: Z3 proved `unsat`; property holds for **every** point in the constrained domain.
  - `"VIOLATED"`: Z3 found a counterexample **and** `replay()` confirmed the violation on the original `float32` model.
  - `"UNCERTAIN"`: Z3 found a boundary candidate (`sat`), but `replay()` showed the original runtime disagrees due to `float32` rounding near a split threshold.
  - `"UNKNOWN"`: Z3 could not decide (usually solver timeout).
- **`counterexample`**: `dict | None` of feature assignments violating the property (`float` for `"real"`, `int` for `"int"`/`"bool"`).
- **`prediction`**: Original model prediction at `counterexample`.
- **`replay_check`**: Optional [`ReplayResult`](#replayresult).
- **`detail`**: Diagnostic message (e.g., float32 mismatch note or Z3 `reason_unknown`).
- **`res.proved -> bool`**: Property shortcut for `res.status == "PROVED"`.

---

### `verify`

```python
verify(
    enc: Encoding,
    given: Callable[[dict], Any] | Any | None = None,
    always: Callable[[dict], Any] | Any | None = None,
    timeout_ms: int | None = None,
) -> Result
```

Checks global safety implication: for all inputs inside `enc.domain`, `given(x) => always(x)`.

- **`given`**: Callable `x -> Z3 expr` (or direct Z3 expr) restricting the slice of the domain to check; `None` means unconditional over the full domain.
- **`always`**: Required callable `x -> Z3 expr` (or direct Z3 expr) specifying the mandatory property (typically `lambda x: enc.predicts(...)`). Raises `ValueError` if omitted.
- **`timeout_ms`**: Optional Z3 timeout in milliseconds (`None` = no timeout).

```python
import z3

res = verify(
    enc,
    given=lambda x: z3.And(x["PAY_0"] >= 3, x["PAY_2"] >= 3),
    always=lambda x: enc.predicts(1),
    timeout_ms=15_000,
)
```

---

### `verify_robustness`

```python
verify_robustness(
    enc: Encoding,
    instance: dict,
    epsilon: dict,
    target: Any = None,
    timeout_ms: int | None = None,
) -> Result
```

Checks local $\ell_\infty$ perturbation robustness around `instance`.

- **`instance`**: Concrete input dictionary containing every feature in `enc.domain` inside domain bounds.
- **`epsilon`**: Mapping `{feature_name: max_perturbation}` (e.g., `{"PAY_AMT1": 5000}`). Features not present in `epsilon` remain **strictly fixed** to their values on `instance`. Integer/bool perturbations truncate via `math.floor(eps)`.
- **`target`**: Optional target class label for targeted evasion search (e.g., flipping a `DEFAULT` prediction specifically to `PAID`).
- **`timeout_ms`**: Optional Z3 timeout in milliseconds.
- **Returns `Result`**: `PROVED` guarantees no perturbation within `epsilon` inside domain bounds can flip the prediction. Raises `ValueError` if `instance` is out of bounds, `epsilon` has unknown/negative entries, `target` equals baseline prediction, or `instance` itself hits a Z3/runtime boundary mismatch.

---

## 4. Abductive Explainability (`formalguard.explainer`)

### `Explanation`

Returned by [`abductive_explanation`](#abductive_explanation).

#### Attributes
- **`prediction`**: Predicted class label on the explained `instance`.
- **`features`**: `dict[str, Any]` of subset-minimal locking features and their values.
- **`dropped`**: List of feature names proven unnecessary (may take any value inside the domain without altering prediction).
- **`order`**: Candidate removal sequence evaluated during search.
- **`minimal`**: `True` if every feature-drop check finished; `False` if any query timed out (explanation remains formally sound/sufficient, though not guaranteed subset-minimal).
- **`detail`**: Diagnostic string if `minimal` is `False`.

---

### `abductive_explanation`

```python
abductive_explanation(
    enc: Encoding,
    instance: dict,
    order: list[str] | None = None,
    timeout_ms: int | None = None,
) -> Explanation
```

Uses incremental Z3 activation assumptions to delete redundant features one by one, returning a certified **subset-minimal** sufficient explanation.

- **`order`**: Optional permutation of all feature names controlling removal order. Features tested earlier are dropped first when multiple minimal explanations exist.
- **`timeout_ms`**: Optional per-solver query timeout in milliseconds (retains a feature on timeout to preserve soundness).

---

### `check_sufficient`

```python
check_sufficient(
    enc: Encoding,
    instance: dict,
    features,
    timeout_ms: int | None = None,
) -> Result
```

Checks whether fixing only `features` to their values on `instance` guarantees prediction invariance for **all** possible combinations of the remaining features inside the domain.

- Returns `PROVED` if sufficient, or `VIOLATED` with a concrete counterexample (keeping `features` identical while varying remaining features to flip the prediction). Useful for auditing heuristic explanations such as Top-$k$ SHAP or LIME.

---

## 5. Runtime Replay Utilities (`formalguard.replay`)

### `ReplayResult`

- **`agree`**: `bool` indicating whether Z3 and `model.predict()` agree on `float32`-cast inputs.
- **`z3_label`**: Exact prediction from `enc.evaluate(sample)`.
- **`model_label`**: Prediction from the original classifier runtime.
- **`sample_float32`**: `dict[str, float]` of IEEE-754 float32-rounded input values.

### `extract_sample` & `replay`

```python
extract_sample(z3_model, enc: Encoding) -> dict
replay(model, enc: Encoding, sample: dict) -> ReplayResult
```

- **`extract_sample`**: Reads concrete `Fraction` (for `"real"`) and `int` (for `"int"`/`"bool"`) values from `solver.model()`.
- **`replay`**: Compares exact rational evaluation against the `float32`-cast original model runtime (invoked automatically by `verify`, `verify_robustness`, and `check_sufficient` whenever `enc.model` is set).

---

## 6. Report Formatting (`formalguard.report`)

```python
format_domain(domain: Domain) -> str
format_result(result: Result, domain: Domain | None = None) -> str
format_explanation(exp: Explanation) -> str
```

Pretty-prints domains (with auditor notes), verification results/counterexamples, and abductive explanations for CLI scripts, notebooks, and logs.
