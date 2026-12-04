# FormalGuard-XAI API reference

Reference for all 20 public symbols exported by `formalguard` (`formalguard.__all__`).

## Mental model and workflow

Every workflow follows four steps corresponding to $D \land M \land \neg P$:

1. Define domain ($D$): build a [`Domain`](#domain) describing valid feature types (`real`, `int`, `bool`) and lower/upper bounds.
2. Compile model ($M$): translate a fitted tree-based classifier into an [`Encoding`](#encoding) using [`compile_model`](#compile_model).
3. Verify properties ($\neg P$): audit global rules ([`verify`](#verify)), local perturbations ([`verify_robustness`](#verify_robustness)), or relational properties ([`Encoding.fresh_copy`](#fresh_copy)) with Z3 and `float32` replay verification.
4. Explain formally: compute subset-minimal locking reasons via [`abductive_explanation`](#abductive_explanation) or check candidate explanations via [`check_sufficient`](#check_sufficient).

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

## 1. Domain specification (`formalguard.domain`)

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

- `name`: must match the training feature name expected by the ML model.
- `kind`:
  - `"real"`: encoded as `z3.Real`; `low` and `high` are cast to `float`.
  - `"int"`: encoded as `z3.Int`; `low` is rounded via `math.ceil` and `high` via `math.floor`.
  - `"bool"`: encoded as `z3.Int` automatically constrained to `[0, 1]` (passed `low` and `high` are ignored).
- `note`: optional auditor comment printed by `format_domain` and `format_result`.
- Raises `ValueError` if `kind` is invalid, `low` or `high` is missing for numeric features, or `low > high`.

### `Domain`

```python
Domain(features: list[Feature])
```

Container for an ordered list of unique `Feature` objects. Raises `ValueError` if duplicate feature names are provided.

#### Class method: `Domain.from_dataframe`

```python
Domain.from_dataframe(df: pd.DataFrame, overrides: dict | None = None) -> Domain
```

Infers `Feature` kinds and empirical min/max bounds from `df` columns.

- `df`: training feature DataFrame (without target column). Rejects `NaN` values (`ValueError`) and non-numeric/non-boolean dtypes (`TypeError`).
- `overrides`: optional dictionary `{col_name: Feature | dict(kind=..., low=..., high=..., note=...)}` to attach notes or widen empirical min/max bounds to realistic domain limits.

```python
domain = Domain.from_dataframe(
    X_train,
    overrides={
        "AGE": {"low": 18, "high": 100, "note": "Valid adult applicant range"},
        "SEX": {"note": "1=male, 2=female"},
    },
)
```

#### Attributes and methods

- `domain.names -> list[str]`: ordered list of feature names.
- `domain.z3_vars(suffix: str = "") -> dict[str, z3.ArithRef]`: creates fresh Z3 symbolic variables keyed by feature name (appending `suffix` to variable names).
- `domain.constraints(variables: dict[str, Any]) -> list[z3.BoolRef]`: returns exact `low <= x <= high` Z3 constraints for all features.
- `domain.sample(n: int, seed: int = 0) -> pd.DataFrame`: generates uniform random samples inside the domain bounds (useful for fidelity checks).

## 2. Model compilation and encoding (`formalguard.compiler`, `formalguard.encoding`)

### `compile_model`

```python
compile_model(model, domain: Domain) -> Encoding
```

Auto-detects the classifier type and compiles it into an exact Z3 [`Encoding`](#encoding).

Supported classifiers:

- `sklearn.tree.DecisionTreeClassifier`: `compile_decision_tree`
- `sklearn.ensemble.RandomForestClassifier` / `ExtraTreesClassifier`: `compile_random_forest`
- `sklearn.ensemble.GradientBoostingClassifier`: `compile_gradient_boosting`
- `xgboost.XGBClassifier`: `compile_xgboost`

Raises `NotImplementedError` for unsupported types, non-constant gradient boosting `init_`, or XGBoost categorical splits. Raises `ValueError` if feature count or `feature_names_in_` order mismatches `domain`.

### Specific model compilers

All compiler functions share the signature:

```python
compile_decision_tree(clf, domain: Domain, suffix: str = "") -> Encoding
compile_random_forest(clf, domain: Domain, suffix: str = "") -> Encoding
compile_gradient_boosting(clf, domain: Domain, suffix: str = "") -> Encoding
compile_xgboost(clf, domain: Domain, suffix: str = "") -> Encoding
```

- `suffix`: optional suffix appended to created Z3 input variable names.

### `Encoding`

Dataclass that holds the compiled model contract passed to verification and explanation routines.

#### Attributes

- `domain`: the [`Domain`](#domain) used during compilation.
- `inputs`: `dict[str, z3.ArithRef]` mapping each feature name to its Z3 variable.
- `output`: pure `z3.Int` expression equal to the predicted class index in `classes`.
- `classes`: list of original class labels (e.g., `[0, 1]` or `["REJECT", "VALID"]`).
- `model`: original ML estimator attached for `float32` replay verification (or `None`).

#### Methods

- `enc.class_index(label) -> int`: returns the integer class index of `label` (raises `ValueError` if missing).
- `enc.predicts(label) -> z3.BoolRef`: returns the Z3 predicate `enc.output == class_index(label)` for defining safety rules.
- `enc.domain_constraints() -> list`: returns `domain.constraints(self.inputs)`.
- `enc.evaluate(sample: dict) -> Any`: evaluates the exact rational Z3 prediction at concrete point `sample` and returns the original class label. Does not check domain bounds.
- `enc.fresh_copy(suffix: str = "_2") -> Encoding`: clones `Encoding` with renamed symbolic variables sharing the exact compiled model structure. Use this for relational properties across pairs of inputs (`x` vs. `x'`):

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

## 3. Formal safety and robustness verification (`formalguard.verifier`)

### `Result`

Returned by `verify`, `verify_robustness`, and `check_sufficient`.

#### Attributes

- `status`: `"PROVED" | "VIOLATED" | "UNCERTAIN" | "UNKNOWN"`
  - `"PROVED"`: Z3 proved `unsat`; the property holds for every point in the constrained domain.
  - `"VIOLATED"`: Z3 found a counterexample and `replay()` confirmed the violation on the original `float32` model.
  - `"UNCERTAIN"`: Z3 found a boundary candidate (`sat`), but `replay()` showed the original runtime disagrees due to `float32` rounding near a split threshold.
  - `"UNKNOWN"`: Z3 could not decide (usually a solver timeout).
- `counterexample`: `dict | None` of feature assignments violating the property (`float` for `"real"`, `int` for `"int"` and `"bool"`).
- `prediction`: original model prediction at `counterexample`.
- `replay_check`: optional [`ReplayResult`](#replayresult).
- `detail`: diagnostic message (e.g., `float32` mismatch note or Z3 `reason_unknown`).
- `res.proved -> bool`: property shortcut for `res.status == "PROVED"`.

### `verify`

```python
verify(
    enc: Encoding,
    given: Callable[[dict], Any] | Any | None = None,
    always: Callable[[dict], Any] | Any | None = None,
    timeout_ms: int | None = None,
) -> Result
```

Checks the global safety implication: for all inputs inside `enc.domain`, `given(x) => always(x)`.

- `given`: callable `x -> Z3 expr` (or direct Z3 expr) restricting the slice of the domain to check; `None` means unconditional over the full domain.
- `always`: required callable `x -> Z3 expr` (or direct Z3 expr) specifying the mandatory property (typically `lambda x: enc.predicts(...)`). Raises `ValueError` if omitted.
- `timeout_ms`: optional Z3 timeout in milliseconds (`None` means no timeout).

```python
import z3

res = verify(
    enc,
    given=lambda x: z3.And(x["PAY_0"] >= 3, x["PAY_2"] >= 3),
    always=lambda x: enc.predicts(1),
    timeout_ms=15_000,
)
```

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

- `instance`: concrete input dictionary containing every feature in `enc.domain` inside domain bounds.
- `epsilon`: mapping `{feature_name: max_perturbation}` (e.g., `{"PAY_AMT1": 5000}`). Features not present in `epsilon` remain fixed to their values on `instance`. Integer and boolean perturbations truncate via `math.floor(eps)`.
- `target`: optional target class label for targeted evasion search (e.g., flipping a `DEFAULT` prediction specifically to `PAID`).
- `timeout_ms`: optional Z3 timeout in milliseconds.
- Returns `Result`: `PROVED` guarantees no perturbation within `epsilon` inside domain bounds can flip the prediction. Raises `ValueError` if `instance` is out of bounds, `epsilon` has unknown or negative entries, `target` equals the baseline prediction, or `instance` hits a Z3/runtime boundary mismatch.

## 4. Abductive explainability (`formalguard.explainer`)

### `Explanation`

Returned by [`abductive_explanation`](#abductive_explanation).

#### Attributes

- `prediction`: predicted class label on the explained `instance`.
- `features`: `dict[str, Any]` of subset-minimal locking features and their values.
- `dropped`: list of feature names proven unnecessary (they may take any value inside the domain without altering the prediction).
- `order`: candidate removal sequence evaluated during search.
- `minimal`: `True` if every feature-drop check finished; `False` if any query timed out (the explanation remains formally sound and sufficient, though not guaranteed subset-minimal).
- `detail`: diagnostic string if `minimal` is `False`.

### `abductive_explanation`

```python
abductive_explanation(
    enc: Encoding,
    instance: dict,
    order: list[str] | None = None,
    timeout_ms: int | None = None,
) -> Explanation
```

Uses incremental Z3 activation assumptions to delete redundant features one by one, returning a certified subset-minimal sufficient explanation.

- `order`: optional permutation of all feature names controlling removal order. Features tested earlier are dropped first when multiple minimal explanations exist.
- `timeout_ms`: optional per-solver query timeout in milliseconds (retains a feature on timeout to preserve soundness).

### `check_sufficient`

```python
check_sufficient(
    enc: Encoding,
    instance: dict,
    features,
    timeout_ms: int | None = None,
) -> Result
```

Checks whether fixing only `features` to their values on `instance` guarantees prediction invariance for all combinations of the remaining features inside the domain.

Returns `PROVED` if sufficient, or `VIOLATED` with a concrete counterexample (keeping `features` identical while varying remaining features to flip the prediction). Useful for auditing heuristic explanations such as Top-$k$ SHAP or LIME.

## 5. Runtime replay utilities (`formalguard.replay`)

### `ReplayResult`

- `agree`: `bool`, whether Z3 and `model.predict()` agree on `float32`-cast inputs.
- `z3_label`: exact prediction from `enc.evaluate(sample)`.
- `model_label`: prediction from the original classifier runtime.
- `sample_float32`: `dict[str, float]` of IEEE-754 `float32`-rounded input values.

### `extract_sample` and `replay`

```python
extract_sample(z3_model, enc: Encoding) -> dict
replay(model, enc: Encoding, sample: dict) -> ReplayResult
```

- `extract_sample`: reads concrete `Fraction` (for `"real"`) and `int` (for `"int"` and `"bool"`) values from `solver.model()`.
- `replay`: compares exact rational evaluation against the `float32`-cast original model runtime (invoked automatically by `verify`, `verify_robustness`, and `check_sufficient` whenever `enc.model` is set).

## 6. Report formatting (`formalguard.report`)

```python
format_domain(domain: Domain) -> str
format_result(result: Result, domain: Domain | None = None) -> str
format_explanation(exp: Explanation) -> str
```

Pretty-prints domains (with auditor notes), verification results and counterexamples, and abductive explanations for CLI scripts, notebooks, and logs.
