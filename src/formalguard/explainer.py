"""Abductive explanation (formal XAI).

Explanation = subset of features that, when fixed to their original values, GUARANTEES
the prediction will not change, regardless of the values of other features (within the domain).

Deletion-based algorithm: start with all features, attempt to drop each one by one.
A feature can be dropped if Z3 proves (unsat) that no input within the domain can alter
the decision without that feature.
The result is subset-minimal: no remaining feature can be removed. Not necessarily minimum
cardinality; the dropping order influences the result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import z3

from ._numeric import exact_real
from .encoding import Encoding
from .replay import replay
from .verifier import Result, _check_instance, _new_solver, _solve


@dataclass
class Explanation:
    """Subset-minimal abductive explanation locking a prediction across the Domain.

    Attributes:
        prediction: Original model prediction on the explained instance.
        features: Mapping of locking feature names to their fixed values on the instance.
        dropped: Features proven unnecessary without changing the prediction.
        order: Feature removal test order used during deletion search.
        minimal: True if all drop queries completed; False if any timed out (sound but possibly non-minimal).
        detail: Optional explanation metadata or timeout warning.
    """

    prediction: Any
    features: dict[str, Any]     # locking features -> value on instance
    dropped: list[str]           # features proven unnecessary
    order: list[str]             # order in which features were attempted to be dropped
    minimal: bool = True         # False if any solver check timed out
    detail: str = ""


def _const(feature, value):
    return exact_real(value) if feature.kind == "real" else z3.IntVal(int(value))


def _validate_instance(enc: Encoding, instance: dict) -> None:
    _check_instance(enc, instance)
    if enc.model is not None:
        base = replay(enc.model, enc, instance)
        if not base.agree:
            raise ValueError(
                "Instance receives differing predictions between Z3 and sklearn "
                "(likely right on a decision threshold). Shift value slightly before explaining."
            )


def abductive_explanation(
    enc: Encoding,
    instance: dict,
    order: list[str] | None = None,
    timeout_ms: int | None = None,
) -> Explanation:
    """Find a subset-minimal set of features locking the prediction on `instance`.

    order: sequence in which features are tested for removal (default: Domain feature order).
    """
    _validate_instance(enc, instance)
    names = enc.domain.names

    if order is None:
        order = list(names)
    else:
        order = list(order)
        if sorted(order) != sorted(names):
            raise ValueError("`order` must contain every feature in Domain exactly once")

    prediction = enc.evaluate(instance)

    # Single solver instance reused across queries via activation literals / assumptions.
    s = _new_solver(enc, timeout_ms)
    s.add(enc.output != z3.IntVal(enc.class_index(prediction)))
    flags = {}
    for f in enc.domain.features:
        b = z3.Bool(f"__fix__{f.name}")
        s.add(z3.Implies(b, enc.inputs[f.name] == _const(f, instance[f.name])))
        flags[f.name] = b

    fixed = list(order)
    if s.check(*[flags[n] for n in fixed]) == z3.sat:
        raise RuntimeError("With all features fixed, prediction should not be able to change")

    dropped: list[str] = []
    minimal = True
    for f in order:
        candidate = [n for n in fixed if n != f]
        verdict = s.check(*[flags[n] for n in candidate])
        if verdict == z3.unsat:          # proven: feature f is not required
            fixed = candidate
            dropped.append(f)
        elif verdict != z3.sat:          # unknown/timeout: retain f (preserves soundness)
            minimal = False

    kept = {n: instance[n] for n in names if n in fixed}
    detail = "" if minimal else "Solver check timed out; explanation is sound but may not be minimal."
    return Explanation(prediction, kept, dropped, order, minimal, detail)


def check_sufficient(
    enc: Encoding,
    instance: dict,
    features,
    timeout_ms: int | None = None,
) -> Result:
    """Check whether fixing `features` to values in `instance` SUFFICIENTLY guarantees prediction stability.

    PROVED    -> yes, mathematically proven (within domain bounds)
    VIOLATED  -> no; counterexample contains an input that flips the decision
                 (fixed features retain identical values, other features vary freely)
    """
    _validate_instance(enc, instance)
    unknown = sorted(set(features) - set(enc.domain.names))
    if unknown:
        raise ValueError(f"Features do not exist in Domain: {unknown}")

    prediction = enc.evaluate(instance)
    s = _new_solver(enc, timeout_ms)
    for f in enc.domain.features:
        if f.name in features:
            s.add(enc.inputs[f.name] == _const(f, instance[f.name]))
    s.add(enc.output != z3.IntVal(enc.class_index(prediction)))

    confirm = lambda rr: True
    if enc.model is not None:
        base = replay(enc.model, enc, instance)
        confirm = lambda rr: rr.model_label != base.model_label
    return _solve(enc, s, confirm)
