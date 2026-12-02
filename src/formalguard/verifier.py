"""Formal safety verification: check D ∧ M ∧ ¬P.

Verification status:
  PROVED     no violation exists within the domain bounds (Z3 returned unsat)
  VIOLATED   counterexample found AND confirmed on the original scikit-learn model
  UNCERTAIN  counterexample found by Z3, but scikit-learn (float32) disagrees
  UNKNOWN    Z3 gave up (timeout or problem too complex)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Literal

import z3

from ._numeric import exact_real
from .encoding import Encoding
from .replay import ReplayResult, extract_sample, replay

Status = Literal["PROVED", "VIOLATED", "UNCERTAIN", "UNKNOWN"]


@dataclass
class Result:
    """Outcome of a formal verification or sufficiency check.

    Attributes:
        status: 'PROVED', 'VIOLATED', 'UNCERTAIN', or 'UNKNOWN'.
        counterexample: Concrete violating input assignment (if sat), else None.
        prediction: Model prediction at the counterexample point, if any.
        replay_check: Float32 runtime comparison details when `model` is attached.
        detail: Additional diagnostic context (e.g., solver timeout reason or mismatch note).
    """

    status: Status
    counterexample: dict | None = None   # feature values (for display)
    prediction: Any = None               # model prediction at counterexample
    replay_check: ReplayResult | None = None
    detail: str = ""

    @property
    def proved(self) -> bool:
        return self.status == "PROVED"


def _frac(x) -> Fraction:
    return Fraction(x) if isinstance(x, (int, Fraction)) else Fraction(float(x))


def _new_solver(enc: Encoding, timeout_ms: int | None) -> z3.Solver:
    s = z3.Solver()
    if timeout_ms is not None:
        s.set("timeout", int(timeout_ms))
    s.add(*enc.domain_constraints())
    return s


def _display(enc: Encoding, sample: dict) -> dict:
    return {
        f.name: float(sample[f.name]) if f.kind == "real" else int(sample[f.name])
        for f in enc.domain.features
    }


def _solve(enc: Encoding, solver: z3.Solver, confirm: Callable[[ReplayResult], bool]) -> Result:
    verdict = solver.check()
    if verdict == z3.unsat:
        return Result("PROVED")
    if verdict != z3.sat:
        return Result("UNKNOWN", detail=str(solver.reason_unknown()))

    sample = extract_sample(solver.model(), enc)
    shown = _display(enc, sample)

    if enc.model is None:
        return Result("VIOLATED", shown, prediction=enc.evaluate(sample),
                      detail="Replay check skipped (scikit-learn model not attached to Encoding).")

    rr = replay(enc.model, enc, sample)
    if confirm(rr):
        return Result("VIOLATED", shown, prediction=rr.model_label, replay_check=rr)
    return Result(
        "UNCERTAIN", shown, prediction=rr.model_label, replay_check=rr,
        detail=("Z3 found a counterexample, but the scikit-learn model (float32) disagrees. "
                "Typically caused by points falling exceedingly close to a decision threshold."),
    )


def verify(
    enc: Encoding,
    given: Callable[[dict], Any] | Any | None = None,
    always: Callable[[dict], Any] | Any | None = None,
    timeout_ms: int | None = None,
) -> Result:
    """Global rule verification: for ALL inputs within domain, given(x) => always(x).

    given  : function x -> Z3 expression, or direct Z3 expression. None means unconditional.
    always : function x -> Z3 expression, or direct Z3 expression (mandatory property).
             Use enc.predicts("LABEL").
    x is a dict of feature name -> Z3 symbolic variable.

    Internal logic: search for x where given(x) ∧ ¬always(x). unsat implies PROVED.
    """
    if always is None:
        raise ValueError("`always` argument is required")
    s = _new_solver(enc, timeout_ms)
    if given is not None:
        given_expr = given(enc.inputs) if callable(given) else given
        s.add(given_expr)
    always_expr = always(enc.inputs) if callable(always) else always
    s.add(z3.Not(always_expr))
    return _solve(enc, s, confirm=lambda rr: rr.agree)


def _check_instance(enc: Encoding, instance: dict) -> None:
    for f in enc.domain.features:
        if f.name not in instance:
            raise ValueError(f"instance is missing feature '{f.name}'")
        v = instance[f.name]
        if not (f.low <= v <= f.high):
            raise ValueError(
                f"instance['{f.name}']={v} is outside domain bounds [{f.low}, {f.high}]. "
                "Widen domain bounds or review input data."
            )


def verify_robustness(
    enc: Encoding,
    instance: dict,
    epsilon: dict,
    target: Any = None,
    timeout_ms: int | None = None,
) -> Result:
    """Local robustness verification: can any nearby perturbation flip the prediction?

    epsilon: {feature_name: maximum_perturbation_distance}. Unmentioned features remain FIXED.
    target : if specified, only searches for flips TO this specific label (targeted attack).
    PROVED means robust: no perturbation within epsilon radius can alter prediction.
    """
    _check_instance(enc, instance)
    unknown = set(epsilon) - set(enc.domain.names)
    if unknown:
        raise ValueError(f"epsilon specifies nonexistent features: {sorted(unknown)}")

    s = _new_solver(enc, timeout_ms)
    for f in enc.domain.features:
        x, v = enc.inputs[f.name], instance[f.name]
        eps = epsilon.get(f.name, 0)
        if eps < 0:
            raise ValueError(f"epsilon['{f.name}'] cannot be negative")
        if f.kind == "real":
            lo, hi = _frac(v) - _frac(eps), _frac(v) + _frac(eps)
            s.add(x >= exact_real(lo), x <= exact_real(hi))
        else:
            e = math.floor(eps)
            s.add(x >= z3.IntVal(int(v) - e), x <= z3.IntVal(int(v) + e))

    orig = enc.evaluate(instance)
    if target is None:
        s.add(enc.output != z3.IntVal(enc.class_index(orig)))
    else:
        if target == orig:
            raise ValueError(f"target {target!r} matches the baseline prediction")
        s.add(enc.predicts(target))

    confirm: Callable[[ReplayResult], bool] = lambda rr: True
    if enc.model is not None:
        base = replay(enc.model, enc, instance)
        if not base.agree:
            raise ValueError(
                "Instance itself receives differing predictions between Z3 and sklearn "
                "(likely right on a decision threshold). Shift value slightly before checking robustness."
            )
        if target is None:
            confirm = lambda rr: rr.model_label != base.model_label
        else:
            confirm = lambda rr: rr.model_label == target

    return _solve(enc, s, confirm)
