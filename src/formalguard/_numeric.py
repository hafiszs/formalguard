"""Numeric conversion helpers shared across domain, compiler, and replay modules."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import z3


def exact_real(x) -> z3.RatNumRef:
    """Convert a Python/NumPy number into an EXACT Z3 Real constant.

    float64 is converted to its exact fraction, not to a rounded decimal.
    """
    if isinstance(x, (int, Fraction)):
        fr = Fraction(x)
    else:
        fr = Fraction(float(x))
    return z3.Q(fr.numerator, fr.denominator)


def to_float32(x) -> float:
    """Round to float32 (matching scikit-learn behavior) and return as an exact float."""
    return float(np.float32(float(x)))
