"""Replay verification: evaluate concrete points from Z3 against the original sklearn model.

Z3 operates with exact rational arithmetic, whereas scikit-learn casts inputs to float32.
Counterexamples from Z3 that fall extremely close to decision thresholds may disagree.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

from ._numeric import to_float32
from .encoding import Encoding


@dataclass
class ReplayResult:
    """Comparison between exact Z3 encoding output and original float32 model runtime.

    Attributes:
        agree: True if Z3 and the original runtime predict identical class labels.
        z3_label: Exact rational label predicted by `Encoding.evaluate`.
        model_label: Label predicted by `model.predict` on float32-cast inputs.
        sample_float32: Feature dictionary rounded to IEEE-754 float32 precision.
    """

    agree: bool
    z3_label: Any
    model_label: Any
    sample_float32: dict


def extract_sample(z3_model, enc: Encoding) -> dict:
    """Extract concrete feature assignments from a Z3 model (solver.model())."""
    out = {}
    for f in enc.domain.features:
        v = z3_model.eval(enc.inputs[f.name], model_completion=True)
        out[f.name] = v.as_fraction() if f.kind == "real" else v.as_long()
    return out


def replay(model, enc: Encoding, sample: dict) -> ReplayResult:
    """Compare exact Z3 prediction against scikit-learn float32 prediction at the same point."""
    cols = enc.domain.names
    z3_label = enc.evaluate(sample)

    row = np.array([[float(sample[c]) for c in cols]], dtype=np.float32)
    model_label = model.predict(pd.DataFrame(row, columns=cols))[0]
    if hasattr(model_label, "item"):
        model_label = model_label.item()

    return ReplayResult(
        agree=bool(model_label == z3_label),
        z3_label=z3_label,
        model_label=model_label,
        sample_float32={c: to_float32(sample[c]) for c in cols},
    )
