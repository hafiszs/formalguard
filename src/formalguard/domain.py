"""Feature definitions and domain bounds (component D in D ∧ M ∧ ¬P)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import z3

from ._numeric import exact_real


@dataclass
class Feature:
    """Single input feature specification inside a verification Domain.

    Attributes:
        name: Feature name matching the model's training column name.
        kind: Value domain type ('real', 'int', or 'bool').
        low: Inclusive lower bound (required for 'real' and 'int'; fixed to 0 for 'bool').
        high: Inclusive upper bound (required for 'real' and 'int'; fixed to 1 for 'bool').
        note: Optional human-readable description shown in reports.
    """

    name: str
    kind: Literal["real", "int", "bool"]
    low: float | None = None
    high: float | None = None
    note: str | None = None

    def __post_init__(self):
        if self.kind == "bool":
            self.low, self.high = 0, 1
        elif self.kind in ("real", "int"):
            if self.low is None or self.high is None:
                raise ValueError(f"Feature '{self.name}' ({self.kind}) must have both low and high bounds")
            if self.kind == "int":
                self.low, self.high = math.ceil(self.low), math.floor(self.high)
            else:
                self.low, self.high = float(self.low), float(self.high)
            if self.low > self.high:
                raise ValueError(f"Feature '{self.name}': low ({self.low}) > high ({self.high})")
        else:
            raise ValueError(f"Unknown feature kind: {self.kind!r}")


class Domain:
    """Input space definition (component D in D ∧ M ∧ ¬P) holding typed feature bounds."""

    def __init__(self, features: list[Feature]):
        """Initialize a Domain from an ordered list of unique Features."""
        self.features = list(features)
        names = [f.name for f in self.features]
        if len(set(names)) != len(names):
            raise ValueError("Feature names must be unique")

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    def z3_vars(self, suffix: str = "") -> dict[str, Any]:
        """Feature name -> Z3 symbolic variable. Real for 'real', Int for 'int' and 'bool'."""
        out = {}
        for f in self.features:
            name = f.name + suffix
            out[f.name] = z3.Real(name) if f.kind == "real" else z3.Int(name)
        return out

    def constraints(self, variables: dict[str, Any]) -> list[Any]:
        """Value bounds low <= x <= high for each feature (bool: 0..1)."""
        cs = []
        for f in self.features:
            x = variables[f.name]
            if f.kind == "real":
                cs += [x >= exact_real(f.low), x <= exact_real(f.high)]
            else:
                cs += [x >= z3.IntVal(int(f.low)), x <= z3.IntVal(int(f.high))]
        return cs

    def sample(self, n: int, seed: int = 0) -> pd.DataFrame:
        """Uniform random sample within the domain bounds (for testing)."""
        rng = np.random.default_rng(seed)
        data = {}
        for f in self.features:
            if f.kind == "real":
                data[f.name] = rng.uniform(f.low, f.high, n)
            else:
                data[f.name] = rng.integers(int(f.low), int(f.high) + 1, n)
        return pd.DataFrame(data, columns=self.names)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, overrides: dict | None = None) -> "Domain":
        """Infer feature types and min/max bounds from data.

        overrides: {column_name: Feature | dict(kind=..., low=..., high=..., note=...)}.
        NOTE: empirical bounds from training data can be narrow. Auditors should review and
        widen them to realistic physical/clinical ranges as appropriate.
        """
        overrides = overrides or {}
        feats = []
        for col in df.columns:
            ov = overrides.get(col)
            if isinstance(ov, Feature):
                feats.append(ov)
                continue
            s = df[col]
            if s.isna().any():
                raise ValueError(f"Column '{col}' contains NaN values")
            if pd.api.types.is_bool_dtype(s):
                kind = "bool"
            elif pd.api.types.is_integer_dtype(s):
                kind = "int"
            elif pd.api.types.is_float_dtype(s):
                kind = "real"
            else:
                raise TypeError(
                    f"Column '{col}' has unsupported dtype {s.dtype}; categorical features are not yet supported"
                )
            kw = dict(kind=kind, low=s.min(), high=s.max())
            if isinstance(ov, dict):
                kw.update(ov)
            feats.append(Feature(name=str(col), **kw))
        return cls(feats)
