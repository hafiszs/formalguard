"""Compiled model representation: contract between compiler and verifier/explainer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import z3

from ._numeric import exact_real
from .domain import Domain


@dataclass
class Encoding:
    """Compiled Z3 representation of a fitted classifier bound to a Domain.

    Attributes:
        domain: Input Domain defining valid feature bounds and types.
        inputs: Mapping of feature name to Z3 symbolic variable.
        output: Pure Z3 Int expression yielding the predicted class index.
        classes: Ordered class labels corresponding to indices 0..K-1.
        model: Optional original classifier attached for float32 replay verification.
    """

    domain: Domain
    inputs: dict[str, Any]   # feature name -> Z3 variable
    output: Any              # Z3 expression (Int) = class INDEX in `classes`
    classes: list            # original labels, e.g. [0, 1] or ["REJECT", "VALID"]
    model: Any = None        # original scikit-learn model (used for replay check)

    def class_index(self, label) -> int:
        """Return integer class index for `label`, raising ValueError if unknown."""
        if label not in self.classes:
            raise ValueError(f"Label {label!r} is unrecognized. Model classes: {self.classes}")
        return self.classes.index(label)

    def predicts(self, label) -> Any:
        """Z3 expression: 'model predicts this label'. Used for specifying rules."""
        return self.output == z3.IntVal(self.class_index(label))

    def domain_constraints(self) -> list[Any]:
        """Return Z3 bound constraints for every feature bound to this Encoding's inputs."""
        return self.domain.constraints(self.inputs)

    def evaluate(self, sample: dict) -> Any:
        """Compute encoding prediction on a single concrete data point (exact arithmetic).

        Returns original class label. Does not check if sample falls inside domain bounds.
        """
        pairs = []
        for f in self.domain.features:
            v = sample[f.name]
            const = exact_real(v) if f.kind == "real" else z3.IntVal(int(v))
            pairs.append((self.inputs[f.name], const))
        result = z3.simplify(z3.substitute(self.output, *pairs))
        return self.classes[result.as_long()]

    def fresh_copy(self, suffix: str = "_2") -> "Encoding":
        """Fresh copy with renamed input variables (for relational properties like monotonicity)."""
        new_inputs = self.domain.z3_vars(suffix)
        pairs = [(self.inputs[n], new_inputs[n]) for n in self.domain.names]
        return Encoding(
            domain=self.domain,
            inputs=new_inputs,
            output=z3.substitute(self.output, *pairs),
            classes=self.classes,
            model=self.model,
        )
