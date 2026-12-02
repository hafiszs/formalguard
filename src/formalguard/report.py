"""Human-readable report formatting."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .domain import Domain
from .verifier import Result

if TYPE_CHECKING:
    from .explainer import Explanation


def format_domain(domain: Domain) -> str:
    """Format a Domain's features, types, intervals, and auditor notes as readable text."""
    lines = []
    for f in domain.features:
        rng = "0 or 1" if f.kind == "bool" else f"{f.low:g} .. {f.high:g}"
        note = f"   # {f.note}" if f.note else ""
        lines.append(f"  - {f.name} [{f.kind}]: {rng}{note}")
    return "\n".join(lines)


def format_result(result: Result, domain: Domain | None = None) -> str:
    """Format a verification Result (status, counterexample, and optional Domain summary)."""
    out = []
    if result.status == "PROVED":
        out.append("PROVED: no violations found within the domain.")
    elif result.status == "VIOLATED":
        out.append("VIOLATED: counterexample found and confirmed on the original model.")
    elif result.status == "UNCERTAIN":
        out.append("UNCERTAIN: Z3 counterexample could not be confirmed on the original model.")
    else:
        out.append("UNKNOWN: Z3 could not decide.")

    if result.counterexample:
        out.append("Counterexample:")
        for name, value in result.counterexample.items():
            out.append(f"  - {name} = {value}")
        out.append(f"Model prediction at this point: {result.prediction}")
    if result.detail:
        out.append(result.detail)
    if domain is not None:
        out.append("")
        out.append("Domain used (result only holds within this domain):")
        out.append(format_domain(domain))
    return "\n".join(out)


def format_explanation(exp: "Explanation") -> str:
    """Format a subset-minimal abductive Explanation into an auditor-friendly summary."""
    lines = [f"Prediction: {exp.prediction}", "", "Features locking the decision:"]
    if exp.features:
        for name, value in exp.features.items():
            lines.append(f"  - {name} = {value}")
    else:
        lines.append("  (empty: the model predicts this for ALL inputs within the domain)")

    lines.append("")
    lines.append(
        f"{len(exp.dropped)} other feature(s) may take any value within the domain; "
        f"prediction remains {exp.prediction}."
    )
    if exp.minimal:
        lines.append(
            "This explanation is subset-minimal: dropping any feature above allows the "
            "decision to change. Not necessarily minimum size; dropping order affects the result."
        )
    else:
        lines.append(exp.detail)
    return "\n".join(lines)
