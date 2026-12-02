"""FormalGuard-XAI: Exact SMT verification and abductive explanations for tree-based ML models."""
from .domain import Feature, Domain
from .encoding import Encoding
from .compiler import (
    compile_model,
    compile_decision_tree,
    compile_random_forest,
    compile_gradient_boosting,
    compile_xgboost,
)
from .replay import ReplayResult, extract_sample, replay
from .verifier import Result, verify, verify_robustness
from .explainer import Explanation, abductive_explanation, check_sufficient
from .report import format_result, format_domain, format_explanation

__all__ = [
    "Feature", "Domain", "Encoding", "compile_model",
    "compile_decision_tree", "compile_random_forest",
    "compile_gradient_boosting", "compile_xgboost",
    "ReplayResult", "extract_sample", "replay",
    "Result", "verify", "verify_robustness",
    "Explanation", "abductive_explanation", "check_sufficient",
    "format_result", "format_domain", "format_explanation",
]
__version__ = "0.1.0"
