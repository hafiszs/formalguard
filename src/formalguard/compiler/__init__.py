from ..domain import Domain
from ..encoding import Encoding
from .decision_tree import compile_decision_tree, compile_tree
from .gradient_boosting import compile_gradient_boosting
from .random_forest import compile_random_forest
from .xgboost import compile_xgboost


def compile_model(model, domain: Domain) -> Encoding:
    """Select appropriate compiler based on model type."""
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    if isinstance(model, DecisionTreeClassifier):
        return compile_decision_tree(model, domain)
    if isinstance(model, (RandomForestClassifier, ExtraTreesClassifier)):
        return compile_random_forest(model, domain)
    if isinstance(model, GradientBoostingClassifier):
        return compile_gradient_boosting(model, domain)

    try:
        from xgboost import XGBClassifier
        if isinstance(model, XGBClassifier):
            return compile_xgboost(model, domain)
    except ImportError:
        pass

    raise NotImplementedError(f"Model type {type(model).__name__} is not yet supported")


__all__ = [
    "compile_model",
    "compile_decision_tree",
    "compile_tree",
    "compile_random_forest",
    "compile_gradient_boosting",
    "compile_xgboost",
]
