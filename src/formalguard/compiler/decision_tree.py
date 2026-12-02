"""Compiler for scikit-learn DecisionTreeClassifier."""
from __future__ import annotations

from typing import Any

import numpy as np
import z3

from ..domain import Domain
from ..encoding import Encoding
from ._tree_base import compile_sklearn_tree, validate_tree_model


def compile_decision_tree(clf, domain: Domain, suffix: str = "") -> Encoding:
    """Translate DecisionTreeClassifier into nested z3.If(...) expressions.

    Scikit-learn convention: x[feature] <= threshold -> left child, else -> right child.
    Leaf: class = argmax(value) (ties broken by lowest class index, matching sklearn).
    """
    validate_tree_model(clf, domain)

    inputs = domain.z3_vars(suffix)
    names = domain.names
    t = clf.tree_

    def leaf_fn(node_idx: int) -> Any:
        return z3.IntVal(int(np.argmax(t.value[node_idx, 0])))

    root_expr = compile_sklearn_tree(t, inputs, names, leaf_fn)

    return Encoding(
        domain=domain,
        inputs=inputs,
        output=root_expr,
        classes=clf.classes_.tolist(),
        model=clf,
    )


# Alias for backwards compatibility
compile_tree = compile_decision_tree
