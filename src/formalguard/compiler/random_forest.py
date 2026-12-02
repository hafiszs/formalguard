"""Compiler for scikit-learn RandomForestClassifier and ExtraTreesClassifier."""
from __future__ import annotations

from typing import Any

import numpy as np
import z3

from .._numeric import exact_real
from ..domain import Domain
from ..encoding import Encoding
from ._tree_base import compile_sklearn_tree, validate_tree_model, z3_argmax


def compile_random_forest(clf, domain: Domain, suffix: str = "") -> Encoding:
    """Translate RandomForestClassifier or ExtraTreesClassifier into a Z3 formula.

    Scikit-learn convention:
      - predict() selects the class with the highest average leaf probability across all trees (soft voting).
      - For each tree e and leaf node i: P_e(class=c) = value[i, 0, c] / sum(value[i, 0]).
      - Since dividing by n_estimators does not alter argmax, class_score[c] is the sum of leaf probabilities.
      - Final output is z3_argmax(class_scores).
    """
    validate_tree_model(clf, domain)

    inputs = domain.z3_vars(suffix)
    names = domain.names
    n_classes = len(clf.classes_)

    if n_classes == 1:
        return Encoding(
            domain=domain,
            inputs=inputs,
            output=z3.IntVal(0),
            classes=clf.classes_.tolist(),
            model=clf,
        )

    estimators = clf.estimators_
    if len(estimators) == 0:
        raise ValueError("Random forest has 0 estimators")

    class_scores = []
    for c in range(n_classes):
        tree_probs_c = []
        for est in estimators:
            t = est.tree_

            def leaf_fn(node_idx: int, c_idx=c, tree_obj=t) -> Any:
                val = tree_obj.value[node_idx, 0]
                total = float(np.sum(val))
                prob = float(val[c_idx]) / total if total > 0 else 0.0
                return exact_real(prob)

            tree_expr = compile_sklearn_tree(t, inputs, names, leaf_fn)
            tree_probs_c.append(tree_expr)

        if len(tree_probs_c) == 1:
            score_c = tree_probs_c[0]
        else:
            score_c = z3.Sum(*tree_probs_c)
        class_scores.append(score_c)

    output_expr = z3_argmax(class_scores)

    return Encoding(
        domain=domain,
        inputs=inputs,
        output=output_expr,
        classes=clf.classes_.tolist(),
        model=clf,
    )
