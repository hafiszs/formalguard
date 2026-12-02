"""Compiler for scikit-learn GradientBoostingClassifier."""
from __future__ import annotations

from typing import Any

import numpy as np
import z3

from .._numeric import exact_real
from ..domain import Domain
from ..encoding import Encoding
from ._tree_base import compile_sklearn_tree, validate_tree_model, z3_argmax


def compile_gradient_boosting(clf, domain: Domain, suffix: str = "") -> Encoding:
    """Translate GradientBoostingClassifier into a Z3 formula.

    Scikit-learn convention:
      - Binary classification (2 classes):
          raw_score = F_0 + learning_rate * sum_{m=0}^{M-1} h_m(x)
          predict() chooses class 1 if raw_score > 0 else class 0.
      - Multiclass classification (K >= 3 classes):
          For each class c:
            raw_score_c = F_{0,c} + learning_rate * sum_{m=0}^{M-1} h_{m,c}(x)
          predict() chooses z3_argmax([raw_score_0, ..., raw_score_{K-1}]).
    """
    validate_tree_model(clf, domain)

    inputs = domain.z3_vars(suffix)
    names = domain.names
    n_features = len(names)
    n_classes = len(clf.classes_)

    # Verify that init prediction is constant across inputs
    zero_in = np.zeros((1, n_features), dtype=np.float32)
    one_in = np.ones((1, n_features), dtype=np.float32)
    init_zero = clf._raw_predict_init(zero_in)[0]
    init_one = clf._raw_predict_init(one_in)[0]
    if not np.allclose(init_zero, init_one):
        raise NotImplementedError(
            "GradientBoostingClassifier with non-constant custom init estimators is not supported"
        )

    lr = exact_real(float(clf.learning_rate))

    if n_classes <= 2:
        # Binary classification: estimators_ has shape (n_estimators, 1)
        init_val = exact_real(float(init_zero[0]))
        stage_trees = clf.estimators_[:, 0]

        if len(stage_trees) == 0:
            margin = init_val
        else:
            tree_exprs = []
            for est in stage_trees:
                t = est.tree_

                def leaf_fn(node_idx: int, tree_obj=t) -> Any:
                    return exact_real(float(tree_obj.value[node_idx, 0, 0]))

                tree_exprs.append(compile_sklearn_tree(t, inputs, names, leaf_fn))

            sum_trees = z3.Sum(*tree_exprs) if len(tree_exprs) > 1 else tree_exprs[0]
            margin = init_val + lr * sum_trees

        # In scikit-learn: class 1 if raw_predictions > 0 else class 0
        output_expr = z3.If(margin > exact_real(0), z3.IntVal(1), z3.IntVal(0))
    else:
        # Multiclass classification: estimators_ has shape (n_estimators, n_classes)
        class_scores = []
        for c in range(n_classes):
            init_c = exact_real(float(init_zero[c]))
            stage_trees_c = clf.estimators_[:, c]

            if len(stage_trees_c) == 0:
                score_c = init_c
            else:
                tree_exprs_c = []
                for est in stage_trees_c:
                    t = est.tree_

                    def leaf_fn(node_idx: int, tree_obj=t) -> Any:
                        return exact_real(float(tree_obj.value[node_idx, 0, 0]))

                    tree_exprs_c.append(compile_sklearn_tree(t, inputs, names, leaf_fn))

                sum_c = z3.Sum(*tree_exprs_c) if len(tree_exprs_c) > 1 else tree_exprs_c[0]
                score_c = init_c + lr * sum_c

            class_scores.append(score_c)

        output_expr = z3_argmax(class_scores)

    return Encoding(
        domain=domain,
        inputs=inputs,
        output=output_expr,
        classes=clf.classes_.tolist(),
        model=clf,
    )
