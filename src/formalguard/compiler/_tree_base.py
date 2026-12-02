"""Shared utilities for compiling tree-based models to Z3."""
from __future__ import annotations

from typing import Any, Callable

import z3
from sklearn.utils.validation import check_is_fitted

from .._numeric import exact_real
from ..domain import Domain


def validate_tree_model(clf: Any, domain: Domain) -> None:
    """Validate that the model is fitted and feature names/count match the Domain."""
    check_is_fitted(clf)
    if hasattr(clf, "n_outputs_") and clf.n_outputs_ != 1:
        raise NotImplementedError("Only single-output classifiers are supported")

    names = domain.names
    if clf.n_features_in_ != len(names):
        raise ValueError(
            f"Model was fitted with {clf.n_features_in_} features, but Domain has {len(names)}"
        )
    trained_names = getattr(clf, "feature_names_in_", None)
    if trained_names is not None and list(trained_names) != names:
        raise ValueError(
            "Domain feature names/ordering do not match training data.\n"
            f"  model : {list(trained_names)}\n  domain: {names}"
        )


def compile_indexed_tree(
    left: Any,
    right: Any,
    features: Any,
    thresholds: Any,
    inputs: dict[str, Any],
    feature_names: list[str],
    leaf_fn: Callable[[int], Any],
    *,
    strict_lt: bool = False,
) -> Any:
    """Translate array-indexed tree nodes into a nested z3.If expression.

    Processing runs backwards from node_count - 1 down to 0, ensuring children are compiled
    before their parents without recursion.
    strict_lt=False uses `x <= threshold` (scikit-learn convention).
    strict_lt=True uses `x < threshold` (XGBoost convention).
    """
    node_count = len(left)
    exprs: list = [None] * node_count

    for i in range(node_count - 1, -1, -1):
        if left[i] == -1:  # Leaf node
            exprs[i] = leaf_fn(i)
        else:
            if left[i] <= i or right[i] <= i:
                raise ValueError("Unexpected tree topology (child index precedes parent)")
            x = inputs[feature_names[features[i]]]
            x_real = z3.ToReal(x) if x.is_int() else x
            thr = exact_real(thresholds[i])
            cond = (x_real < thr) if strict_lt else (x_real <= thr)
            exprs[i] = z3.If(cond, exprs[left[i]], exprs[right[i]])

    return exprs[0]


def compile_sklearn_tree(
    tree: Any,
    inputs: dict[str, Any],
    feature_names: list[str],
    leaf_fn: Callable[[int], Any],
) -> Any:
    """Translate a scikit-learn Tree object into a nested z3.If expression."""
    return compile_indexed_tree(
        tree.children_left,
        tree.children_right,
        tree.feature,
        tree.threshold,
        inputs,
        feature_names,
        leaf_fn,
        strict_lt=False,
    )


def z3_argmax(scores: list[Any]) -> Any:
    """Return a Z3 Int expression representing the index of the maximum score.

    Ties are broken in favor of the lowest index, strictly matching numpy.argmax.
    """
    if not scores:
        raise ValueError("scores list cannot be empty")
    if len(scores) == 1:
        return z3.IntVal(0)

    best_idx = z3.IntVal(0)
    best_score = scores[0]

    for c in range(1, len(scores)):
        is_strictly_better = scores[c] > best_score
        best_idx = z3.If(is_strictly_better, z3.IntVal(c), best_idx)
        best_score = z3.If(is_strictly_better, scores[c], best_score)

    return best_idx
