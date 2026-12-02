"""Compiler for XGBoost XGBClassifier."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import z3

from .._numeric import exact_real
from ..domain import Domain
from ..encoding import Encoding
from ._tree_base import compile_indexed_tree, validate_tree_model, z3_argmax


def _parse_base_scores(raw_config: dict[str, Any], objective: str, n_classes: int) -> list[float]:
    """Extract initial margin values (F_0) from XGBoost's JSON learner parameters."""
    bs_raw = raw_config["learner"]["learner_model_param"]["base_score"]
    cleaned = bs_raw.strip().strip("[]")
    values = [float(v) for v in cleaned.split(",") if v.strip()]

    if objective == "binary:logistic":
        p = values[0]
        if not (0.0 < p < 1.0):
            raise ValueError(f"XGBoost binary:logistic base_score must be in (0, 1), got {p}")
        return [math.log(p / (1.0 - p))]
    if objective == "binary:logitraw":
        return [values[0]]
    if objective in ("multi:softprob", "multi:softmax"):
        if len(values) == 1:
            return [values[0]] * n_classes
        if len(values) == n_classes:
            return values
        raise ValueError(f"Unexpected base_score length {len(values)} for {n_classes} classes")

    raise NotImplementedError(f"XGBoost objective {objective!r} is not supported")


def _compile_xgb_tree(tree_dict: dict[str, Any], inputs: dict[str, Any], names: list[str]) -> Any:
    """Compile a single XGBoost JSON tree object into a Z3 Real expression."""
    split_types = tree_dict.get("split_type", [])
    if any(st != 0 for st in split_types):
        raise NotImplementedError(
            "Categorical splits in XGBoost are not supported; encode categorical features numerically."
        )

    left = tree_dict["left_children"]
    right = tree_dict["right_children"]
    features = tree_dict["split_indices"]
    # Cast conditions to float32 to match XGBoost's C++ float32 split/leaf precision
    thresholds = [float(np.float32(v)) for v in tree_dict["split_conditions"]]

    def leaf_fn(node_idx: int) -> Any:
        return exact_real(thresholds[node_idx])

    return compile_indexed_tree(
        left,
        right,
        features,
        thresholds,
        inputs,
        names,
        leaf_fn,
        strict_lt=True,
    )


def compile_xgboost(clf, domain: Domain, suffix: str = "") -> Encoding:
    """Translate XGBClassifier into an exact Z3 formula.

    XGBoost convention:
      - Internal numerical splits branch left (`yes`) when `x < threshold`, else right (`no`).
      - Binary (`binary:logistic` / `binary:logitraw`):
          margin = F_0 + sum(tree_leaf_values)
          predict() selects class 1 if margin > 0 else class 0.
      - Multiclass (`multi:softprob` / `multi:softmax`):
          Each tree belongs to a class group via `tree_info[t_idx]`.
          For each class c: score_c = F_{0,c} + sum(trees for class c)
          predict() selects z3_argmax(class_scores).
    """
    validate_tree_model(clf, domain)

    inputs = domain.z3_vars(suffix)
    names = domain.names
    raw_model = json.loads(clf.get_booster().save_raw(raw_format="json"))
    objective = raw_model["learner"]["objective"]["name"]
    n_classes = len(clf.classes_)

    init_margins = _parse_base_scores(raw_model, objective, n_classes)
    gb_model = raw_model["learner"]["gradient_booster"]["model"]
    trees = gb_model.get("trees", [])
    tree_info = gb_model.get("tree_info", [])

    if objective in ("binary:logistic", "binary:logitraw"):
        init_val = exact_real(init_margins[0])
        if not trees:
            margin = init_val
        else:
            tree_exprs = [_compile_xgb_tree(t, inputs, names) for t in trees]
            sum_expr = z3.Sum(*tree_exprs) if len(tree_exprs) > 1 else tree_exprs[0]
            margin = init_val + sum_expr
        # binary:logistic passes raw margin through sigmoid -> class 1 iff margin > 0
        # binary:logitraw leaves margin untransformed -> XGBClassifier.predict thresholds at 0.5
        cutoff = exact_real(0) if objective == "binary:logistic" else exact_real(0.5)
        output_expr = z3.If(margin > cutoff, z3.IntVal(1), z3.IntVal(0))
    else:
        grouped_trees: list[list[Any]] = [[] for _ in range(n_classes)]
        for t_idx, t in enumerate(trees):
            cls_idx = int(tree_info[t_idx])
            grouped_trees[cls_idx].append(_compile_xgb_tree(t, inputs, names))

        class_scores = []
        for c in range(n_classes):
            init_c = exact_real(init_margins[c])
            exprs_c = grouped_trees[c]
            if not exprs_c:
                score_c = init_c
            else:
                sum_c = z3.Sum(*exprs_c) if len(exprs_c) > 1 else exprs_c[0]
                score_c = init_c + sum_c
            class_scores.append(score_c)

        output_expr = z3_argmax(class_scores)

    return Encoding(
        domain=domain,
        inputs=inputs,
        output=output_expr,
        classes=clf.classes_.tolist(),
        model=clf,
    )
