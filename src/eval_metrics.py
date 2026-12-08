"""Shared evaluation metrics for TsekTxt (revision v2).

Label convention: 1 = credible, 0 = not credible.
Not credible (label 0) is the positive class for binary metrics (pos = 0).
Explicitly reports per-class precision/recall/F1 for both classes alongside macro and weighted F1.
"""
from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def credible_first_to_not_credible_first(cm_credible_first: list[list[int]]) -> list[list[int]]:
    """Convert [[TN, FP], [FN, TP]] (labels=[1, 0]) to [[TP, FN], [FP, TN]] (labels=[0, 1])."""
    tn, fp = cm_credible_first[0]
    fn, tp = cm_credible_first[1]
    return [[tp, fn], [fp, tn]]


def metrics_from(y_true, y_pred, pos: int = 0) -> dict:
    """Compute summary and per-class metrics with explicit class-0/class-1 keys."""
    if pos != 0:
        raise ValueError(f"TsekTxt convention requires positive_label=0 (not credible); got {pos}")
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    cm_cf = confusion_matrix(y_true, y_pred, labels=[1, 0]).tolist()
    cm_ncf = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    assert credible_first_to_not_credible_first(cm_cf) == cm_ncf
    return {
        "positive_label": 0,
        "label_mapping": {"0": "not_credible", "1": "credible"},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_not_credible": float(p[0]),
        "recall_not_credible": float(r[0]),
        "f1_not_credible": float(f[0]),
        "support_not_credible": int(sup[0]),
        "precision_credible": float(p[1]),
        "recall_credible": float(r[1]),
        "f1_credible": float(f[1]),
        "support_credible": int(sup[1]),
        "macro_f1": float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]),
        "weighted_f1": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]),
        "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": cm_cf,
        "confusion_matrix_[[tp,fn],[fp,tn]]_not_credible_first": cm_ncf,
        "n": int(len(y_true)),
    }
