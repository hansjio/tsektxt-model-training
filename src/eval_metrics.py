"""Shared evaluation metrics (one definition for train.py, baseline.py and evaluate_external.py).

Not credible (label 0) is the positive class: pass pos = cfg["labels"]["positive_label"].
Needs only scikit-learn, so the TF-IDF baseline and the external evaluation do not import torch Trainer / datasets.
"""
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def metrics_from(y_true, y_pred, pos):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[pos], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_not_credible": float(p[0]), "recall_not_credible": float(r[0]), "f1_not_credible": float(f[0]),
        "macro_f1": float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]),
        "weighted_f1": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]),
        "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": confusion_matrix(y_true, y_pred, labels=[1 - pos, pos]).tolist(),
        "n": int(len(y_true)),
    }
