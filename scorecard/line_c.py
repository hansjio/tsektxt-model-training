"""Line C: Training-corpus association using frozen predictor categories.

Fits L2 logistic regression with 5-fold stratified CV on the internal training split
(features = presence and rate of each category), predicting the source-based label
(1 = not_credible, 0 = credible for target y = (label == 0)), and ranks categories
by grouped permutation importance (mean drop in held-out ROC-AUC).

Labelled explicitly: "predicts the source-based label on formal news" (association, not cause).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorecard.categories import (  # noqa: E402
    CATEGORY_ORDER,
    FROZEN_DATE,
    extract_category_features,
)

DEFAULT_TRAIN_CSV = Path(r"E:\repos\tsektxt-model-training\data\processed\train.csv")
DEFAULT_SEED = 42
DEFAULT_FOLDS = 5
DEFAULT_PERM_REPEATS = 10


def build_feature_matrix(texts: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Return (X, feature_names) with [presence_<cat>, rate_<cat>] for each category."""
    feat_names: list[str] = []
    for cat in CATEGORY_ORDER:
        feat_names.append(f"presence_{cat}")
        feat_names.append(f"rate_{cat}")

    rows = []
    for text in texts:
        d = extract_category_features(text)
        rows.append([d[name] for name in feat_names])
    return np.asarray(rows, dtype=np.float64), feat_names


def run_line_c(
    texts: Sequence[str],
    labels: Sequence[int],
    out_path: Path,
    n_splits: int = DEFAULT_FOLDS,
    n_perm_repeats: int = DEFAULT_PERM_REPEATS,
    c_reg: float = 1.0,
    seed: int = DEFAULT_SEED,
    input_path: str = "",
) -> dict:
    """Fit 5-fold CV L2 logistic regression and compute grouped permutation importance."""
    t0 = time.perf_counter()
    X, feat_names = build_feature_matrix(texts)
    raw_labels = np.asarray(labels, dtype=int)
    # Target y = 1 when NOT credible (label == 0), matching repo positive_label convention.
    y = (raw_labels == 0).astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)

    fold_aucs: list[float] = []
    fold_accs: list[float] = []
    oof_probs = np.zeros(len(y), dtype=np.float64)
    cat_drops = {cat: [] for cat in CATEGORY_ORDER}
    coef_accum = np.zeros(len(feat_names), dtype=np.float64)

    for train_idx, val_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_va = scaler.transform(X[val_idx])
        y_tr, y_va = y[train_idx], y[val_idx]

        clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y_tr)
        coef_accum += clf.coef_[0]

        probs = clf.predict_proba(X_va)[:, 1]
        oof_probs[val_idx] = probs
        base_auc = float(roc_auc_score(y_va, probs))
        fold_aucs.append(base_auc)
        fold_accs.append(float(accuracy_score(y_va, (probs >= 0.5).astype(int))))

        # Grouped permutation importance: permute (presence_<cat>, rate_<cat>) together.
        for cat_idx, cat in enumerate(CATEGORY_ORDER):
            cols = [2 * cat_idx, 2 * cat_idx + 1]
            drops_this_fold = []
            for _ in range(n_perm_repeats):
                X_perm = X_va.copy()
                perm = rng.permutation(len(val_idx))
                X_perm[:, cols] = X_perm[perm][:, cols]
                perm_probs = clf.predict_proba(X_perm)[:, 1]
                drops_this_fold.append(base_auc - float(roc_auc_score(y_va, perm_probs)))
            cat_drops[cat].append(float(np.mean(drops_this_fold)))

    mean_coefs = coef_accum / n_splits
    oof_auc = float(roc_auc_score(y, oof_probs))
    maj_acc = float(max(np.mean(y == 0), np.mean(y == 1)))

    categories_out: dict[str, dict] = {}
    for cat_idx, cat in enumerate(CATEGORY_ORDER):
        pres_col = 2 * cat_idx
        rate_col = 2 * cat_idx + 1
        drops = np.asarray(cat_drops[cat], dtype=np.float64)
        presence_share = float(np.mean(X[:, pres_col]))
        mean_rate = float(np.mean(X[:, rate_col]))
        categories_out[cat] = {
            "category": cat,
            "n_present": int(np.sum(X[:, pres_col])),
            "presence_share": round(presence_share, 6),
            "mean_rate": round(mean_rate, 6),
            "mean_auc_drop": round(float(np.mean(drops)), 6),
            "sd_auc_drop_across_folds": round(float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0, 6),
            "std_coef_presence": round(float(mean_coefs[pres_col]), 6),
            "std_coef_rate": round(float(mean_coefs[rate_col]), 6),
            "rank": None,
        }

    ranked = sorted(
        CATEGORY_ORDER,
        key=lambda c: (-categories_out[c]["mean_auc_drop"], c),
    )
    for rank_idx, cat in enumerate(ranked, start=1):
        categories_out[cat]["rank"] = rank_idx

    result = {
        "line": "line_c_training_association",
        "label": "predicts the source-based label on formal news",
        "frozen_date": FROZEN_DATE,
        "input_csv": input_path,
        "n_rows": int(len(y)),
        "label_counts": {
            "0_not_credible": int(np.sum(raw_labels == 0)),
            "1_credible": int(np.sum(raw_labels == 1)),
        },
        "target_positive_class": "0_not_credible",
        "model": f"L2 LogisticRegression (C={c_reg}, StandardScaler inside folds)",
        "cv_folds": n_splits,
        "n_perm_repeats": n_perm_repeats,
        "seed": seed,
        "cv_roc_auc_mean": round(float(np.mean(fold_aucs)), 6),
        "cv_roc_auc_sd": round(float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0, 6),
        "oof_roc_auc": round(oof_auc, 6),
        "cv_accuracy_mean": round(float(np.mean(fold_accs)), 6),
        "majority_class_accuracy": round(maj_acc, 6),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "notes": [
            "Predicts the source-based label on formal news (training split).",
            "Labels in the training corpus follow the source website/outlet reputation, not claim truth.",
            "Single seed; cross-validated association, not cause.",
        ],
        "ranked_order": ranked,
        "categories": categories_out,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description="Run Line C training-corpus association ranking.")
    ap.add_argument("--csv", default=str(DEFAULT_TRAIN_CSV))
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    ap.add_argument("--n-perm", type=int, default=DEFAULT_PERM_REPEATS)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    csv_path = Path(args.csv)
    texts: list[str] = []
    labels: list[int] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            texts.append(str(r["text"]))
            labels.append(int(float(r["label"])))

    res = run_line_c(
        texts=texts,
        labels=labels,
        out_path=Path(args.out),
        n_splits=args.folds,
        n_perm_repeats=args.n_perm,
        c_reg=args.C,
        seed=args.seed,
        input_path=str(csv_path),
    )
    print(f"wrote {args.out} (CV AUC={res['cv_roc_auc_mean']:.4f}) in {res['runtime_seconds']:.1f}s")
    return res


if __name__ == "__main__":
    main()
