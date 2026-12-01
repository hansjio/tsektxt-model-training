"""Fixed, pre-label predictor ranking for Taglish election misinformation posts.

Ranks frozen content, engagement, source, and optional transformer score blocks
against human labels (y = 1 when NOT credible, i.e. clean_annotations label == 0)
using nested L2 logistic regression, held-out permutation importance, bootstrap CIs,
label-shuffle permutation tests, paired block comparisons, and collection-route checks.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform as py_platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_features import NEVER_FEATURES, build_features  # noqa: E402

# Frozen feature blocks (must match predictors/FEATURES.md; frozen 2026-12-01)
CONTENT_FEATURES = [
    "log_words",
    "has_exclaim",
    "has_question",
    "caps_word_ratio",
    "has_hearsay",
    "mentions_politician",
    "tl_ratio",
    "has_url",
]
ENGAGEMENT_FEATURES = [
    "reactions_log1p",
    "shares_log1p",
    "comments_log1p",
]
SOURCE_FEATURES = [
    "platform",
    "source_type",
]

NUMERIC_CONTINUOUS_FEATURES = {
    "log_words",
    "caps_word_ratio",
    "tl_ratio",
    "reactions_log1p",
    "shares_log1p",
    "comments_log1p",
}
BINARY_FEATURES = {
    "has_exclaim",
    "has_question",
    "has_hearsay",
    "mentions_politician",
    "has_url",
}
CATEGORICAL_FEATURES = {"platform", "source_type"}

FORBIDDEN_COLUMNS = set(NEVER_FEATURES) | {
    "factcheck_link",
    "all_factcheck_urls",
    "has_factcheck_link",
    "route_has_factcheck_link",
    "collector",
    "post_id",
    "final_label",
    "label",
    "y",
    "id",
    "url",
    "text",
}

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
OUTER_SPLITS = 5
OUTER_REPEATS = 20
INNER_SPLITS = 5
MIN_LEVEL_COUNT = 5
GUARD_MIN_N = 100
GUARD_MIN_CLASS = 30
WARN_SMALL_CLASS = 40
RARE_LEVEL_LABEL = "other"
BLANK_LEVEL_LABEL = "unknown"

C_BLUE = "#0072B2"
C_RED = "#D55E00"


def _fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC AUC rapidly for binary y_true in {0, 1} using rank statistics."""
    n1 = int(y_true.sum())
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y_true[order]
    # Average ranks for tied scores
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = ranks[sorted_y == 1].sum()
    return float((rank_sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _fast_logloss(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Binary log loss clipped identically to sklearn precision bounds."""
    p = np.clip(p_pred, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _assert_no_forbidden_features(features: list[str]) -> None:
    """Fail loudly if any forbidden or non-frozen feature name enters a model."""
    bad = set(features).intersection(FORBIDDEN_COLUMNS)
    if bad:
        raise AssertionError(f"Forbidden feature(s) attempted to enter model: {sorted(bad)}")
    allowed = set(CONTENT_FEATURES) | set(ENGAGEMENT_FEATURES) | set(SOURCE_FEATURES)
    unknown = [f for f in features if f not in allowed and not f.startswith("model_score_")]
    if unknown:
        raise AssertionError(f"Non-frozen feature(s) attempted to enter model: {unknown}")


def _clean_cat_series(series: pd.Series) -> np.ndarray:
    vals = series.fillna("").astype(str).str.strip().replace("", BLANK_LEVEL_LABEL)
    return vals.to_numpy(dtype=object)


class FoldPreprocessor:
    """Fold-local imputer, scaler, and rare-category (<5 rows -> 'other') one-hot encoder."""

    def __init__(self, features: list[str]):
        _assert_no_forbidden_features(features)
        self.features = list(features)
        self.tl_median = 0.5
        self.num_binary_features: list[str] = []
        self.cat_features: list[str] = []
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.kept_levels: dict[str, set[str]] = {}
        self.cat_columns: dict[str, list[str]] = {}
        self.col_slices: dict[str, slice] = {}
        self.n_cols = 0

    def fit(self, df_train: pd.DataFrame) -> "FoldPreprocessor":
        self.num_binary_features = [f for f in self.features if f not in CATEGORICAL_FEATURES]
        self.cat_features = [f for f in self.features if f in CATEGORICAL_FEATURES]
        self.means = {}
        self.stds = {}
        self.kept_levels = {}
        self.cat_columns = {}
        self.col_slices = {}

        if "tl_ratio" in self.num_binary_features:
            arr_tl = df_train["tl_ratio"].to_numpy(dtype=np.float64)
            valid = arr_tl[~np.isnan(arr_tl)]
            self.tl_median = float(np.median(valid)) if len(valid) else 0.5

        col_idx = 0
        for f in self.num_binary_features:
            arr = df_train[f].to_numpy(dtype=np.float64)
            if f == "tl_ratio":
                arr = np.where(np.isnan(arr), self.tl_median, arr)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=0))
            if sd <= 1e-12:
                sd = 1.0
            self.means[f] = mu
            self.stds[f] = sd
            self.col_slices[f] = slice(col_idx, col_idx + 1)
            col_idx += 1

        for c in self.cat_features:
            vals = _clean_cat_series(df_train[c])
            unique, counts = np.unique(vals, return_counts=True)
            kept = {str(u) for u, cnt in zip(unique, counts) if cnt >= MIN_LEVEL_COUNT}
            has_rare = any(cnt < MIN_LEVEL_COUNT for cnt in counts)
            if not kept:
                # Fallback if all levels have <5 rows in fold
                kept = {RARE_LEVEL_LABEL}
            self.kept_levels[c] = kept
            cols = sorted(kept)
            if has_rare and RARE_LEVEL_LABEL not in cols:
                cols.append(RARE_LEVEL_LABEL)
                cols = sorted(cols)
            self.cat_columns[c] = cols
            self.col_slices[c] = slice(col_idx, col_idx + len(cols))
            col_idx += len(cols)

        self.n_cols = col_idx
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        out = np.zeros((n, self.n_cols), dtype=np.float64)
        for f in self.num_binary_features:
            arr = df[f].to_numpy(dtype=np.float64)
            if f == "tl_ratio":
                arr = np.where(np.isnan(arr), self.tl_median, arr)
            out[:, self.col_slices[f].start] = (arr - self.means[f]) / self.stds[f]

        for c in self.cat_features:
            vals = _clean_cat_series(df[c])
            kept = self.kept_levels[c]
            cols = self.cat_columns[c]
            col_map = {lvl: j for j, lvl in enumerate(cols)}
            start = self.col_slices[c].start
            for i, v in enumerate(vals):
                mapped = v if v in kept else RARE_LEVEL_LABEL
                j = col_map.get(mapped)
                if j is not None:
                    out[i, start + j] = 1.0
        return out


def _fit_logreg(X: np.ndarray, y: np.ndarray, c: float, seed: int) -> LogisticRegression:
    clf = LogisticRegression(
        C=c,
        l1_ratio=0.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight=None,
        random_state=seed,
    )
    clf.fit(X, y)
    return clf


def _select_best_c(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    features: list[str],
    seed: int,
    inner_splits: int = INNER_SPLITS,
) -> float:
    """Select C from C_GRID by inner stratified 5-fold CV minimizing log loss."""
    skf_in = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    loss_sums = np.zeros(len(C_GRID), dtype=np.float64)
    n_valid_folds = 0
    for itr, ival in skf_in.split(np.zeros(len(y_train)), y_train):
        if len(np.unique(y_train[itr])) < 2 or len(np.unique(y_train[ival])) < 2:
            continue
        prep = FoldPreprocessor(features).fit(df_train.iloc[itr])
        Z_itr = prep.transform(df_train.iloc[itr])
        Z_ival = prep.transform(df_train.iloc[ival])
        y_itr = y_train[itr]
        y_ival = y_train[ival]
        for ci, c in enumerate(C_GRID):
            clf = _fit_logreg(Z_itr, y_itr, c, seed)
            p_val = clf.predict_proba(Z_ival)[:, 1]
            loss_sums[ci] += _fast_logloss(y_ival, p_val)
        n_valid_folds += 1
    if n_valid_folds == 0:
        return 1.0
    return float(C_GRID[int(np.argmin(loss_sums))])


def check_guard(y: np.ndarray) -> dict:
    """Apply Decision 11 guard: n >= 100 and >= 30 in each class; warn if < 40."""
    n = int(len(y))
    n_nc = int((y == 1).sum())
    n_cred = int((y == 0).sum())
    min_cls = min(n_nc, n_cred)
    counts = {"n": n, "n_not_credible": n_nc, "n_credible": n_cred}
    if n < GUARD_MIN_N or min_cls < GUARD_MIN_CLASS:
        return {
            "allowed": False,
            "status": "not_enough_data",
            "counts": counts,
            "warning": f"Guard triggered: n={n} (need >= {GUARD_MIN_N}), "
                       f"smaller class={min_cls} (need >= {GUARD_MIN_CLASS}).",
        }
    warn = None
    if min_cls < WARN_SMALL_CLASS:
        warn = f"Smaller class has {min_cls} rows (< {WARN_SMALL_CLASS}); intervals may be wide."
    return {"allowed": True, "status": "fitted", "counts": counts, "warning": warn}


def _single_nested_cv_auc(
    df: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    seed: int,
) -> float:
    """One 5-fold outer stratified CV repeat with inner 5-fold C selection (used in label-shuffle)."""
    skf_out = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=seed)
    aucs = []
    for fold_i, (tr, te) in enumerate(skf_out.split(np.zeros(len(y)), y)):
        df_tr, df_te = df.iloc[tr], df.iloc[te]
        y_tr, y_te = y[tr], y[te]
        best_c = _select_best_c(df_tr, y_tr, features, seed=seed + 17 + fold_i)
        prep = FoldPreprocessor(features).fit(df_tr)
        Z_tr = prep.transform(df_tr)
        Z_te = prep.transform(df_te)
        clf = _fit_logreg(Z_tr, y_tr, best_c, seed=seed)
        p_te = clf.predict_proba(Z_te)[:, 1]
        aucs.append(_fast_auc(y_te, p_te))
    return float(np.nanmean(aucs))


def evaluate_nested_cv(
    df: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    seed: int,
    n_repeats: int = OUTER_REPEATS,
    n_imp_perm: int = 10,
    compute_importance: bool = True,
) -> dict:
    """Run repeated stratified 5-fold outer CV with inner 5-fold C tuning and permutation importance."""
    _assert_no_forbidden_features(features)
    rskf = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=n_repeats, random_state=seed)
    rng = np.random.default_rng(seed + 1)

    fold_aucs, fold_briers, fold_losses, fold_accs = [], [], [], []
    chosen_c_counts = {str(c): 0 for c in C_GRID}
    imp_drops = {f: [] for f in features}

    for fold_idx, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        df_tr, df_te = df.iloc[tr], df.iloc[te]
        y_tr, y_te = y[tr], y[te]
        best_c = _select_best_c(df_tr, y_tr, features, seed=seed + 1000 + fold_idx)
        chosen_c_counts[str(best_c)] += 1

        prep = FoldPreprocessor(features).fit(df_tr)
        Z_tr = prep.transform(df_tr)
        Z_te = prep.transform(df_te)
        clf = _fit_logreg(Z_tr, y_tr, best_c, seed=seed)

        p_te = clf.predict_proba(Z_te)[:, 1]
        auc_base = float(roc_auc_score(y_te, p_te))
        fold_aucs.append(auc_base)
        fold_briers.append(float(brier_score_loss(y_te, p_te)))
        fold_losses.append(float(log_loss(y_te, p_te, labels=[0, 1])))
        fold_accs.append(float(accuracy_score(y_te, (p_te >= 0.5).astype(int))))

        if compute_importance:
            n_te = len(y_te)
            for f in features:
                sl = prep.col_slices[f]
                drops_f = []
                Z_perm = Z_te.copy()
                orig_block = Z_te[:, sl].copy()
                for _ in range(n_imp_perm):
                    perm_order = rng.permutation(n_te)
                    Z_perm[:, sl] = orig_block[perm_order]
                    p_perm = clf.predict_proba(Z_perm)[:, 1]
                    drops_f.append(auc_base - _fast_auc(y_te, p_perm))
                Z_perm[:, sl] = orig_block
                imp_drops[f].append(float(np.mean(drops_f)))

    maj_acc = float(max(np.mean(y == 0), np.mean(y == 1)))
    metrics = {
        "roc_auc": float(np.mean(fold_aucs)),
        "roc_auc_fold_sd": float(np.std(fold_aucs, ddof=1)),
        "brier": float(np.mean(fold_briers)),
        "log_loss": float(np.mean(fold_losses)),
        "accuracy": float(np.mean(fold_accs)),
        "majority_class_accuracy": maj_acc,
    }
    imp_mean = {f: float(np.mean(imp_drops[f])) for f in features} if compute_importance else {}
    return {
        "metrics": metrics,
        "selected_C_counts": chosen_c_counts,
        "importance_mean": imp_mean,
    }


def _extract_odds_ratios(
    clf: LogisticRegression,
    prep: FoldPreprocessor,
    cat_refs: dict[str, str],
) -> dict[str, dict | float]:
    """Extract OR per feature: per-SD for numeric, 1-vs-0 for binary, level-vs-ref for categorical."""
    coefs = clf.coef_[0]
    ors: dict[str, dict | float] = {}
    for f in prep.num_binary_features:
        beta_std = float(coefs[prep.col_slices[f].start])
        if f in BINARY_FEATURES:
            ors[f] = float(np.exp(beta_std / prep.stds[f]))
        else:
            ors[f] = float(np.exp(beta_std))

    for c in prep.cat_features:
        cols = prep.cat_columns[c]
        sl = prep.col_slices[c]
        beta_map = {lvl: float(coefs[sl.start + j]) for j, lvl in enumerate(cols)}
        ref = cat_refs[c]
        if ref not in beta_map:
            ors[c] = {}
            continue
        beta_ref = beta_map[ref]
        ors[c] = {
            lvl: float(np.exp(b - beta_ref))
            for lvl, b in beta_map.items()
            if lvl != ref
        }
    return ors


def _determine_cat_refs(df: pd.DataFrame, features: list[str]) -> dict[str, str]:
    """Choose the modal category (>=5 rows globally if possible) as fixed reference level."""
    refs = {}
    for c in features:
        if c not in CATEGORICAL_FEATURES:
            continue
        vals = _clean_cat_series(df[c])
        unique, counts = np.unique(vals, return_counts=True)
        collapsed = np.array(
            [v if dict(zip(unique, counts)).get(v, 0) >= MIN_LEVEL_COUNT else RARE_LEVEL_LABEL for v in vals],
            dtype=object,
        )
        u2, c2 = np.unique(collapsed, return_counts=True)
        refs[c] = str(u2[int(np.argmax(c2))])
    return refs


def generate_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate shared bootstrap (in_bag, oob) indices ensuring both classes exist in bag and OOB."""
    rng = np.random.default_rng(seed + 5000)
    n = len(y)
    all_idx = np.arange(n)
    resamples = []
    attempts = 0
    max_attempts = max(n_boot * 20, 1000)
    while len(resamples) < n_boot and attempts < max_attempts:
        attempts += 1
        in_bag = rng.integers(0, n, size=n)
        y_in = y[in_bag]
        if min((y_in == 0).sum(), (y_in == 1).sum()) < INNER_SPLITS:
            continue
        in_mask = np.zeros(n, dtype=bool)
        in_mask[in_bag] = True
        oob = all_idx[~in_mask]
        if len(oob) < 2 or len(np.unique(y[oob])) < 2:
            continue
        resamples.append((in_bag, oob))
    if len(resamples) < n_boot:
        raise RuntimeError(f"Could only draw {len(resamples)}/{n_boot} valid bootstrap resamples.")
    return resamples


def _bootstrap_one_model(
    df: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    resamples: list[tuple[np.ndarray, np.ndarray]],
    cat_refs: dict[str, str],
    seed: int,
    n_oob_perm: int = 5,
) -> dict:
    """Compute bootstrap OOB AUC, OOB importance CIs, top-5 shares, and OR CIs."""
    _assert_no_forbidden_features(features)
    # Full-sample CV-tuned point estimate for odds ratios
    best_c_full = _select_best_c(df, y, features, seed=seed + 200)
    prep_full = FoldPreprocessor(features).fit(df)
    clf_full = _fit_logreg(prep_full.transform(df), y, best_c_full, seed=seed)
    or_point = _extract_odds_ratios(clf_full, prep_full, cat_refs)

    n_boot = len(resamples)
    oob_aucs = np.empty(n_boot, dtype=np.float64)
    oob_imps = {f: np.empty(n_boot, dtype=np.float64) for f in features}
    top5_counts = {f: 0 for f in features}
    or_samples: dict[str, list | dict[str, list]] = {}
    for f in features:
        if f in CATEGORICAL_FEATURES:
            or_samples[f] = {}
        else:
            or_samples[f] = []

    rng = np.random.default_rng(seed + 7000)

    for b, (in_bag, oob) in enumerate(resamples):
        df_in, y_in = df.iloc[in_bag], y[in_bag]
        df_oob, y_oob = df.iloc[oob], y[oob]
        best_c = _select_best_c(df_in, y_in, features, seed=seed + 10000 + b)
        prep = FoldPreprocessor(features).fit(df_in)
        Z_in = prep.transform(df_in)
        Z_oob = prep.transform(df_oob)
        clf = _fit_logreg(Z_in, y_in, best_c, seed=seed)

        p_oob = clf.predict_proba(Z_oob)[:, 1]
        auc_oob = _fast_auc(y_oob, p_oob)
        oob_aucs[b] = auc_oob

        # OOB permutation importance
        n_oob = len(y_oob)
        Z_perm = Z_oob.copy()
        drops_b = {}
        for f in features:
            sl = prep.col_slices[f]
            orig_block = Z_oob[:, sl].copy()
            d_list = []
            for _ in range(n_oob_perm):
                Z_perm[:, sl] = orig_block[rng.permutation(n_oob)]
                p_perm = clf.predict_proba(Z_perm)[:, 1]
                d_list.append(auc_oob - _fast_auc(y_oob, p_perm))
            Z_perm[:, sl] = orig_block
            val = float(np.mean(d_list))
            oob_imps[f][b] = val
            drops_b[f] = val

        ranked_b = sorted(features, key=lambda x: drops_b[x], reverse=True)
        for f in ranked_b[:5]:
            top5_counts[f] += 1

        ors_b = _extract_odds_ratios(clf, prep, cat_refs)
        for f in features:
            if f in CATEGORICAL_FEATURES:
                for lvl, val in ors_b[f].items():
                    or_samples[f].setdefault(lvl, []).append(val)
            else:
                or_samples[f].append(ors_b[f])

    def _ci(arr) -> list[float]:
        a = np.asarray(arr, dtype=np.float64)
        a = a[~np.isnan(a)]
        if len(a) == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    imp_ci = {f: _ci(oob_imps[f]) for f in features}
    top5_share = {f: float(top5_counts[f] / n_boot) for f in features}

    odds_ratios_summary = {}
    for f in features:
        if f in CATEGORICAL_FEATURES:
            ref = cat_refs[f]
            levels_out = {}
            all_lvls = sorted(set(or_point[f].keys()) | set(or_samples[f].keys()))
            for lvl in all_lvls:
                pt = or_point[f].get(lvl)
                ci = _ci(or_samples[f].get(lvl, []))
                levels_out[lvl] = {"odds_ratio": pt, "ci95": ci, "n_boot_present": len(or_samples[f].get(lvl, []))}
            odds_ratios_summary[f] = {
                "scale": f"vs reference '{ref}'",
                "reference": ref,
                "levels": levels_out,
            }
        elif f in BINARY_FEATURES:
            odds_ratios_summary[f] = {
                "scale": "1 vs 0",
                "odds_ratio": or_point[f],
                "ci95": _ci(or_samples[f]),
            }
        else:
            odds_ratios_summary[f] = {
                "scale": "per 1 SD",
                "odds_ratio": or_point[f],
                "ci95": _ci(or_samples[f]),
            }

    return {
        "oob_aucs": oob_aucs,
        "importance_ci95": imp_ci,
        "top5_share": top5_share,
        "odds_ratios": odds_ratios_summary,
    }


def _shuffle_worker_batch(
    indices: list[int],
    df: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    seed: int,
) -> list[float]:
    """Worker function for parallel label-shuffle nested CV."""
    out = []
    with threadpool_limits(limits=1):
        for s in indices:
            rng = np.random.default_rng(seed + 100_000 + s)
            y_perm = rng.permutation(y)
            auc_s = _single_nested_cv_auc(df, y_perm, features, seed=seed + 200_000 + s)
            out.append(auc_s)
    return out


def run_label_shuffle_test(
    df: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    observed_auc: float,
    n_perm: int,
    seed: int,
    n_jobs: int = -1,
) -> dict:
    """Permutation test shuffling y n_perm times and repeating nested 5-fold CV."""
    if n_perm <= 0:
        return {"n_perm": 0, "skipped": True}
    workers = min(12, n_perm) if n_jobs == -1 else max(1, min(n_jobs, n_perm))
    batches = [list(range(k, n_perm, workers)) for k in range(workers)]
    results = Parallel(n_jobs=workers, backend="loky")(
        delayed(_shuffle_worker_batch)(batch, df, y, features, seed)
        for batch in batches
        if batch
    )
    null_aucs = np.array([val for sub in results for val in sub], dtype=np.float64)
    count = int(np.sum(null_aucs >= observed_auc))
    p_val = float((1 + count) / (1 + n_perm))
    return {
        "n_perm": int(n_perm),
        "observed_auc": float(observed_auc),
        "null_mean_auc": float(np.mean(null_aucs)),
        "null_sd_auc": float(np.std(null_aucs, ddof=1)) if n_perm > 1 else 0.0,
        "null_p95_auc": float(np.percentile(null_aucs, 95)),
        "count_ge_observed": count,
        "p_value": p_val,
    }


def run_full_model(
    name: str,
    df: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    resamples: list[tuple[np.ndarray, np.ndarray]] | None,
    seed: int,
    n_imp_perm: int = 10,
    n_oob_perm: int = 5,
    n_repeats: int = OUTER_REPEATS,
) -> tuple[dict, np.ndarray | None]:
    """Guard-checked model evaluation: nested CV + importance + bootstrap CIs."""
    guard = check_guard(y)
    if not guard["allowed"]:
        return {
            "model": name,
            "status": "not_enough_data",
            "counts": guard["counts"],
            "warning": guard["warning"],
            "features": list(features),
            "ranking": None,
        }, None

    cat_refs = _determine_cat_refs(df, features)
    nested = evaluate_nested_cv(
        df, y, features, seed=seed, n_repeats=n_repeats, n_imp_perm=n_imp_perm, compute_importance=True
    )
    boot = _bootstrap_one_model(
        df, y, features, resamples=resamples, cat_refs=cat_refs, seed=seed, n_oob_perm=n_oob_perm
    )

    ranked_features = sorted(features, key=lambda f: nested["importance_mean"][f], reverse=True)
    ranking = []
    for rank_idx, f in enumerate(ranked_features, start=1):
        ranking.append({
            "rank": rank_idx,
            "feature": f,
            "importance_auc_drop": nested["importance_mean"][f],
            "importance_ci95": boot["importance_ci95"][f],
            "top5_share": boot["top5_share"][f],
            "odds_ratios": boot["odds_ratios"][f],
        })

    out = {
        "model": name,
        "status": "fitted",
        "counts": guard["counts"],
        "warning": guard["warning"],
        "features": list(features),
        "metrics": nested["metrics"],
        "selected_C_counts": nested["selected_C_counts"],
        "ranking": ranking,
    }
    return out, boot["oob_aucs"]


def _paired_diff(
    label: str,
    row_scope: str,
    model_a: str,
    model_b: str,
    models_out: dict,
    oob_aucs_map: dict,
) -> dict | None:
    if model_a not in oob_aucs_map or model_b not in oob_aucs_map:
        return None
    if oob_aucs_map[model_a] is None or oob_aucs_map[model_b] is None:
        return None
    obs_diff = models_out[model_a]["metrics"]["roc_auc"] - models_out[model_b]["metrics"]["roc_auc"]
    boot_diff = oob_aucs_map[model_a] - oob_aucs_map[model_b]
    lo, hi = float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))
    return {
        "comparison": label,
        "row_scope": row_scope,
        "model_a": model_a,
        "model_b": model_b,
        "observed_auc_diff": float(obs_diff),
        "bootstrap_mean_diff": float(np.mean(boot_diff)),
        "ci95": [lo, hi],
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def plot_model_importance(model_res: dict, out_dir: Path, synthetic: bool) -> str:
    """Create horizontal importance plot (PNG 300 dpi + PDF) for one fitted model."""
    ranking = model_res["ranking"]
    items = ranking[::-1]  # highest at top
    feats = [r["feature"] for r in items]
    vals = np.array([r["importance_auc_drop"] for r in items], dtype=np.float64)
    ci_lo = np.array([r["importance_ci95"][0] for r in items], dtype=np.float64)
    ci_hi = np.array([r["importance_ci95"][1] for r in items], dtype=np.float64)
    xerr_lo = np.maximum(0.0, vals - ci_lo)
    xerr_hi = np.maximum(0.0, ci_hi - vals)

    fig_h = max(2.8, 0.34 * len(feats) + 1.3)
    fig, ax = plt.subplots(figsize=(6.8, fig_h))
    y_pos = np.arange(len(feats))
    colors = [C_BLUE if v > 0 else C_RED for v in vals]

    ax.barh(y_pos, vals, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.errorbar(
        vals,
        y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="none",
        ecolor="black",
        elinewidth=1.0,
        capsize=3,
    )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=8.5)
    ax.set_xlabel("Held-out ROC AUC drop when permuted (95% bootstrap OOB CI)", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    n = model_res["counts"]["n"]
    auc = model_res["metrics"]["roc_auc"]
    prefix = "[SYNTHETIC] " if synthetic else ""
    ax.set_title(
        f"{prefix}{model_res['model']} (n={n}, AUC={auc:.3f})\n"
        "Association with the human label, not cause",
        fontsize=9.5,
    )
    if synthetic:
        fig.text(
            0.5,
            0.5,
            "SYNTHETIC",
            fontsize=32,
            color="gray",
            alpha=0.18,
            ha="center",
            va="center",
            rotation=25,
        )

    fig.tight_layout()
    stem = f"fig_{model_res['model']}"
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    return f"{stem}.png"


def _join_model_preds(merged: pd.DataFrame, model_preds: list[tuple[str, str]]) -> tuple[pd.DataFrame, list[str]]:
    """Join repeatable --model-pred name=path prediction CSVs by post_id or id."""
    score_cols = []
    for name, path_str in model_preds:
        p = Path(path_str)
        pred_df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")

        if "prob_not_credible" in pred_df.columns:
            score = pred_df["prob_not_credible"].astype(float)
        elif "prob_credible" in pred_df.columns:
            score = 1.0 - pred_df["prob_credible"].astype(float)
        elif "prob_credible_calibrated" in pred_df.columns:
            score = 1.0 - pred_df["prob_credible_calibrated"].astype(float)
        elif f"{name}_p_credible" in pred_df.columns:
            score = 1.0 - pred_df[f"{name}_p_credible"].astype(float)
        else:
            raise ValueError(
                f"Prediction file {p} for '{name}' lacks prob_not_credible / prob_credible / "
                f"prob_credible_calibrated / {name}_p_credible."
            )

        col = f"model_score_{name}"
        tmp = pd.DataFrame({col: score})
        if "y_true" in pred_df.columns:
            tmp["_pred_y_true"] = pred_df["y_true"].astype(int)

        if "post_id" in pred_df.columns:
            tmp["post_id"] = pred_df["post_id"].astype(str)
            if merged["post_id"].duplicated().any() and "url" in pred_df.columns and "url" in merged.columns:
                tmp["url"] = pred_df["url"].astype(str)
                joined = merged.merge(tmp, on=["post_id", "url"], how="left")
            else:
                tmp = tmp.drop_duplicates(subset=["post_id"])
                joined = merged.merge(tmp, on="post_id", how="left")
        elif "id" in pred_df.columns and "id" in merged.columns:
            tmp["id"] = pred_df["id"].astype(str)
            tmp = tmp.drop_duplicates(subset=["id"])
            joined = merged.merge(tmp, on="id", how="left")
        else:
            raise ValueError(f"Prediction file {p} for '{name}' must have 'post_id' or 'id' column.")

        if "_pred_y_true" in joined.columns:
            valid = joined["_pred_y_true"].notna()
            if valid.any():
                mismatch = (joined.loc[valid, "_pred_y_true"].astype(int) != joined.loc[valid, "label"].astype(int)).any()
                if mismatch:
                    raise SystemExit(f"Label mismatch between --labels and --model-pred {name}={p}")
            joined = joined.drop(columns=["_pred_y_true"])

        merged = joined
        score_cols.append(col)
    return merged, score_cols


def load_and_prepare_data(
    features_csv: str,
    labels_csv: str,
    model_preds: list[tuple[str, str]],
) -> tuple[pd.DataFrame, list[str], dict]:
    """Load annotation import CSV, build frozen features, join labels & model predictions."""
    df_raw = pd.read_csv(features_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    fc_link = df_raw["factcheck_link"].str.strip() if "factcheck_link" in df_raw.columns else pd.Series("", index=df_raw.index)
    all_fc = df_raw["all_factcheck_urls"].str.strip() if "all_factcheck_urls" in df_raw.columns else pd.Series("", index=df_raw.index)
    route_fc = ((fc_link != "") | (all_fc != "")).astype(int)

    bf = build_features(df_raw)
    feat_df = pd.DataFrame({
        "post_id": bf["post_id"].astype(str),
        "url": df_raw["url"].astype(str) if "url" in df_raw.columns else "",
        "route_has_factcheck_link": route_fc.to_numpy(dtype=int),
        "log_words": np.log1p(bf["n_words"].astype(float)),
        "has_exclaim": (bf["n_exclaim"].astype(int) > 0).astype(int),
        "has_question": (bf["n_question"].astype(int) > 0).astype(int),
        "caps_word_ratio": bf["caps_word_ratio"].astype(float),
        "has_hearsay": bf["has_hearsay"].astype(int),
        "mentions_politician": bf["mentions_politician"].astype(int),
        "tl_ratio": bf["tl_ratio"].astype(float),
        "has_url": bf["has_url"].astype(int),
        "reactions_log1p": bf["reactions_log1p"].astype(float),
        "shares_log1p": bf["shares_log1p"].astype(float),
        "comments_log1p": bf["comments_log1p"].astype(float),
        "platform": bf["platform"].astype(str),
        "source_type": bf["source_type"].astype(str),
    })

    labels_df = pd.read_csv(labels_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "label" not in labels_df.columns or "post_id" not in labels_df.columns:
        raise ValueError("--labels CSV must contain 'post_id' and 'label' columns.")
    keep_label_cols = ["post_id", "label"]
    if "id" in labels_df.columns:
        keep_label_cols.append("id")
    if "url" in labels_df.columns:
        keep_label_cols.append("url")
    lbl_sub = labels_df[keep_label_cols].copy()
    lbl_sub["post_id"] = lbl_sub["post_id"].astype(str)
    lbl_sub["label"] = lbl_sub["label"].astype(int)
    if not set(lbl_sub["label"].unique()).issubset({0, 1}):
        raise ValueError("--labels 'label' must only contain 0 (not credible) and 1 (credible).")

    # Disambiguate rare shared post_ids with url when available
    if feat_df["post_id"].duplicated().any() and "url" in lbl_sub.columns and (feat_df["url"] != "").any():
        merged = lbl_sub.merge(feat_df, on=["post_id", "url"], how="inner")
    else:
        feat_unique = feat_df.drop_duplicates(subset=["post_id"])
        lbl_unique = lbl_sub.drop_duplicates(subset=["post_id"])
        merged = lbl_unique.merge(feat_unique, on="post_id", how="inner")

    merged = merged.reset_index(drop=True)
    # Target y = 1 when NOT credible (clean_annotations label == 0)
    merged["y"] = (merged["label"].astype(int) == 0).astype(int)

    merged, score_cols = _join_model_preds(merged, model_preds)

    meta = {
        "n_features_csv": int(len(df_raw)),
        "n_labels_csv": int(len(labels_df)),
        "n_matched": int(len(merged)),
        "label_counts_matched": {
            "n": int(len(merged)),
            "n_not_credible_y1": int((merged["y"] == 1).sum()),
            "n_credible_y0": int((merged["y"] == 0).sum()),
        },
    }
    return merged, score_cols, meta


def run_collection_route_check(
    df: pd.DataFrame,
    score_cols: list[str],
    seed: int,
    n_boot: int,
    n_repeats: int,
    out_dir: Path,
    synthetic: bool,
) -> dict:
    """Decision 10: label counts per route, AUC predicting route, M1 within each route."""
    route = df["route_has_factcheck_link"].to_numpy(dtype=int)
    y = df["y"].to_numpy(dtype=int)
    m2_mask = df[ENGAGEMENT_FEATURES].notna().all(axis=1).to_numpy()

    counts_per_route = {}
    for r_val, r_name in [(1, "with_factcheck_link"), (0, "without_factcheck_link")]:
        sub = df[route == r_val]
        sub_y = y[route == r_val]
        miss_eng = int((~sub[ENGAGEMENT_FEATURES].notna().all(axis=1)).sum())
        counts_per_route[r_name] = {
            "n": int(len(sub)),
            "n_not_credible": int((sub_y == 1).sum()),
            "n_credible": int((sub_y == 0).sum()),
            "share_not_credible": float(np.mean(sub_y)) if len(sub_y) else None,
            "n_missing_any_engagement": miss_eng,
            "platform_counts": {str(k): int(v) for k, v in sub["platform"].value_counts().items()},
            "source_type_counts": {str(k): int(v) for k, v in sub["source_type"].value_counts().items()},
        }

    # Predict route from each feature set
    route_specs = [
        ("content", df, route, CONTENT_FEATURES),
        ("source", df, route, SOURCE_FEATURES),
        ("content+source", df, route, CONTENT_FEATURES + SOURCE_FEATURES),
        ("engagement", df.loc[m2_mask].reset_index(drop=True), route[m2_mask], ENGAGEMENT_FEATURES),
        ("content+engagement", df.loc[m2_mask].reset_index(drop=True), route[m2_mask], CONTENT_FEATURES + ENGAGEMENT_FEATURES),
        (
            "content+engagement+source",
            df.loc[m2_mask].reset_index(drop=True),
            route[m2_mask],
            CONTENT_FEATURES + ENGAGEMENT_FEATURES + SOURCE_FEATURES,
        ),
    ]
    for sc in score_cols:
        valid_sc = df[sc].notna().to_numpy()
        route_specs.append((
            f"content+{sc}",
            df.loc[valid_sc].reset_index(drop=True),
            route[valid_sc],
            CONTENT_FEATURES + [sc],
        ))

    predicting_route = {}
    for idx, (r_key, r_df, r_y, r_feats) in enumerate(route_specs):
        g = check_guard(r_y)
        if not g["allowed"]:
            predicting_route[r_key] = {
                "status": "not_enough_data",
                "counts": {"n": g["counts"]["n"], "with_factcheck_link": g["counts"]["n_not_credible"], "without_factcheck_link": g["counts"]["n_credible"]},
                "warning": g["warning"],
            }
        else:
            ev = evaluate_nested_cv(
                r_df, r_y, r_feats, seed=seed + 30_000 + idx * 100, n_repeats=n_repeats, compute_importance=False
            )
            predicting_route[r_key] = {
                "status": "fitted",
                "counts": {"n": g["counts"]["n"], "with_factcheck_link": g["counts"]["n_not_credible"], "without_factcheck_link": g["counts"]["n_credible"]},
                "warning": g["warning"],
                "metrics": ev["metrics"],
            }

    # M1 within each route
    m1_within_route = {}
    for r_val, r_name in [(1, "with_factcheck_link"), (0, "without_factcheck_link")]:
        sub_df = df[route == r_val].reset_index(drop=True)
        sub_y = y[route == r_val]
        g = check_guard(sub_y)
        if not g["allowed"]:
            m1_within_route[r_name] = {
                "model": f"M1_route_{r_name}",
                "status": "not_enough_data",
                "counts": g["counts"],
                "warning": g["warning"],
                "ranking": None,
            }
        else:
            boot_idx = generate_bootstrap_indices(sub_y, n_boot=n_boot, seed=seed + 40_000 + r_val * 500)
            res, _ = run_full_model(
                f"M1_route_{r_name}",
                sub_df,
                sub_y,
                CONTENT_FEATURES,
                resamples=boot_idx,
                seed=seed + 40_000 + r_val * 500,
                n_repeats=n_repeats,
            )
            if res["status"] == "fitted":
                res["figure"] = plot_model_importance(res, out_dir, synthetic=synthetic)
            m1_within_route[r_name] = res

    return {
        "label_counts_per_route": counts_per_route,
        "predicting_route": predicting_route,
        "m1_within_route": m1_within_route,
    }


def _fmt_or(or_info: dict) -> str:
    if "levels" in or_info:
        parts = []
        for lvl, v in or_info["levels"].items():
            pt = v["odds_ratio"]
            lo, hi = v["ci95"]
            if pt is None or np.isnan(lo):
                parts.append(f"{lvl}: n/a")
            else:
                parts.append(f"{lvl} vs {or_info['reference']}: {pt:.2f} [{lo:.2f}, {hi:.2f}]")
        return "; ".join(parts) if parts else "n/a"
    pt = or_info["odds_ratio"]
    lo, hi = or_info["ci95"]
    return f"{pt:.3f} [{lo:.3f}, {hi:.3f}] ({or_info['scale']})"


def write_markdown_report(result: dict, out_path: Path) -> None:
    """Write paper-ready ranking.md headed 'association with the human label, not cause'."""
    lines = []
    if result["synthetic"]:
        lines.extend([
            "> **SYNTHETIC DATA ONLY — DO NOT CITE OR USE IN THE PAPER**",
            "",
        ])
    lines.extend([
        "# Predictor Ranking: Association with the Human Label, Not Cause",
        "",
        f"- **Date:** {result['date']} | **Seed:** {result['seed']} | **Matched rows:** {result['inputs']['n_matched']}",
        "- **Target:** `y = 1` when NOT credible (`label == 0` in `clean_annotations.py`).",
        "- **Estimator:** unweighted L2 logistic regression (inner 5-fold CV for C in {0.01, 0.03, 0.1, 0.3, 1, 3} on log loss; outer 5-fold CV repeated 20 times).",
        "",
        "## 1. Model Performance Summary",
        "",
        "| Model | Status | n | Not Credible (y=1) | Credible (y=0) | ROC AUC | Brier | Log Loss | Accuracy | Majority Acc | Shuffle p |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    shuf = result["label_shuffle_tests"]
    for m_name, m in result["models"].items():
        c = m["counts"]
        if m["status"] != "fitted":
            lines.append(f"| {m_name} | `not_enough_data` | {c['n']} | {c['n_not_credible']} | {c['n_credible']} | — | — | — | — | — | — |")
            continue
        mt = m["metrics"]
        p_str = f"{shuf[m_name]['p_value']:.4f}" if m_name in shuf and "p_value" in shuf[m_name] else "—"
        warn_tag = " (!)" if m.get("warning") else ""
        lines.append(
            f"| {m_name}{warn_tag} | fitted | {c['n']} | {c['n_not_credible']} | {c['n_credible']} | "
            f"{mt['roc_auc']:.4f} | {mt['brier']:.4f} | {mt['log_loss']:.4f} | {mt['accuracy']:.4f} | {mt['majority_class_accuracy']:.4f} | {p_str} |"
        )

    lines.extend(["", "## 2. Paired Block Comparisons (OOB Bootstrap 95% CI)", ""])
    if result["block_comparisons"]:
        lines.extend([
            "| Comparison | Rows | AUC Diff | Boot Mean Diff [95% CI] | Excludes 0 |",
            "|---|---|---|---|---|",
        ])
        for bc in result["block_comparisons"]:
            lo, hi = bc["ci95"]
            lines.append(
                f"| {bc['comparison']} | {bc['row_scope']} | {bc['observed_auc_diff']:+.4f} | "
                f"{bc['bootstrap_mean_diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {'yes' if bc['ci_excludes_zero'] else 'no'} |"
            )
    else:
        lines.append("No paired comparisons available.")

    lines.extend(["", "## 3. Predictor Importance Rankings (Association with Human Label, Not Cause)", ""])
    for m_name, m in result["models"].items():
        lines.append(f"### {m_name}")
        if m.get("warning"):
            lines.append(f"> Warning: {m['warning']}")
        if m["status"] != "fitted":
            lines.extend([f"- Status: `not_enough_data` (n={m['counts']['n']}, not_credible={m['counts']['n_not_credible']}, credible={m['counts']['n_credible']}).", ""])
            continue
        lines.extend([
            "",
            "| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |",
            "|---|---|---|---|---|",
        ])
        for r in m["ranking"]:
            lo, hi = r["importance_ci95"]
            lines.append(
                f"| {r['rank']} | `{r['feature']}` | {r['importance_auc_drop']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                f"{r['top5_share']:.1%} | {_fmt_or(r['odds_ratios'])} |"
            )
        lines.append("")

    rc = result["collection_route_check"]
    lines.extend([
        "## 4. Collection-Route Check",
        "",
        "### Label counts per route",
        "",
        "| Route | n | Not Credible (y=1) | Credible (y=0) | % Not Credible | Missing Any Engagement |",
        "|---|---|---|---|---|---|",
    ])
    for r_name, info in rc["label_counts_per_route"].items():
        pct = f"{info['share_not_credible']:.1%}" if info["share_not_credible"] is not None else "—"
        lines.append(
            f"| {r_name} | {info['n']} | {info['n_not_credible']} | {info['n_credible']} | {pct} | {info['n_missing_any_engagement']} |"
        )

    lines.extend([
        "",
        "### Predicting collection route (with vs without fact-check link)",
        "",
        "| Feature Set | Status | n | With FC Link | Without FC Link | Route ROC AUC |",
        "|---|---|---|---|---|---|",
    ])
    for fs_name, info in rc["predicting_route"].items():
        c = info["counts"]
        auc_s = f"{info['metrics']['roc_auc']:.4f}" if info["status"] == "fitted" else "—"
        lines.append(f"| {fs_name} | {info['status']} | {c['n']} | {c['with_factcheck_link']} | {c['without_factcheck_link']} | {auc_s} |")

    lines.extend([
        "",
        "### M1 (content) within each collection route",
        "",
    ])
    for r_name, info in rc["m1_within_route"].items():
        c = info["counts"]
        if info["status"] != "fitted":
            lines.append(f"- **{r_name}**: `not_enough_data` (n={c['n']}, not_credible={c['n_not_credible']}, credible={c['n_credible']})")
        else:
            lines.append(
                f"- **{r_name}**: fitted (n={c['n']}, AUC={info['metrics']['roc_auc']:.4f}, "
                f"top feature=`{info['ranking'][0]['feature']}`)"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(
    features_csv: str,
    labels_csv: str,
    model_preds: list[tuple[str, str]] | None = None,
    out_dir: str = "results/predictors",
    n_perm: int = 1000,
    n_boot: int = 500,
    seed: int = 42,
    n_repeats: int = OUTER_REPEATS,
    synthetic: bool = False,
) -> dict:
    """Execute the full frozen predictor ranking pipeline and write outputs."""
    t0 = time.perf_counter()
    model_preds = model_preds or []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df, score_cols, input_meta = load_and_prepare_data(features_csv, labels_csv, model_preds)
    y_all = df["y"].to_numpy(dtype=int)

    m2_mask = df[ENGAGEMENT_FEATURES].notna().all(axis=1).to_numpy()
    df_m2 = df.loc[m2_mask].reset_index(drop=True)
    y_m2 = y_all[m2_mask]

    # Shared bootstrap resamples per row-universe for paired comparisons
    guard_all = check_guard(y_all)
    boot_all = generate_bootstrap_indices(y_all, n_boot=n_boot, seed=seed) if guard_all["allowed"] else None

    guard_m2 = check_guard(y_m2)
    boot_m2 = generate_bootstrap_indices(y_m2, n_boot=n_boot, seed=seed + 100) if guard_m2["allowed"] else None

    model_specs = [
        ("M1_content", df, y_all, CONTENT_FEATURES, boot_all, 0),
        ("M2_content_engagement", df_m2, y_m2, CONTENT_FEATURES + ENGAGEMENT_FEATURES, boot_m2, 10),
        ("M3_content_source", df, y_all, CONTENT_FEATURES + SOURCE_FEATURES, boot_all, 20),
    ]
    for idx, sc in enumerate(score_cols):
        valid_sc = df[sc].notna().to_numpy()
        if valid_sc.all():
            sub_df, sub_y, sub_boot = df, y_all, boot_all
        else:
            sub_df = df.loc[valid_sc].reset_index(drop=True)
            sub_y = y_all[valid_sc]
            g_sc = check_guard(sub_y)
            sub_boot = generate_bootstrap_indices(sub_y, n_boot=n_boot, seed=seed + 300 + idx) if g_sc["allowed"] else None
        model_specs.append((f"M4_{sc.replace('model_score_', 'content_')}", sub_df, sub_y, CONTENT_FEATURES + [sc], sub_boot, 30 + idx * 10))

    # Same-row block comparisons on M2 subset
    model_specs.extend([
        ("M2_subset_content", df_m2, y_m2, CONTENT_FEATURES, boot_m2, 110),
        ("M2_subset_content_source", df_m2, y_m2, CONTENT_FEATURES + SOURCE_FEATURES, boot_m2, 120),
        ("M2_subset_content_engagement_source", df_m2, y_m2, CONTENT_FEATURES + ENGAGEMENT_FEATURES + SOURCE_FEATURES, boot_m2, 130),
    ])

    models_out = {}
    oob_aucs_map = {}
    for m_name, m_df, m_y, m_feats, m_boot, seed_off in model_specs:
        res, oob_aucs = run_full_model(
            m_name, m_df, m_y, m_feats, resamples=m_boot, seed=seed + seed_off, n_repeats=n_repeats
        )
        if res["status"] == "fitted":
            res["figure"] = plot_model_importance(res, out_path, synthetic=synthetic)
        models_out[m_name] = res
        oob_aucs_map[m_name] = oob_aucs

    # Label-shuffle tests for M1, M2, M3
    shuffle_targets = [
        ("M1_content", df, y_all, CONTENT_FEATURES),
        ("M2_content_engagement", df_m2, y_m2, CONTENT_FEATURES + ENGAGEMENT_FEATURES),
        ("M3_content_source", df, y_all, CONTENT_FEATURES + SOURCE_FEATURES),
    ]
    shuffle_tests = {}
    for sh_name, sh_df, sh_y, sh_feats in shuffle_targets:
        if models_out[sh_name]["status"] != "fitted":
            shuffle_tests[sh_name] = {"status": "not_enough_data"}
        else:
            shuffle_tests[sh_name] = run_label_shuffle_test(
                sh_df, sh_y, sh_feats, observed_auc=models_out[sh_name]["metrics"]["roc_auc"], n_perm=n_perm, seed=seed
            )

    # Paired block comparisons
    block_comparisons = []
    pair_specs = [
        ("M3_content_source minus M1_content", "all_rows", "M3_content_source", "M1_content"),
        ("M2_content_engagement minus M2_subset_content", "m2_complete_engagement", "M2_content_engagement", "M2_subset_content"),
        ("M2_subset_content_source minus M2_subset_content", "m2_complete_engagement", "M2_subset_content_source", "M2_subset_content"),
        ("M2_subset_content_engagement_source minus M2_subset_content", "m2_complete_engagement", "M2_subset_content_engagement_source", "M2_subset_content"),
        ("M2_subset_content_engagement_source minus M2_content_engagement", "m2_complete_engagement", "M2_subset_content_engagement_source", "M2_content_engagement"),
        ("M2_subset_content_engagement_source minus M2_subset_content_source", "m2_complete_engagement", "M2_subset_content_engagement_source", "M2_subset_content_source"),
    ]
    for sc in score_cols:
        m4_name = f"M4_{sc.replace('model_score_', 'content_')}"
        if len(df) == models_out[m4_name]["counts"]["n"]:
            pair_specs.append((f"{m4_name} minus M1_content", "all_rows", m4_name, "M1_content"))
            pair_specs.append((f"{m4_name} minus M3_content_source", "all_rows", m4_name, "M3_content_source"))

    for label_cmp, scope, ma, mb in pair_specs:
        diff = _paired_diff(label_cmp, scope, ma, mb, models_out, oob_aucs_map)
        if diff is not None:
            block_comparisons.append(diff)

    route_check = run_collection_route_check(
        df, score_cols, seed=seed, n_boot=n_boot, n_repeats=n_repeats, out_dir=out_path, synthetic=synthetic
    )

    elapsed_sec = time.perf_counter() - t0
    result = {
        "synthetic": bool(synthetic),
        "status_note": "SYNTHETIC DATA ONLY - NOT REAL LABELS" if synthetic else "real-data run",
        "heading": "association with the human label, not cause",
        "date": datetime.date.today().isoformat(),
        "seed": int(seed),
        "runtime_seconds": round(elapsed_sec, 2),
        "runtime_minutes": round(elapsed_sec / 60.0, 3),
        "versions": {
            "python": py_platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "inputs": {
            "features_csv": str(features_csv),
            "labels_csv": str(labels_csv),
            "model_preds": {k: str(v) for k, v in model_preds},
            **input_meta,
        },
        "config": {
            "C_grid": C_GRID,
            "outer_folds": OUTER_SPLITS,
            "outer_repeats": int(n_repeats),
            "inner_folds": INNER_SPLITS,
            "n_boot": int(n_boot),
            "n_perm": int(n_perm),
            "min_level_count": MIN_LEVEL_COUNT,
            "guard_min_n": GUARD_MIN_N,
            "guard_min_class": GUARD_MIN_CLASS,
            "warn_small_class": WARN_SMALL_CLASS,
        },
        "features_definition": {
            "content": CONTENT_FEATURES,
            "engagement": ENGAGEMENT_FEATURES,
            "source": SOURCE_FEATURES,
            "model_scores": score_cols,
            "never_features": sorted(FORBIDDEN_COLUMNS),
        },
        "models": models_out,
        "label_shuffle_tests": shuffle_tests,
        "block_comparisons": block_comparisons,
        "collection_route_check": route_check,
    }

    (out_path / "ranking.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_markdown_report(result, out_path / "ranking.md")
    return result


def _parse_model_pred(items: list[str]) -> list[tuple[str, str]]:
    parsed = []
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"--model-pred must be name=path, got: {item}")
        name, path = item.split("=", 1)
        parsed.append((name.strip(), path.strip()))
    return parsed


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rank frozen pre-label predictors against human Taglish labels.")
    ap.add_argument("--features-csv", required=True, help="Annotation import CSV (run through src/build_features.py).")
    ap.add_argument("--labels", required=True, help="Output CSV of src/clean_annotations.py (has post_id, label).")
    ap.add_argument(
        "--model-pred",
        action="append",
        default=[],
        help="Optional repeatable name=path to prediction CSV (e.g. xlmr=results/xlmr/external_predictions.csv).",
    )
    ap.add_argument("--out-dir", default="results/predictors", help="Output directory (default: results/predictors).")
    ap.add_argument("--n-perm", type=int, default=1000, help="Label-shuffle permutations for M1/M2/M3 (default: 1000).")
    ap.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples for CIs and block diffs (default: 500).")
    ap.add_argument("--n-repeats", type=int, default=OUTER_REPEATS, help="Outer 5-fold CV repeats (default: 20).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--synthetic", action="store_true", help="Mark all outputs as SYNTHETIC.")
    args = ap.parse_args(argv)

    res = run_pipeline(
        features_csv=args.features_csv,
        labels_csv=args.labels,
        model_preds=_parse_model_pred(args.model_pred),
        out_dir=args.out_dir,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        seed=args.seed,
        n_repeats=args.n_repeats,
        synthetic=args.synthetic,
    )
    print(f"Wrote {Path(args.out_dir) / 'ranking.json'} and ranking.md in {res['runtime_minutes']:.2f} min.")


if __name__ == "__main__":
    main()
