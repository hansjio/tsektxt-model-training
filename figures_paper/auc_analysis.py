"""Threshold-free ROC AUC, PR AUC, and Precision@K analysis on Taglish predictions.

    python figures_paper/auc_analysis.py

Reads <predictions-dir>/<model>/external_predictions.csv (read-only) and optional
taglish_test.csv for within-route subset checks. Positive class = not credible
(label == 0), score = P(not credible) = 1 - prob_credible.
No threshold is tuned and nothing is fitted on Taglish.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

DEFAULT_PRED_DIR = Path(r"E:\repos\tsektxt-model-training\data\external\taglish_final")
DEFAULT_OUT_DIR = Path("results/taglish/auc")
MODELS = ["roberta-tagalog", "mbert", "xlmr", "baseline-tfidf"]
MODEL_LABELS = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
    "baseline-tfidf": "TF-IDF baseline",
}


def compute_precision_at_k(y_pos: np.ndarray, scores: np.ndarray, k: int) -> dict[str, Any]:
    """Compute precision among the top-k highest-scored posts (positive class = 1)."""
    n = len(y_pos)
    if k <= 0 or n < k:
        return {"k": k, "precision": None, "tp": None, "n": n}
    order = np.argsort(-scores, kind="mergesort")[:k]
    tp = int(np.sum(y_pos[order] == 1))
    return {"k": k, "precision": float(tp / k), "tp": tp, "n": n}


def compute_roc_points(y_pos: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fpr, tpr, thresholds) for binary y_pos in {0, 1}."""
    fpr, tpr, thresholds = roc_curve(y_pos, scores, pos_label=1)
    return fpr, tpr, thresholds


def paired_bootstrap_auc(
    y_pos: np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    resamples: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute ROC AUC, PR AUC, and 95% paired bootstrap CIs across models."""
    n = len(y_pos)
    rng = np.random.default_rng(seed)

    # Draw paired bootstrap index rows guaranteed to contain both classes.
    boot_indices: list[np.ndarray] = []
    attempts = 0
    max_attempts = max(resamples * 20, 1000)
    while len(boot_indices) < resamples and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yb = y_pos[idx]
        if np.any(yb == 0) and np.any(yb == 1):
            boot_indices.append(idx)
    if len(boot_indices) < resamples:
        raise RuntimeError(f"Could only draw {len(boot_indices)}/{resamples} valid bootstrap resamples.")

    boot_roc: dict[str, np.ndarray] = {m: np.empty(resamples, dtype=float) for m in scores_by_model}
    boot_pr: dict[str, np.ndarray] = {m: np.empty(resamples, dtype=float) for m in scores_by_model}
    for b, idx in enumerate(boot_indices):
        yb = y_pos[idx]
        for m, sc in scores_by_model.items():
            sb = sc[idx]
            boot_roc[m][b] = float(roc_auc_score(yb, sb))
            boot_pr[m][b] = float(average_precision_score(yb, sb))

    per_model: dict[str, dict[str, Any]] = {}
    for m, sc in scores_by_model.items():
        roc_val = float(roc_auc_score(y_pos, sc))
        pr_val = float(average_precision_score(y_pos, sc))
        roc_ci = [float(np.percentile(boot_roc[m], 2.5)), float(np.percentile(boot_roc[m], 97.5))]
        pr_ci = [float(np.percentile(boot_pr[m], 2.5)), float(np.percentile(boot_pr[m], 97.5))]
        p10 = compute_precision_at_k(y_pos, sc, 10)
        p20 = compute_precision_at_k(y_pos, sc, 20)
        per_model[m] = {
            "n": int(n),
            "n_not_credible": int(np.sum(y_pos == 1)),
            "n_credible": int(np.sum(y_pos == 0)),
            "roc_auc": roc_val,
            "roc_auc_ci95": roc_ci,
            "pr_auc": pr_val,
            "pr_auc_ci95": pr_ci,
            "precision_at_10": p10["precision"],
            "tp_at_10": p10["tp"],
            "precision_at_20": p20["precision"],
            "tp_at_20": p20["tp"],
        }

    paired_diffs: dict[str, dict[str, Any]] = {}
    for a, b in itertools.combinations(scores_by_model.keys(), 2):
        diff_roc = boot_roc[a] - boot_roc[b]
        obs_diff = per_model[a]["roc_auc"] - per_model[b]["roc_auc"]
        ci = [float(np.percentile(diff_roc, 2.5)), float(np.percentile(diff_roc, 97.5))]
        paired_diffs[f"{a} minus {b}"] = {
            "observed_roc_auc_diff": float(obs_diff),
            "bootstrap_mean_diff": float(np.mean(diff_roc)),
            "roc_auc_diff_ci95": ci,
            "ci_excludes_zero": bool(ci[0] > 0.0 or ci[1] < 0.0),
        }

    return per_model, paired_diffs


def _load_aligned_predictions(predictions_dir: Path, models: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], pd.DataFrame | None]:
    """Load and align external_predictions.csv across models and optional taglish_test.csv."""
    loaded: dict[str, pd.DataFrame] = {}
    for m in models:
        p = predictions_dir / m / "external_predictions.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing prediction file: {p}")
        df = pd.read_csv(p, dtype={"id": str})
        df["id"] = df["id"].astype(str)
        df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
        loaded[m] = df

    ref = next(iter(loaded.values()))
    ids = ref["id"].to_numpy(dtype=str)
    y_raw = ref["y_true"].to_numpy(dtype=int)
    for m, df in loaded.items():
        if not np.array_equal(df["id"].to_numpy(dtype=str), ids) or not np.array_equal(df["y_true"].to_numpy(dtype=int), y_raw):
            raise ValueError(f"Model {m} ids/y_true do not match reference model.")

    test_df = None
    test_csv = predictions_dir / "taglish_test.csv"
    if test_csv.exists():
        tdf = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
        tdf["id"] = tdf["id"].astype(str)
        tdf = tdf.sort_values("id", kind="mergesort").reset_index(drop=True)
        if not np.array_equal(tdf["id"].to_numpy(dtype=str), ids):
            raise ValueError("taglish_test.csv ids do not match external_predictions.csv ids.")
        if "label" in tdf.columns:
            t_lbl = tdf["label"].astype(int).to_numpy()
            if not np.array_equal(t_lbl, y_raw):
                raise ValueError("taglish_test.csv labels differ from external_predictions.csv y_true.")
        test_df = tdf

    # Positive class = not credible (label == 0); score = P(not credible) = 1 - prob_credible.
    y_pos = (y_raw == 0).astype(int)
    scores_by_model = {m: (1.0 - df["prob_credible"].astype(float).to_numpy()) for m, df in loaded.items()}
    return ids, y_pos, scores_by_model, test_df


def evaluate_route_subset(
    name: str,
    mask: np.ndarray,
    y_pos: np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    resamples: int,
    seed: int,
    min_class: int = 30,
) -> dict[str, Any]:
    """Evaluate a collection-route subset only if smaller class has >= min_class posts."""
    y_sub = y_pos[mask]
    n_sub = int(len(y_sub))
    n_nc = int(np.sum(y_sub == 1))
    n_cr = int(np.sum(y_sub == 0))
    smaller = min(n_nc, n_cr)
    if smaller < min_class:
        return {
            "route": name,
            "status": "not enough data",
            "reason": f"smaller class has {smaller} posts (< {min_class} required)",
            "n": n_sub,
            "n_not_credible": n_nc,
            "n_credible": n_cr,
            "roc_auc": "not enough data",
            "pr_auc": "not enough data",
        }
    sub_scores = {m: sc[mask] for m, sc in scores_by_model.items()}
    per_model, _ = paired_bootstrap_auc(y_sub, sub_scores, resamples=resamples, seed=seed)
    return {
        "route": name,
        "status": "evaluated",
        "n": n_sub,
        "n_not_credible": n_nc,
        "n_credible": n_cr,
        "per_model": per_model,
    }


def analyze_predictions(
    predictions_dir: Path,
    resamples: int = 2000,
    seed: int = 42,
    min_class: int = 30,
) -> dict[str, Any]:
    """Run threshold-free ROC/PR AUC and Precision@K analysis."""
    _, y_pos, scores_by_model, test_df = _load_aligned_predictions(predictions_dir, MODELS)
    per_model, paired_diffs = paired_bootstrap_auc(y_pos, scores_by_model, resamples=resamples, seed=seed)

    within_route: dict[str, Any] = {}
    if test_df is not None and "factcheck_link" in test_df.columns:
        has_fc = test_df["factcheck_link"].astype(str).str.strip().str.lower().str.startswith("http").to_numpy()
        within_route["with_factcheck_link"] = evaluate_route_subset(
            "with_factcheck_link", has_fc, y_pos, scores_by_model, resamples, seed, min_class=min_class
        )
        within_route["without_factcheck_link"] = evaluate_route_subset(
            "without_factcheck_link", ~has_fc, y_pos, scores_by_model, resamples, seed, min_class=min_class
        )
    else:
        within_route["note"] = "taglish_test.csv with factcheck_link not found; within-route check skipped."

    n = int(len(y_pos))
    n_nc = int(np.sum(y_pos == 1))
    n_cr = int(np.sum(y_pos == 0))
    return {
        "note": "Threshold-free evaluation on Taglish test predictions. No threshold tuned; nothing fitted on Taglish.",
        "label_convention": {"not_credible_positive": 0, "credible_negative": 1},
        "score_definition": "P(not credible) = 1 - prob_credible",
        "predictions_dir": str(predictions_dir),
        "n": n,
        "n_not_credible": n_nc,
        "n_credible": n_cr,
        "base_rate_not_credible": float(n_nc / n) if n else 0.0,
        "resamples": int(resamples),
        "seed": int(seed),
        "min_class_for_route_auc": int(min_class),
        "per_model": per_model,
        "paired_roc_auc_difference": paired_diffs,
        "within_route": within_route,
    }


def render_auc_markdown(report: dict[str, Any]) -> str:
    """Format threshold-free AUC report as Markdown."""
    n = report["n"]
    n_nc = report["n_not_credible"]
    n_cr = report["n_credible"]
    base = report["base_rate_not_credible"]

    lines = [
        "# Threshold-Free Taglish Evaluation (ROC AUC, PR AUC, Precision@K)",
        "",
        f"- Dataset: `n = {n}` (`{n_nc}` not credible [0, positive class], `{n_cr}` credible [1]; base rate = `{base:.4f}`).",
        f"- Score: `P(not credible) = 1 - prob_credible` from frozen models (no threshold tuned, nothing fitted on Taglish).",
        f"- Uncertainty: `{report['resamples']}` paired bootstrap resamples (seed `{report['seed']}`), 95% percentile CIs.",
        "",
        "## Why AUC Is Reported Alongside 0.5-Threshold Collapse",
        "",
        "- **AUC does not depend on the broken 0.5 threshold.** Under the frozen 0.5 cutoff, all models predicted almost every Taglish post as not credible (accuracy 0.2434–0.2829 vs. 0.7763 majority rate). ROC AUC and PR AUC evaluate score ordering across *all* thresholds.",
        "- **What AUC can show:** Whether a frozen model assigns higher `P(not credible)` to truly not-credible Taglish posts than to credible posts (ranking/discrimination), and how concentrated true not-credible posts are in the top 10 and top 20 highest-risk predictions compared with the 0.2237 base rate.",
        "- **What AUC cannot show:** It does not fix the miscalibrated 0.5 operating threshold without target-domain calibration/threshold selection, does not prove causal veracity detection (models were trained on source-labeled formal news), and on a two-route confounded test set (`with_factcheck_link` 53.2% not credible vs. `without_factcheck_link` 1.1% not credible) overall ranking can partly reflect collection-route or style cues rather than claim truth.",
        "",
        "## Overall Taglish Threshold-Free Metrics",
        "",
        "| Model | ROC AUC [95% CI] | PR AUC [95% CI] | Prec@10 (TP/10) | Prec@20 (TP/20) |",
        "|---|---|---|---|---|",
    ]
    for m, d in report["per_model"].items():
        rlo, rhi = d["roc_auc_ci95"]
        plo, phi = d["pr_auc_ci95"]
        p10 = f"{d['precision_at_10']:.2f} ({d['tp_at_10']}/10)" if d["precision_at_10"] is not None else "n/a"
        p20 = f"{d['precision_at_20']:.2f} ({d['tp_at_20']}/20)" if d["precision_at_20"] is not None else "n/a"
        lines.append(
            f"| {MODEL_LABELS.get(m, m)} | {d['roc_auc']:.4f} [{rlo:.4f}, {rhi:.4f}] | "
            f"{d['pr_auc']:.4f} [{plo:.4f}, {phi:.4f}] | {p10} | {p20} |"
        )

    lines.extend([
        "",
        "## Paired ROC AUC Differences (2,000 Bootstrap Resamples)",
        "",
        "| Comparison | Diff | 95% CI | Excludes 0? |",
        "|---|---:|---|---|",
    ])
    for comp, d in report["paired_roc_auc_difference"].items():
        lo, hi = d["roc_auc_diff_ci95"]
        lines.append(
            f"| {comp} | {d['observed_roc_auc_diff']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | `{d['ci_excludes_zero']}` |"
        )

    lines.extend(["", "## Within-Route Subset Check (Guard: >= 30 in Smaller Class)", ""])
    wr = report["within_route"]
    if "note" in wr:
        lines.append(f"- {wr['note']}")
    else:
        for route_key in ("with_factcheck_link", "without_factcheck_link"):
            sub = wr[route_key]
            if sub["status"] != "evaluated":
                lines.append(
                    f"- `{route_key}` (n={sub['n']}: {sub['n_not_credible']} not credible, {sub['n_credible']} credible): "
                    f"**{sub['status']}** ({sub['reason']})."
                )
            else:
                lines.append(
                    f"- `{route_key}` (n={sub['n']}: {sub['n_not_credible']} not credible, {sub['n_credible']} credible):"
                )
                for m, md in sub["per_model"].items():
                    rlo, rhi = md["roc_auc_ci95"]
                    plo, phi = md["pr_auc_ci95"]
                    lines.append(
                        f"  - {MODEL_LABELS.get(m, m)}: ROC AUC {md['roc_auc']:.4f} [{rlo:.4f}, {rhi:.4f}], "
                        f"PR AUC {md['pr_auc']:.4f} [{plo:.4f}, {phi:.4f}]"
                    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Compute threshold-free ROC/PR AUC and Precision@K on Taglish predictions.")
    ap.add_argument("--predictions-dir", default=str(DEFAULT_PRED_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    report = analyze_predictions(Path(args.predictions_dir), resamples=args.resamples, seed=args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "auc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "auc_report.md").write_text(render_auc_markdown(report), encoding="utf-8")
    print(f"wrote {out_dir / 'auc_report.json'} and {out_dir / 'auc_report.md'}")
    return report


if __name__ == "__main__":
    main()
