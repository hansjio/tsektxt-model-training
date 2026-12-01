"""Subgroup error analysis of the internal formal-news test set (no retraining).

Reads saved predictions from ``results/<model>/test_predictions.csv`` and joins on
``id`` with ``test.csv``. Produces aggregate-only outputs in ``subgroups/out/``:
  - subgroups.json
  - subgroups.md
  - fig_language.png, fig_candidate_named.png, fig_length.png, fig_true_class.png

Notes:
  - Observational association on internal news articles (single training seed;
    labels follow the publishing source).
  - Never claims one transformer beats another unless supported by a formal test
    (overall RoBERTa-Tagalog vs XLM-R McNemar p = 0.55).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_features import POLITICIANS, _POLITICIAN_RES, tl_ratio  # noqa: E402
from eval_metrics import metrics_from  # noqa: E402

DEFAULT_TEST_CSV = Path(r"E:\repos\tsektxt-model-training\data\processed\test.csv")
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_OUT_DIR = ROOT / "subgroups" / "out"

MODELS: Tuple[str, ...] = ("roberta-tagalog", "mbert", "xlmr", "baseline-tfidf")
MODEL_DISPLAY: Dict[str, str] = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
    "baseline-tfidf": "TF-IDF baseline",
}
MODEL_STYLES: Dict[str, Dict[str, str]] = {
    "roberta-tagalog": {"color": "#111111", "marker": "o", "mfc": "#111111"},
    "xlmr": {"color": "#444444", "marker": "s", "mfc": "#666666"},
    "mbert": {"color": "#666666", "marker": "^", "mfc": "white"},
    "baseline-tfidf": {"color": "#888888", "marker": "D", "mfc": "white"},
}
POS_LABEL = 0  # 0 = not credible (positive class), 1 = credible
MIN_GROUP_METRICS_N = 30
MIN_GROUP_MCNEMAR_N = 100
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42

LANGUAGE_BINS: Tuple[str, ...] = ("none", "0", "(0, 0.5)", "[0.5, 1]")
CANDIDATE_GROUPS: Tuple[str, ...] = tuple(POLITICIANS.keys()) + ("any", "none")
LENGTH_LABELS: Tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
TRUE_CLASS_GROUPS: Tuple[str, ...] = ("not_credible", "credible")


def load_and_verify_inputs(
    test_csv: Path,
    results_dir: Path,
    models: Sequence[str] = MODELS,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], dict]:
    """Load test.csv and model predictions, verifying 1-to-1 id join and overall accuracy."""
    test_df = pd.read_csv(test_csv, dtype={"id": str}, encoding="utf-8-sig")
    if test_df["id"].duplicated().any():
        dup = int(test_df["id"].duplicated().sum())
        raise ValueError(f"Duplicate id rows in test CSV ({test_csv}): {dup}")

    test_df = test_df.copy()
    test_df["label"] = test_df["label"].astype(int)
    test_ids = set(test_df["id"])
    order_ids = test_df["id"].tolist()

    preds_aligned: Dict[str, pd.DataFrame] = {}
    join_check: Dict[str, dict] = {}
    accuracy_check: Dict[str, dict] = {}
    mismatches: List[str] = []

    for model in models:
        pred_path = results_dir / model / "test_predictions.csv"
        pred_df = pd.read_csv(pred_path, dtype={"id": str}, encoding="utf-8-sig")
        if pred_df["id"].duplicated().any():
            raise ValueError(f"{model}: duplicate ids in {pred_path}")

        pred_ids = set(pred_df["id"])
        missing_in_pred = sorted(test_ids - pred_ids)
        extra_in_pred = sorted(pred_ids - test_ids)

        merged = test_df[["id", "label"]].merge(pred_df, on="id", how="inner")
        merged["y_true"] = merged["y_true"].astype(int)
        merged["y_pred"] = merged["y_pred"].astype(int)
        label_mismatches = int((merged["label"] != merged["y_true"]).sum())

        ok = (
            len(missing_in_pred) == 0
            and len(extra_in_pred) == 0
            and len(merged) == len(test_df)
            and label_mismatches == 0
        )
        join_check[model] = {
            "n_test_csv": int(len(test_df)),
            "n_predictions_csv": int(len(pred_df)),
            "n_joined": int(len(merged)),
            "missing_in_predictions": len(missing_in_pred),
            "extra_in_predictions": len(extra_in_pred),
            "label_vs_y_true_mismatches": label_mismatches,
            "exact_1to1_match": bool(ok),
        }
        if not ok:
            mismatches.append(f"{model}: {join_check[model]}")
            continue

        # Reindex predictions to test_df id order.
        aligned = pred_df.set_index("id").loc[order_ids].reset_index()
        aligned["y_true"] = aligned["y_true"].astype(int)
        aligned["y_pred"] = aligned["y_pred"].astype(int)
        preds_aligned[model] = aligned

        recomputed_acc = float(np.mean(aligned["y_true"].to_numpy() == aligned["y_pred"].to_numpy()))
        metrics_path = _find_metrics_json(results_dir / model)
        stored_acc = None
        acc_diff = None
        acc_match = None
        if metrics_path is not None:
            m_json = json.loads(metrics_path.read_text(encoding="utf-8"))
            stored_acc = float(m_json["accuracy"])
            acc_diff = float(abs(recomputed_acc - stored_acc))
            acc_match = bool(acc_diff < 1e-12)
        accuracy_check[model] = {
            "recomputed_accuracy": recomputed_acc,
            "metrics_json_path": str(metrics_path) if metrics_path else None,
            "metrics_json_accuracy": stored_acc,
            "abs_diff": acc_diff,
            "matches_metrics_json": acc_match,
        }

    if mismatches:
        raise ValueError("Join mismatch detected:\n" + "\n".join(mismatches))

    verification = {
        "n_test": int(len(test_df)),
        "join_check": join_check,
        "overall_accuracy_check": accuracy_check,
    }
    return test_df, preds_aligned, verification


def _find_metrics_json(model_dir: Path) -> Optional[Path]:
    for name in ("test_metrics.json", "metrics.json"):
        p = model_dir / name
        if p.exists():
            return p
    return None


def assign_subgroups(test_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, np.ndarray]], dict]:
    """Assign pre-specified subgroup boolean masks using fixed rules."""
    texts = test_df["text"].fillna("").astype(str)
    y_true = test_df["label"].to_numpy(dtype=int)
    n_total = len(test_df)

    # (a) Language: tl_ratio bins
    tl = texts.map(tl_ratio)
    lang_masks = {
        "none": tl.isna().to_numpy(),
        "0": (tl == 0.0).to_numpy(),
        "(0, 0.5)": ((tl > 0.0) & (tl < 0.5)).to_numpy(),
        "[0.5, 1]": ((tl >= 0.5) & (tl <= 1.0)).to_numpy(),
    }
    if sum(int(m.sum()) for m in lang_masks.values()) != n_total:
        raise ValueError("Language bins do not partition all rows cleanly.")

    # (b) Candidate named: POLITICIANS from src/build_features.py + any + none
    cand_masks: Dict[str, np.ndarray] = {}
    any_cand = np.zeros(n_total, dtype=bool)
    for group in POLITICIANS:
        rx = _POLITICIAN_RES[group]
        hit = texts.map(lambda t, r=rx: bool(r.search(t))).to_numpy()
        cand_masks[group] = hit
        any_cand |= hit
    cand_masks["any"] = any_cand
    cand_masks["none"] = ~any_cand

    # (c) Length: word-count quartiles from the whole test set
    n_words = texts.map(lambda t: len(t.split()))
    try:
        q_series, q_edges = pd.qcut(n_words, q=4, labels=list(LENGTH_LABELS), retbins=True)
        q_method = "pd.qcut(n_words, 4)"
    except ValueError:
        q_series, q_edges = pd.qcut(
            n_words.rank(method="first"), q=4, labels=list(LENGTH_LABELS), retbins=True
        )
        q_method = "pd.qcut(rank(first), 4)"

    len_masks: Dict[str, np.ndarray] = {}
    len_meta: Dict[str, dict] = {}
    for lbl in LENGTH_LABELS:
        mask = (q_series == lbl).to_numpy()
        len_masks[lbl] = mask
        sub_w = n_words.to_numpy()[mask]
        len_meta[lbl] = {
            "n": int(mask.sum()),
            "word_min": int(sub_w.min()) if len(sub_w) else None,
            "word_max": int(sub_w.max()) if len(sub_w) else None,
        }

    # (d) True class
    cls_masks = {
        "not_credible": y_true == 0,
        "credible": y_true == 1,
    }

    subgroups = {
        "language": lang_masks,
        "candidate_named": cand_masks,
        "length": len_masks,
        "true_class": cls_masks,
    }
    meta = {
        "length_quartiles": {
            "method": q_method,
            "edges": [float(x) for x in q_edges],
            "bins": len_meta,
        },
        "politician_aliases": {k: list(v) for k, v in POLITICIANS.items()},
    }
    return subgroups, meta


def _vectorized_subgroup_metrics(
    y_boot: np.ndarray,
    p_boot: np.ndarray,
    has_both_classes: bool,
    has_pos_class: bool,
) -> Dict[str, np.ndarray]:
    """Compute accuracy, macro_f1, f1_not_credible, recall_not_credible across (B, n)."""
    tp = np.sum((y_boot == POS_LABEL) & (p_boot == POS_LABEL), axis=1).astype(float)
    fp = np.sum((y_boot != POS_LABEL) & (p_boot == POS_LABEL), axis=1).astype(float)
    fn = np.sum((y_boot == POS_LABEL) & (p_boot != POS_LABEL), axis=1).astype(float)
    tn = np.sum((y_boot != POS_LABEL) & (p_boot != POS_LABEL), axis=1).astype(float)

    n = y_boot.shape[1]
    acc = (tp + tn) / n

    out: Dict[str, np.ndarray] = {"accuracy": acc}
    if has_pos_class:
        rec_denom = tp + fn
        rec_nc = np.where(rec_denom > 0, tp / np.where(rec_denom > 0, rec_denom, 1.0), 0.0)
        f1_denom = 2.0 * tp + fp + fn
        f1_nc = np.where(f1_denom > 0, 2.0 * tp / np.where(f1_denom > 0, f1_denom, 1.0), 0.0)
        out["recall_not_credible"] = rec_nc
        out["f1_not_credible"] = f1_nc
    if has_both_classes:
        f1_c_denom = 2.0 * tn + fn + fp
        f1_c = np.where(f1_c_denom > 0, 2.0 * tn / np.where(f1_c_denom > 0, f1_c_denom, 1.0), 0.0)
        out["macro_f1"] = 0.5 * (out["f1_not_credible"] + f1_c)
    return out


def compute_subgroup_metrics(
    y_true: np.ndarray,
    preds_by_model: Dict[str, np.ndarray],
    models: Sequence[str] = MODELS,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Compute point estimates and paired 95% bootstrap CIs for one subgroup."""
    n = int(len(y_true))
    if n < MIN_GROUP_METRICS_N:
        return {"n": n, "under_30": True}

    n_nc = int(np.sum(y_true == 0))
    n_cred = int(np.sum(y_true == 1))
    has_pos = n_nc > 0
    has_both = n_nc > 0 and n_cred > 0

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(resamples, n))
    y_boot = y_true[boot_idx]

    per_model: Dict[str, dict] = {}
    for model in models:
        y_pred = preds_by_model[model]
        base = metrics_from(y_true, y_pred, POS_LABEL)

        point: Dict[str, Optional[float]] = {
            "accuracy": float(base["accuracy"]),
            "macro_f1": float(base["macro_f1"]) if has_both else None,
            "f1_not_credible": float(base["f1_not_credible"]) if has_pos else None,
            "recall_not_credible": float(base["recall_not_credible"]) if has_pos else None,
        }

        boot_vals = _vectorized_subgroup_metrics(
            y_boot, y_pred[boot_idx], has_both_classes=has_both, has_pos_class=has_pos
        )
        ci95: Dict[str, Optional[List[float]]] = {}
        for metric_key in ("accuracy", "macro_f1", "f1_not_credible", "recall_not_credible"):
            if metric_key in boot_vals:
                lo, hi = np.percentile(boot_vals[metric_key], [2.5, 97.5])
                ci95[metric_key] = [float(lo), float(hi)]
            else:
                ci95[metric_key] = None

        per_model[model] = {
            "metrics": point,
            "ci95": ci95,
        }

    return {
        "n": n,
        "under_30": False,
        "class_counts": {"not_credible": n_nc, "credible": n_cred},
        "single_class": not has_both,
        "per_model": per_model,
    }


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Two-sided exact McNemar test on paired binary correctness."""
    c_a = pred_a == y_true
    c_b = pred_b == y_true
    b = int(np.sum(c_a & ~c_b))
    c = int(np.sum(~c_a & c_b))
    n_disc = b + c
    p_val = 1.0 if n_disc == 0 else float(binomtest(b, n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"b": b, "c": c, "n_discordant": n_disc, "p_value": p_val}


def compute_name_bias(
    y_true: np.ndarray,
    preds_by_model: Dict[str, np.ndarray],
    cand_masks: Dict[str, np.ndarray],
    models: Sequence[str] = MODELS,
) -> Dict[str, dict]:
    """Compare predicted not-credible share against true share per candidate group."""
    out: Dict[str, dict] = {}
    for group in CANDIDATE_GROUPS:
        mask = cand_masks[group]
        n = int(mask.sum())
        if n < MIN_GROUP_METRICS_N:
            out[group] = {"n": n, "under_30": True}
            continue
        y_sub = y_true[mask]
        true_nc = float(np.mean(y_sub == POS_LABEL))
        per_model = {}
        for model in models:
            pred_nc = float(np.mean(preds_by_model[model][mask] == POS_LABEL))
            per_model[model] = {
                "pred_share_not_credible": pred_nc,
                "diff_pred_minus_true": float(pred_nc - true_nc),
            }
        out[group] = {
            "n": n,
            "under_30": False,
            "true_share_not_credible": true_nc,
            "per_model": per_model,
        }
    return out


def analyze_subgroups(
    test_csv: Path = DEFAULT_TEST_CSV,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Run full subgroup analysis and write JSON, Markdown, and grayscale PNG figures."""
    test_df, preds_aligned, verification = load_and_verify_inputs(test_csv, results_dir, MODELS)
    subgroups_masks, subgroup_meta = assign_subgroups(test_df)

    y_true = test_df["label"].to_numpy(dtype=int)
    preds_by_model = {m: preds_aligned[m]["y_pred"].to_numpy(dtype=int) for m in MODELS}

    results_by_type: Dict[str, Dict[str, dict]] = {}
    mcnemar_by_type: Dict[str, Dict[str, dict]] = {}

    for sg_type, group_dict in subgroups_masks.items():
        results_by_type[sg_type] = {}
        mcnemar_by_type[sg_type] = {}
        for sg_name, mask in group_dict.items():
            y_sub = y_true[mask]
            p_sub = {m: preds_by_model[m][mask] for m in MODELS}
            results_by_type[sg_type][sg_name] = compute_subgroup_metrics(
                y_sub, p_sub, models=MODELS, resamples=resamples, seed=seed
            )
            n = int(mask.sum())
            if n >= MIN_GROUP_MCNEMAR_N:
                pairs = {}
                for m1, m2 in itertools.combinations(MODELS, 2):
                    pairs[f"{m1} vs {m2}"] = mcnemar_exact(y_sub, p_sub[m1], p_sub[m2])
                mcnemar_by_type[sg_type][sg_name] = {"n": n, "pairs": pairs}

    name_bias = compute_name_bias(y_true, preds_by_model, subgroups_masks["candidate_named"], MODELS)

    payload = {
        "metadata": {
            "description": "Internal test-set subgroup error analysis (aggregates only; no text or per-row output).",
            "positive_class": "not_credible (label 0)",
            "bootstrap_resamples": resamples,
            "bootstrap_seed": seed,
            "min_n_metrics": MIN_GROUP_METRICS_N,
            "min_n_mcnemar": MIN_GROUP_MCNEMAR_N,
            "mcnemar_method": "exact two-sided binomial test (uncorrected across subgroup tests)",
            "notes": [
                "Observational associations on internal formal-news test set; single training seed per model.",
                "Labels follow the publishing source.",
                "Overall RoBERTa-Tagalog vs XLM-R McNemar p = 0.55; do not rank transformers without test support.",
                "Multiple exploratory subgroup McNemar tests are reported uncorrected; no multiple-comparison claims.",
            ],
        },
        "verification": verification,
        "subgroup_definitions": subgroup_meta,
        "subgroups": results_by_type,
        "name_bias": name_bias,
        "mcnemar_exact_n_ge_100": mcnemar_by_type,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subgroups.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_text = render_markdown(payload)
    (out_dir / "subgroups.md").write_text(md_text, encoding="utf-8")
    make_figures(payload, out_dir)
    return payload


def _fmt_metric_ci(val: Optional[float], ci: Optional[List[float]]) -> str:
    if val is None or ci is None:
        return "n/a"
    return f"{val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _subgroup_label(sg_type: str, sg_name: str, payload: dict) -> str:
    if sg_type == "length":
        meta = payload["subgroup_definitions"]["length_quartiles"]["bins"].get(sg_name, {})
        wmin, wmax = meta.get("word_min"), meta.get("word_max")
        if wmin is not None and wmax is not None:
            return f"{sg_name} ({wmin}–{wmax}w)"
    return sg_name


def render_markdown(payload: dict) -> str:
    """Render aggregate tables and caveats to Markdown."""
    ver = payload["verification"]
    lines: List[str] = [
        "# Internal Test-Set Subgroup Error Analysis",
        "",
        "- **Scope**: Saved predictions on the internal formal-news test set (no retraining, single seed per model).",
        "- **Positive class**: `not_credible` (label 0); `credible` is label 1. Labels follow the publishing source.",
        "- **Uncertainty**: 95% paired bootstrap CIs (1,000 resamples, seed 42). Groups with n < 30 report `n` only.",
        "- **Interpretation**: Results reflect observational associations, not causal effects. Overall RoBERTa-Tagalog vs XLM-R McNemar p = 0.55; do not claim one transformer beats another without statistical test support.",
        "",
        "## 1. Join & Overall Accuracy Verification",
        "",
        "| Model | Test rows | Pred rows | Joined | Missing/Extra IDs | Label mismatches | Recomputed Acc | `metrics.json` Acc |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        jc = ver["join_check"][m]
        ac = ver["overall_accuracy_check"][m]
        stored = f"{ac['metrics_json_accuracy']:.6f}" if ac["metrics_json_accuracy"] is not None else "n/a"
        lines.append(
            f"| {m} | {jc['n_test_csv']} | {jc['n_predictions_csv']} | {jc['n_joined']} | "
            f"{jc['missing_in_predictions']}/{jc['extra_in_predictions']} | {jc['label_vs_y_true_mismatches']} | "
            f"{ac['recomputed_accuracy']:.6f} | {stored} |"
        )

    section_titles = {
        "language": "2. Language Subgroups (`tl_ratio`)",
        "candidate_named": "3. Candidate-Named Subgroups (`POLITICIANS`)",
        "length": "4. Length Subgroups (Word-Count Quartiles)",
        "true_class": "5. True-Class Subgroups",
    }
    for sg_type in ("language", "candidate_named", "length", "true_class"):
        lines.extend(["", f"## {section_titles[sg_type]}", ""])
        if sg_type == "true_class":
            lines.append("_Note: `macro_f1` is n/a in single-class subsets; for `credible` (0 not-credible rows), `recall_nc` and `f1_nc` are n/a and accuracy equals credible specificity._")
            lines.append("")
        lines.extend([
            "| Subgroup | n | Class counts (NC / Cred) | Model | Accuracy [95% CI] | Macro-F1 [95% CI] | F1 (NC) [95% CI] | Recall (NC) [95% CI] |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for sg_name, sg_data in payload["subgroups"][sg_type].items():
            label = _subgroup_label(sg_type, sg_name, payload)
            n = sg_data["n"]
            if sg_data.get("under_30"):
                lines.append(f"| {label} | {n} | — (n < 30; n only) | — | — | — | — | — |")
                continue
            cc = sg_data["class_counts"]
            cc_str = f"{cc['not_credible']} / {cc['credible']}"
            for idx_m, m in enumerate(MODELS):
                pm = sg_data["per_model"][m]
                mt, ci = pm["metrics"], pm["ci95"]
                sg_col = label if idx_m == 0 else ""
                n_col = str(n) if idx_m == 0 else ""
                cc_col = cc_str if idx_m == 0 else ""
                lines.append(
                    f"| {sg_col} | {n_col} | {cc_col} | {m} | "
                    f"{_fmt_metric_ci(mt['accuracy'], ci['accuracy'])} | "
                    f"{_fmt_metric_ci(mt['macro_f1'], ci['macro_f1'])} | "
                    f"{_fmt_metric_ci(mt['f1_not_credible'], ci['f1_not_credible'])} | "
                    f"{_fmt_metric_ci(mt['recall_not_credible'], ci['recall_not_credible'])} |"
                )

    lines.extend([
        "",
        "## 6. Name-Bias Check (Predicted vs True Not-Credible Share)",
        "",
        "| Candidate group | n | True NC share | Model | Pred NC share | Diff (Pred - True) |",
        "|---|---|---|---|---|---|",
    ])
    for group, nb in payload["name_bias"].items():
        n = nb["n"]
        if nb.get("under_30"):
            lines.append(f"| {group} | {n} | — (n < 30; n only) | — | — | — |")
            continue
        true_s = f"{nb['true_share_not_credible']:.3f}"
        for idx_m, m in enumerate(MODELS):
            pm = nb["per_model"][m]
            lines.append(
                f"| {group if idx_m == 0 else ''} | {n if idx_m == 0 else ''} | "
                f"{true_s if idx_m == 0 else ''} | {m} | "
                f"{pm['pred_share_not_credible']:.3f} | {pm['diff_pred_minus_true']:+.3f} |"
            )

    lines.extend([
        "",
        "## 7. Paired McNemar Exact Tests (Subgroups with n >= 100)",
        "",
        "_Caution: These are many exploratory subgroup tests (uncorrected two-sided exact binomial p-values); no multiple-comparison claims are made._",
        "",
        "| Subgroup type | Subgroup | n | Pair | b (M1 right, M2 wrong) | c (M1 wrong, M2 right) | Exact p-value |",
        "|---|---|---|---|---|---|---|",
    ])
    for sg_type in ("language", "candidate_named", "length", "true_class"):
        for sg_name, test_block in payload["mcnemar_exact_n_ge_100"][sg_type].items():
            label = _subgroup_label(sg_type, sg_name, payload)
            n = test_block["n"]
            for idx_p, (pair_name, res) in enumerate(test_block["pairs"].items()):
                lines.append(
                    f"| {sg_type if idx_p == 0 else ''} | {label if idx_p == 0 else ''} | "
                    f"{n if idx_p == 0 else ''} | {pair_name} | {res['b']} | {res['c']} | {res['p_value']:.4g} |"
                )

    return "\n".join(lines) + "\n"


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#888888")
    ax.set_axisbelow(True)


def _plot_dot_ci_panel(
    ax: plt.Axes,
    groups: Sequence[Tuple[str, dict]],
    metric_key: str,
    xlabel: str,
    title: str,
) -> None:
    """Plot horizontal grayscale dot-and-95%-CI markers for each model across groups."""
    offsets = np.linspace(-0.24, 0.24, len(MODELS))
    y_pos = np.arange(len(groups), dtype=float)

    for idx_m, m in enumerate(MODELS):
        xs, lo_e, hi_e, ys = [], [], [], []
        for idx_g, (_, gdata) in enumerate(groups):
            if gdata.get("under_30"):
                continue
            val = gdata["per_model"][m]["metrics"].get(metric_key)
            ci = gdata["per_model"][m]["ci95"].get(metric_key)
            if val is None or ci is None:
                continue
            ys.append(y_pos[idx_g] + offsets[idx_m])
            xs.append(val)
            lo_e.append(max(0.0, val - ci[0]))
            hi_e.append(max(0.0, ci[1] - val))
        if xs:
            st = MODEL_STYLES[m]
            ax.errorbar(
                xs,
                ys,
                xerr=[lo_e, hi_e],
                fmt=st["marker"],
                color=st["color"],
                markerfacecolor=st["mfc"],
                markeredgecolor=st["color"],
                markersize=5.0,
                elinewidth=1.0,
                capsize=2.5,
                linestyle="none",
                label=MODEL_DISPLAY[m],
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _ in groups], fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    _style_axes(ax)


def _add_shared_legend(fig: plt.Figure, ax: plt.Axes, y: float = 0.91) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=len(MODELS),
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
    )


def make_figures(payload: dict, out_dir: Path) -> List[Path]:
    """Generate one grayscale PNG figure per subgroup type (aggregates only)."""
    plt.rcParams.update({"font.size": 8.5, "figure.facecolor": "white", "axes.facecolor": "white"})
    written: List[Path] = []
    footer = (
        "Internal test set (single seed, source-based labels; associative). "
        "Whiskers = 95% paired bootstrap CI (1,000 resamples). Overall RT vs XLM-R McNemar p = 0.55."
    )

    # 1. Language figure
    lang_groups = [
        (f"{name} (n={payload['subgroups']['language'][name]['n']})", payload["subgroups"]["language"][name])
        for name in LANGUAGE_BINS
        if not payload["subgroups"]["language"][name].get("under_30")
    ]
    omitted_lang = [
        f"{name} (n={payload['subgroups']['language'][name]['n']})"
        for name in LANGUAGE_BINS
        if payload["subgroups"]["language"][name].get("under_30")
    ]
    if lang_groups:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
        _plot_dot_ci_panel(ax1, lang_groups, "accuracy", "Accuracy", "A. Accuracy by language bin")
        _plot_dot_ci_panel(ax2, lang_groups, "f1_not_credible", "F1 (not credible)", "B. F1 (not credible) by language bin")
        ax1.invert_yaxis()
        _add_shared_legend(fig, ax1, y=0.90)
        sub_note = f" Omitted (n < 30): {', '.join(omitted_lang)}." if omitted_lang else ""
        fig.suptitle("Subgroup Performance by Language Ratio (tl_ratio)", fontsize=10.5, fontweight="bold", y=0.98)
        fig.text(0.5, 0.01, footer + sub_note, ha="center", fontsize=7.2, color="#333333")
        fig.tight_layout(rect=(0, 0.05, 1, 0.82))
        p = out_dir / "fig_language.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    # 2. Candidate named figure (Panel A: F1 NC; Panel B: Name-bias diff)
    cand_groups = [
        (f"{name} (n={payload['subgroups']['candidate_named'][name]['n']})", payload["subgroups"]["candidate_named"][name])
        for name in CANDIDATE_GROUPS
        if not payload["subgroups"]["candidate_named"][name].get("under_30")
    ]
    omitted_cand = [
        f"{name} (n={payload['subgroups']['candidate_named'][name]['n']})"
        for name in CANDIDATE_GROUPS
        if payload["subgroups"]["candidate_named"][name].get("under_30")
    ]
    if cand_groups:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 5.1), sharey=True)
        _plot_dot_ci_panel(ax1, cand_groups, "f1_not_credible", "F1 (not credible)", "A. F1 (not credible) by candidate named")

        cand_names_kept = [n for n in CANDIDATE_GROUPS if not payload["name_bias"][n].get("under_30")]
        y_pos = np.arange(len(cand_names_kept), dtype=float)
        offsets = np.linspace(-0.24, 0.24, len(MODELS))
        for idx_m, m in enumerate(MODELS):
            xs = [payload["name_bias"][cname]["per_model"][m]["diff_pred_minus_true"] for cname in cand_names_kept]
            st = MODEL_STYLES[m]
            ax2.scatter(
                xs,
                y_pos + offsets[idx_m],
                marker=st["marker"],
                facecolors=st["mfc"],
                edgecolors=st["color"],
                s=28,
                label=MODEL_DISPLAY[m],
                zorder=3,
            )
        ax2.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax2.set_xlabel("Predicted - True not-credible share", fontsize=9)
        ax2.set_title("B. Name-bias check (predicted vs true NC share)", fontsize=9.5, fontweight="bold")
        _style_axes(ax2)
        ax1.invert_yaxis()
        _add_shared_legend(fig, ax1, y=0.92)

        sub_note = f" Omitted (n < 30): {', '.join(omitted_cand)}." if omitted_cand else ""
        fig.suptitle("Subgroup Performance & Name-Bias Check by Candidate Mention", fontsize=10.5, fontweight="bold", y=0.98)
        fig.text(0.5, 0.01, footer + sub_note, ha="center", fontsize=7.2, color="#333333")
        fig.tight_layout(rect=(0, 0.04, 1, 0.85))
        p = out_dir / "fig_candidate_named.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    # 3. Length figure
    len_groups = [
        (
            f"{_subgroup_label('length', name, payload)} (n={payload['subgroups']['length'][name]['n']})",
            payload["subgroups"]["length"][name],
        )
        for name in LENGTH_LABELS
        if not payload["subgroups"]["length"][name].get("under_30")
    ]
    if len_groups:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True)
        _plot_dot_ci_panel(ax1, len_groups, "accuracy", "Accuracy", "A. Accuracy by word-count quartile")
        _plot_dot_ci_panel(ax2, len_groups, "f1_not_credible", "F1 (not credible)", "B. F1 (not credible) by word-count quartile")
        ax1.invert_yaxis()
        _add_shared_legend(fig, ax1, y=0.90)
        fig.suptitle("Subgroup Performance by Word-Count Quartile", fontsize=10.5, fontweight="bold", y=0.98)
        fig.text(0.5, 0.01, footer, ha="center", fontsize=7.2, color="#333333")
        fig.tight_layout(rect=(0, 0.05, 1, 0.82))
        p = out_dir / "fig_length.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    # 4. True class figure
    cls_groups = [
        (
            f"{'not credible (0)' if name == 'not_credible' else 'credible (1)'} (n={payload['subgroups']['true_class'][name]['n']})",
            payload["subgroups"]["true_class"][name],
        )
        for name in TRUE_CLASS_GROUPS
        if not payload["subgroups"]["true_class"][name].get("under_30")
    ]
    if cls_groups:
        fig, ax = plt.subplots(1, 1, figsize=(7.4, 3.6))
        _plot_dot_ci_panel(
            ax,
            cls_groups,
            "accuracy",
            "Class accuracy (recall of true class)",
            "Accuracy by True Class (NC recall vs Credible specificity)",
        )
        ax.invert_yaxis()
        _add_shared_legend(fig, ax, y=0.94)
        fig.text(0.5, 0.01, footer, ha="center", fontsize=7.2, color="#333333")
        fig.tight_layout(rect=(0, 0.06, 1, 0.84))
        p = out_dir / "fig_true_class.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    return written


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description="Run internal test-set subgroup error analysis.")
    ap.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = ap.parse_args(argv)
    payload = analyze_subgroups(
        test_csv=args.test_csv,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        resamples=args.resamples,
        seed=args.seed,
    )
    print(f"Wrote subgroup analysis outputs to {args.out_dir}")
    return payload


if __name__ == "__main__":
    main()
