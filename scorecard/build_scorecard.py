"""Merge Corpus A, Corpus B, Line C, and optional human-label ranking into one scorecard.

Produces:
  - <out-dir>/scorecard.json
  - <out-dir>/scorecard.md
  - <out-dir>/scorecard_figure.png  (and .pdf, grayscale-readable)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scorecard.categories import CATEGORY_ORDER, FROZEN_DATE  # noqa: E402
from scorecard.scorecard_eval import DEFAULT_MODELS  # noqa: E402

MODEL_LABELS = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
}

# Mapping from T07 scorecard categories to T03 human-label predictor features (only where comparable).
HUMAN_RANKING_MAPPING: Dict[str, dict] = {
    "candidate_names": {
        "t03_feature": "mentions_politician",
        "comparable": True,
        "note": "Same construct (2022 candidates); T07 uses T02 capitalised/all-caps aliases, T03 uses build_features.POLITICIANS.",
    },
    "hearsay_attribution": {
        "t03_feature": "has_hearsay",
        "comparable": True,
        "note": "Same construct (hearsay attribution); T07 adds 'sabi' and 'according' to HEARSAY_TERMS.",
    },
    "election_terms": {"t03_feature": None, "comparable": False, "note": "Not a separate feature in T03."},
    "news_outlets": {"t03_feature": None, "comparable": False, "note": "Not a separate feature in T03."},
    "accusation_verdict": {"t03_feature": None, "comparable": False, "note": "Not a separate feature in T03."},
    "numbers_dates": {"t03_feature": None, "comparable": False, "note": "Not a separate feature in T03."},
    "emphasis": {
        "t03_feature": None,
        "comparable": False,
        "note": "Not mapped 1-to-1: T03 splits caps_word_ratio, has_exclaim, and has_question (no emoji).",
    },
    "links_tags": {
        "t03_feature": None,
        "comparable": False,
        "note": "Not mapped 1-to-1: T03 has_url excludes #hashtags and @mentions.",
    },
    "english_function": {
        "t03_feature": None,
        "comparable": False,
        "note": "Not mapped 1-to-1: T03 uses combined tl_ratio = TL / (TL + EN).",
    },
    "tagalog_function": {
        "t03_feature": None,
        "comparable": False,
        "note": "Not mapped 1-to-1: T03 uses combined tl_ratio = TL / (TL + EN).",
    },
}


def _load_json(path: Path) -> Optional[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _extract_human_ranks(human_path: Optional[Path]) -> tuple[str, Dict[str, Optional[int]]]:
    """Return (status, {category: rank or None}) from optional T03 ranking.json."""
    if human_path is None or not human_path.exists():
        return "pending", {cat: None for cat in CATEGORY_ORDER}
    data = _load_json(human_path)
    if not data:
        return "pending", {cat: None for cat in CATEGORY_ORDER}

    # Support T03 M1 content model structure if present.
    feat_ranks: Dict[str, int] = {}
    models_sec = data.get("models") or {}
    m1 = models_sec.get("M1_content") or models_sec.get("M1") or {}
    if m1.get("status") == "not_enough_data":
        return "not_enough_data", {cat: None for cat in CATEGORY_ORDER}

    ranking_list = m1.get("ranking") or data.get("ranking") or []
    for idx, item in enumerate(ranking_list, start=1):
        fname = item.get("feature") if isinstance(item, dict) else None
        if fname:
            feat_ranks[fname] = int(item.get("rank", idx))

    if not feat_ranks:
        return "pending", {cat: None for cat in CATEGORY_ORDER}

    out: Dict[str, Optional[int]] = {}
    for cat in CATEGORY_ORDER:
        t03_feat = HUMAN_RANKING_MAPPING[cat]["t03_feature"]
        if HUMAN_RANKING_MAPPING[cat]["comparable"] and t03_feat in feat_ranks:
            out[cat] = feat_ranks[t03_feat]
        else:
            out[cat] = None
    return "available", out


def _fmt_rank(rank, n: Optional[int] = None, min_n: int = 30, pending_label: str = "[pending]") -> str:
    if n is not None and n < min_n:
        return f"unranked (n={n})"
    if rank is None:
        return pending_label
    if isinstance(rank, float) and rank.is_integer():
        return str(int(rank))
    return str(rank)


def build_scorecard_data(
    in_dir: Path,
    human_ranking_path: Optional[Path] = None,
) -> dict:
    """Merge available Corpus A, Corpus B, Line C, and human-label outputs."""
    corpus_a = _load_json(in_dir / "corpus_a_summary.json")
    corpus_b = _load_json(in_dir / "corpus_b_summary.json")
    line_c = _load_json(in_dir / "line_c_training.json")
    human_status, human_ranks = _extract_human_ranks(human_ranking_path)

    models = list(
        (corpus_a or {}).get("models")
        or (corpus_b or {}).get("models")
        or DEFAULT_MODELS
    )

    # Row order: Taglish consensus rank if available, else internal consensus, else Line C, else CATEGORY_ORDER.
    def sort_key(cat: str):
        if corpus_a:
            c_info = corpus_a["consensus"]["per_category"].get(cat, {})
            cr = c_info.get("consensus_rank")
            n_a = corpus_a["per_model"][models[0]]["categories"][cat]["n"]
            if cr is not None:
                return (0, cr, -n_a, cat)
            return (1, 999, -n_a, cat)
        if corpus_b:
            c_info = corpus_b["consensus"]["per_category"].get(cat, {})
            cr = c_info.get("consensus_rank")
            if cr is not None:
                return (0, cr, 0, cat)
        if line_c:
            lr = line_c["categories"][cat]["rank"]
            return (0, lr, 0, cat)
        return (0, CATEGORY_ORDER.index(cat), 0, cat)

    ordered_cats = sorted(CATEGORY_ORDER, key=sort_key)

    rows: List[dict] = []
    for cat in ordered_cats:
        row: dict = {"category": cat}

        # Corpus A (Taglish)
        if corpus_a:
            a_ranks = {
                m: corpus_a["per_model"][m]["categories"][cat]["rank"]
                for m in models
            }
            a_excess = {
                m: corpus_a["per_model"][m]["categories"][cat]["excess_mean_abs_change"]
                for m in models
            }
            a_excess_ci = {
                m: corpus_a["per_model"][m]["categories"][cat]["excess_abs_ci95"]
                for m in models
            }
            a_signed = {
                m: corpus_a["per_model"][m]["categories"][cat]["excess_mean_signed_change"]
                for m in models
            }
            a_flip = {
                m: corpus_a["per_model"][m]["categories"][cat]["excess_flip_rate"]
                for m in models
            }
            a_n = corpus_a["per_model"][models[0]]["categories"][cat]["n"]
            a_share = corpus_a["per_model"][models[0]]["categories"][cat]["share"]
            a_cons = corpus_a["consensus"]["per_category"][cat]["median_rank"]
            a_cons_order = corpus_a["consensus"]["per_category"][cat]["consensus_rank"]
        else:
            a_ranks = {m: None for m in models}
            a_excess = {m: None for m in models}
            a_excess_ci = {m: None for m in models}
            a_signed = {m: None for m in models}
            a_flip = {m: None for m in models}
            a_n = None
            a_share = None
            a_cons = None
            a_cons_order = None

        # Corpus B (Internal test)
        if corpus_b:
            b_n = corpus_b["per_model"][models[0]]["categories"][cat]["n"]
            b_cons = corpus_b["consensus"]["per_category"][cat]["median_rank"]
            b_cons_order = corpus_b["consensus"]["per_category"][cat]["consensus_rank"]
            b_ranks = {
                m: corpus_b["per_model"][m]["categories"][cat]["rank"]
                for m in models
            }
        else:
            b_n = None
            b_cons = None
            b_cons_order = None
            b_ranks = {m: None for m in models}

        # Line C (Training corpus)
        if line_c:
            lc_cat = line_c["categories"][cat]
            lc_rank = lc_cat["rank"]
            lc_drop = lc_cat["mean_auc_drop"]
        else:
            lc_rank = None
            lc_drop = None

        # Human-label ranking
        map_info = HUMAN_RANKING_MAPPING[cat]
        row.update(
            {
                "taglish_n": a_n,
                "taglish_share": a_share,
                "taglish_rank_per_model": a_ranks,
                "taglish_excess_abs_per_model": a_excess,
                "taglish_excess_abs_ci95_per_model": a_excess_ci,
                "taglish_excess_signed_per_model": a_signed,
                "taglish_excess_flip_per_model": a_flip,
                "taglish_consensus_median_rank": a_cons,
                "taglish_consensus_order": a_cons_order,
                "internal_n": b_n,
                "internal_rank_per_model": b_ranks,
                "internal_consensus_median_rank": b_cons,
                "internal_consensus_order": b_cons_order,
                "training_corpus_rank": lc_rank,
                "training_corpus_auc_drop": lc_drop,
                "human_label_ranking": human_ranks[cat] if human_status == "available" else "[pending]",
                "human_label_mapping": map_info,
            }
        )
        rows.append(row)

    return {
        "frozen_date": FROZEN_DATE,
        "models": models,
        "sources_present": {
            "corpus_a_taglish": corpus_a is not None,
            "corpus_b_internal_test": corpus_b is not None,
            "line_c_training_association": line_c is not None,
            "human_label_ranking": human_status,
        },
        "caveats": [
            "Taglish and internal results measure what drives the frozen MODELS' verdicts (via category removal vs non-category word control), not what is factually true.",
            "Line C predicts the source-based label on formal news (training split); labels follow the source website/outlet, not claim truth.",
            "All transformer models were fine-tuned with a single seed (42); rankings reflect association and model sensitivity, not cause.",
        ],
        "human_ranking_mapping": HUMAN_RANKING_MAPPING,
        "corpus_a_meta": {
            "n_total_posts": corpus_a["n_total_posts"],
            "text_removals": corpus_a.get("text_removals"),
            "agreement": corpus_a["agreement"],
            "runtime_seconds": corpus_a["runtime_seconds"],
        }
        if corpus_a
        else None,
        "corpus_b_meta": {
            "n_total_posts": corpus_b["n_total_posts"],
            "agreement": corpus_b["agreement"],
            "runtime_seconds": corpus_b["runtime_seconds"],
        }
        if corpus_b
        else None,
        "line_c_meta": {
            "label": line_c["label"],
            "n_rows": line_c["n_rows"],
            "cv_roc_auc_mean": line_c["cv_roc_auc_mean"],
            "cv_roc_auc_sd": line_c["cv_roc_auc_sd"],
            "oof_roc_auc": line_c["oof_roc_auc"],
            "majority_class_accuracy": line_c["majority_class_accuracy"],
            "runtime_seconds": line_c["runtime_seconds"],
        }
        if line_c
        else None,
        "rows": rows,
    }


def render_scorecard_md(scorecard: dict) -> str:
    models = scorecard["models"]
    src = scorecard["sources_present"]
    rows = scorecard["rows"]

    lines: List[str] = [
        "# Predictor Scorecard (Frozen Categories 2026-12-01)",
        "",
        "## Reading Rules & Caveats",
    ]
    for c in scorecard["caveats"]:
        lines.append(f"- {c}")
    lines.append("")

    # Main merged table
    lines.append("## Merged Predictor Scorecard")
    lines.append("")
    lines.append(
        "Ranking for Taglish (Corpus A) and Internal test (Corpus B) is by paired excess mean absolute change in "
        "`P(not credible)` (category removal minus 5-repeat non-category word control); only categories with `n >= 30` are ranked. "
        "Training-corpus rank **predicts the source-based label on formal news** via 5-fold CV L2 logistic regression grouped permutation importance."
    )
    lines.append("")

    headers = [
        "Category",
        *(f"Taglish: {MODEL_LABELS.get(m, m)}" for m in models),
        "Taglish consensus",
        "Internal consensus",
        "Training-corpus rank (formal news)",
        "Human-label ranking",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    for r in rows:
        a_n = r["taglish_n"]
        b_n = r["internal_n"]
        model_cells = []
        for m in models:
            if not src["corpus_a_taglish"]:
                model_cells.append("[pending]")
            else:
                rk = r["taglish_rank_per_model"][m]
                ex = r["taglish_excess_abs_per_model"][m]
                if rk is None:
                    model_cells.append(f"unranked (n={a_n}, {ex:+.4f})")
                else:
                    model_cells.append(f"#{rk} ({ex:+.4f})")

        taglish_cons = (
            _fmt_rank(r["taglish_consensus_median_rank"], n=a_n)
            if src["corpus_a_taglish"]
            else "[pending]"
        )
        internal_cons = (
            _fmt_rank(r["internal_consensus_median_rank"], n=b_n)
            if src["corpus_b_internal_test"]
            else "[pending]"
        )
        train_cell = (
            f"#{r['training_corpus_rank']} (dAUC={r['training_corpus_auc_drop']:+.4f})"
            if src["line_c_training_association"]
            else "[pending]"
        )
        if src["human_label_ranking"] == "available":
            hm = r["human_label_mapping"]
            if hm["comparable"] and isinstance(r["human_label_ranking"], int):
                human_cell = f"#{r['human_label_ranking']} ({hm['t03_feature']})"
            elif not hm["comparable"]:
                human_cell = "[not measured]"
            else:
                human_cell = "[pending]"
        else:
            human_cell = str(r["human_label_ranking"])

        cells = [f"`{r['category']}`", *model_cells, taglish_cons, internal_cons, train_cell, human_cell]
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")

    # Corpus A details
    if src["corpus_a_taglish"]:
        am = scorecard["corpus_a_meta"]
        lines.append("## Corpus A: Taglish Election Posts (What Drives the Models' Verdicts)")
        tr = am.get("text_removals") or {}
        lines.append(
            f"- Posts evaluated: `{am['n_total_posts']}`; editorial/translation passages deleted first: "
            f"`{tr.get('passages_removed', 0)}` across `{tr.get('posts_modified', 0)}` posts."
        )
        lines.append(f"- Runtime: `{am['runtime_seconds']:.1f}s` (aggregates only; no per-post predictions stored).")
        kw = am["agreement"]["kendall_w"]
        if kw["W"] is not None:
            lines.append(
                f"- Cross-model agreement on `n >= 30` categories (k={kw['k_categories']}): "
                f"Kendall's W = `{kw['W']:.3f}` (chi2={kw['chi2']:.2f}, p={kw['p_value']:.4f})."
            )
        for pair, sp in am["agreement"]["pairwise_spearman"].items():
            lines.append(f"  - Spearman `{pair}`: rho = `{sp['rho']:.3f}` (p = `{sp['p_value']:.4f}`)")
        lines.append("")
        lines.append("| Category | n | Share | Model | Excess Abs [95% CI] | Excess Signed (+ = toward NC) | Excess Flip | Share x Excess |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
        for r in rows:
            for m in models:
                ex = r["taglish_excess_abs_per_model"][m]
                ci = r["taglish_excess_abs_ci95_per_model"][m]
                sig = r["taglish_excess_signed_per_model"][m]
                flp = r["taglish_excess_flip_per_model"][m]
                sh_ex = (r["taglish_share"] or 0.0) * (ex or 0.0)
                lines.append(
                    f"| `{r['category']}` | {r['taglish_n']} | {r['taglish_share']:.3f} | {MODEL_LABELS.get(m, m)} | "
                    f"{ex:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | {sig:+.4f} | {flp:+.4f} | {sh_ex:+.4f} |"
                )
        lines.append("")

    # Line C details
    if src["line_c_training_association"]:
        lm = scorecard["line_c_meta"]
        lines.append("## Line C: Training-Corpus Association (Predicts the Source-Based Label on Formal News)")
        lines.append(
            f"- Training rows: `{lm['n_rows']}`; 5-fold CV ROC-AUC = `{lm['cv_roc_auc_mean']:.4f}` "
            f"(SD `{lm['cv_roc_auc_sd']:.4f}`, OOF AUC `{lm['oof_roc_auc']:.4f}`); runtime `{lm['runtime_seconds']:.1f}s`."
        )
        lines.append("- Labels in training follow the source; association, not cause.")
        lines.append("")

    # Human-label mapping table
    lines.append("## Mapping to Human-Label Ranking (`results/predictors/ranking.json`)")
    lines.append("")
    lines.append("| Scorecard Category | T03 Feature | Mapped? | Note |")
    lines.append("|---|---|---|---|")
    for cat in CATEGORY_ORDER:
        mp = HUMAN_RANKING_MAPPING[cat]
        feat = f"`{mp['t03_feature']}`" if mp["t03_feature"] else "—"
        lines.append(f"| `{cat}` | {feat} | {'Yes' if mp['comparable'] else 'No'} | {mp['note']} |")
    lines.append("")
    return "\n".join(lines)


def make_scorecard_figure(scorecard: dict, out_dir: Path) -> List[Path]:
    """Generate a grayscale-readable scorecard figure (PNG 300 dpi + PDF)."""
    rows = scorecard["rows"]
    models = scorecard["models"]
    src = scorecard["sources_present"]
    cats = [r["category"] for r in rows]
    n_cats = len(cats)
    y_pos = np.arange(n_cats)

    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 4.8), gridspec_kw={"width_ratios": [1.25, 1.15]}
    )

    # Panel A: Excess mean absolute change on Taglish (or Internal fallback) with grayscale markers
    use_a = src["corpus_a_taglish"]
    use_b = src["corpus_b_internal_test"]
    markers = {"roberta-tagalog": "o", "mbert": "s", "xlmr": "^"}
    colors = {"roberta-tagalog": "#111111", "mbert": "#777777", "xlmr": "#444444"}
    offsets = np.linspace(-0.22, 0.22, len(models))

    if use_a:
        for idx_m, m in enumerate(models):
            vals = np.array([r["taglish_excess_abs_per_model"][m] for r in rows], dtype=float)
            cis = np.array([r["taglish_excess_abs_ci95_per_model"][m] for r in rows], dtype=float)
            lo_err = np.maximum(0.0, vals - cis[:, 0])
            hi_err = np.maximum(0.0, cis[:, 1] - vals)
            ax1.errorbar(
                vals,
                y_pos + offsets[idx_m],
                xerr=[lo_err, hi_err],
                fmt=markers.get(m, "o"),
                color=colors.get(m, "#222222"),
                markerfacecolor="white" if m == "mbert" else colors.get(m, "#222222"),
                markeredgecolor=colors.get(m, "#222222"),
                markersize=5.5,
                elinewidth=1.0,
                capsize=2.5,
                label=MODEL_LABELS.get(m, m),
            )
        ax1.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9)
        # Divider between n >= 30 and n < 30 if any unranked rows exist
        unranked_idx = [i for i, r in enumerate(rows) if (r["taglish_n"] or 0) < 30]
        if unranked_idx and min(unranked_idx) > 0:
            ax1.axhline(min(unranked_idx) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
            ax1.text(
                0.98,
                min(unranked_idx) - 0.55,
                "below: n < 30 (unranked)",
                transform=ax1.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=7,
                color="#444444",
            )
        ax1.set_xlabel("Excess |Δ P(not credible)| vs non-category control (95% CI)")
        ax1.set_title("A. Taglish model sensitivity (drives model verdict)")
        ax1.legend(loc="lower right", frameon=True, fontsize=7.5)
    else:
        ax1.text(0.5, 0.5, "Taglish Corpus A\n[pending]", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("A. Taglish model sensitivity")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{c} (n={r['taglish_n']})" if r["taglish_n"] is not None else c for c, r in zip(cats, rows)])
    ax1.invert_yaxis()
    ax1.grid(axis="x", alpha=0.3)

    # Panel B: Grayscale rank comparison matrix
    col_labels = ["RT\n(Tag.)", "mBERT\n(Tag.)", "XLM-R\n(Tag.)", "Taglish\nCons.", "Internal\nCons.", "Train\n(News)", "Human\nLabel"]
    mat = np.full((n_cats, len(col_labels)), np.nan)
    cell_texts = [[""] * len(col_labels) for _ in range(n_cats)]

    for i, r in enumerate(rows):
        a_n = r["taglish_n"]
        vals_row = [
            *(r["taglish_rank_per_model"][m] if (use_a and (a_n or 0) >= 30) else None for m in models),
            r["taglish_consensus_median_rank"] if (use_a and (a_n or 0) >= 30) else None,
            r["internal_consensus_median_rank"] if (use_b and (r["internal_n"] or 0) >= 30) else None,
            r["training_corpus_rank"] if src["line_c_training_association"] else None,
            r["human_label_ranking"] if src["human_label_ranking"] == "available" and isinstance(r["human_label_ranking"], int) else None,
        ]
        for j, v in enumerate(vals_row):
            if v is not None:
                mat[i, j] = float(v)
                cell_texts[i][j] = str(int(v) if float(v).is_integer() else f"{v:.1f}")
            else:
                if j < 4 and use_a and (a_n or 0) < 30:
                    cell_texts[i][j] = "n<30"
                elif j == 4 and use_b and (r["internal_n"] or 0) < 30:
                    cell_texts[i][j] = "n<30"
                elif j == 6 and src["human_label_ranking"] == "available" and not r["human_label_mapping"]["comparable"]:
                    cell_texts[i][j] = "—"
                else:
                    cell_texts[i][j] = "pend."

    # Grayscale shading: lower rank (1) darker grey, higher rank (10) near-white; missing = light warm white
    shade = np.where(np.isnan(mat), 0.0, 1.0 - (mat - 1.0) / 11.0)
    ax2.imshow(shade, cmap="Greys", vmin=0.0, vmax=1.25, aspect="auto")
    for i in range(n_cats):
        for j in range(len(col_labels)):
            val = mat[i, j]
            txt_color = "white" if (not np.isnan(val) and val <= 2.5) else ("#666666" if np.isnan(val) else "#111111")
            weight = "bold" if (not np.isnan(val) and val <= 3.0) else "normal"
            ax2.text(j, i, cell_texts[i][j], ha="center", va="center", fontsize=7.5, color=txt_color, fontweight=weight)

    ax2.set_xticks(np.arange(len(col_labels)))
    ax2.set_xticklabels(col_labels, fontsize=7.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_title("B. Rank comparison (1 = strongest)")
    ax2.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, n_cats, 1), minor=True)
    ax2.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.5)
    ax2.tick_params(which="minor", bottom=False, left=False)

    fig.suptitle(
        "TsekTxt Predictor Scorecard (Frozen Categories 2026-12-01)",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Taglish/Internal ranks show what drives frozen MODELS' verdicts (single seed), not truth. "
        "Train rank predicts the source-based label on formal news (association, not cause).",
        ha="center",
        fontsize=7.2,
        color="#333333",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "scorecard_figure.png"
    pdf_path = out_dir / "scorecard_figure.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def build_scorecard(
    in_dir: Path,
    out_dir: Path,
    human_ranking_path: Optional[Path] = None,
) -> dict:
    scorecard = build_scorecard_data(in_dir=in_dir, human_ranking_path=human_ranking_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    (out_dir / "scorecard.md").write_text(render_scorecard_md(scorecard), encoding="utf-8")
    make_scorecard_figure(scorecard, out_dir)
    return scorecard


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description="Build merged predictor scorecard JSON, Markdown, and figure.")
    ap.add_argument("--in-dir", default="results/scorecard")
    ap.add_argument("--out-dir", default="results/scorecard")
    ap.add_argument("--human-ranking", default="results/predictors/ranking.json")
    args = ap.parse_args(argv)
    sc = build_scorecard(
        in_dir=Path(args.in_dir),
        out_dir=Path(args.out_dir),
        human_ranking_path=Path(args.human_ranking) if args.human_ranking else None,
    )
    print(f"wrote scorecard to {args.out_dir}")
    return sc


if __name__ == "__main__":
    main()
