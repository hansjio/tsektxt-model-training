"""Generate grayscale-readable figures from aggregated faithfulness.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = ("roberta-tagalog", "mbert", "xlmr")
MODEL_LABEL = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
}

# Grayscale-readable palette + hatches (also Okabe-Ito-friendly when viewed in colour).
SERIES_STYLE = {
    ("comprehensiveness", "top"): {"color": "#1a1a1a", "hatch": "", "marker": "o", "ls": "-", "label": "Comp. Top IG"},
    ("comprehensiveness", "random"): {"color": "#8c8c8c", "hatch": "//", "marker": "s", "ls": "--", "label": "Comp. Random"},
    ("sufficiency", "top"): {"color": "#4d4d4d", "hatch": "..", "marker": "^", "ls": "-", "label": "Suff. Top IG"},
    ("sufficiency", "random"): {"color": "#cccccc", "hatch": "xx", "marker": "d", "ls": ":", "label": "Suff. Random"},
}

MODEL_STYLE = {
    "roberta-tagalog": {"color": "#262626", "hatch": ""},
    "mbert": {"color": "#737373", "hatch": "//"},
    "xlmr": {"color": "#bfbfbf", "hatch": ".."},
}

CAT_LABELS = {
    "candidate_names": "Candidate names",
    "election_terms": "Election terms",
    "news_outlets": "News outlets",
    "hearsay_attribution": "Hearsay",
    "accusation_verdict": "Accusation/verdict",
    "numbers_dates": "Numbers/dates",
    "emphasis": "Emphasis",
    "links_tags": "Links/tags",
    "english_function": "English function",
    "tagalog_function": "Tagalog function",
    "other": "Other",
}

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.axisbelow": True,
    }
)


def plot_faithfulness_drops(data: dict, out_dir: Path) -> list[Path]:
    """Plot Top vs Random probability drop per model and k (Comprehensiveness & Sufficiency)."""
    models = [m for m in MODEL_ORDER if m in data.get("models", {})]
    if not models:
        return []

    ks = ["10%", "20%", "30%"]
    x = np.arange(len(ks))
    pred_groups = [
        ("pred_not_credible", "Predicted: Not Credible"),
        ("pred_credible", "Predicted: Credible"),
    ]

    fig, axes = plt.subplots(
        nrows=2,
        ncols=len(models),
        figsize=(6.8, 4.8),
        sharex=True,
        sharey="row",
    )
    if len(models) == 1:
        axes = axes[:, np.newaxis]

    bar_w = 0.19
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]
    keys = [
        ("comprehensiveness", "top"),
        ("comprehensiveness", "random"),
        ("sufficiency", "top"),
        ("sufficiency", "random"),
    ]

    for r_idx, (grp_key, grp_title) in enumerate(pred_groups):
        for c_idx, m_name in enumerate(models):
            ax = axes[r_idx, c_idx]
            grp = data["models"][m_name]["faithfulness"].get(grp_key, {"n": 0, "by_k": {}})
            n_grp = grp.get("n", 0)
            if n_grp == 0:
                ax.text(0.5, 0.5, "n = 0", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks(x)
                ax.set_xticklabels(ks)
                if r_idx == 0:
                    ax.set_title(f"{MODEL_LABEL.get(m_name, m_name)}\n(n={n_grp})")
                continue

            for s_idx, (mode, kind) in enumerate(keys):
                st = SERIES_STYLE[(mode, kind)]
                means = []
                err_lo = []
                err_hi = []
                for k_lbl in ks:
                    stat = grp["by_k"][k_lbl][mode][kind]["drop"]
                    val = float(stat["mean"])
                    lo, hi = stat["ci95"]
                    means.append(val)
                    err_lo.append(max(0.0, val - float(lo)))
                    err_hi.append(max(0.0, float(hi) - val))
                ax.bar(
                    x + offsets[s_idx],
                    means,
                    width=bar_w,
                    yerr=[err_lo, err_hi],
                    capsize=2,
                    color=st["color"],
                    hatch=st["hatch"],
                    edgecolor="black",
                    linewidth=0.6,
                    error_kw={"lw": 0.8},
                    label=st["label"] if (r_idx == 0 and c_idx == 0) else None,
                )

            ax.axhline(0.0, color="black", linewidth=0.7, linestyle="-")
            ax.set_xticks(x)
            ax.set_xticklabels(ks)
            if r_idx == 0:
                ax.set_title(f"{MODEL_LABEL.get(m_name, m_name)}\n(n={n_grp})")
            else:
                ax.set_title(f"n={n_grp}", fontsize=8)
            if c_idx == 0:
                ax.set_ylabel(f"{grp_title}\nProb. drop (orig - pert)")
            if r_idx == 1:
                ax.set_xlabel("Top-k% words")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=4,
            frameon=True,
        )
    fig.suptitle("IG Faithfulness: Probability Drop (Top IG vs Random Baseline, 95% CI)", y=0.99, fontsize=10)
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.95])

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_faithfulness_drops.png"
    pdf_path = out_dir / "fig_faithfulness_drops.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def plot_category_enrichment(data: dict, out_dir: Path) -> list[Path]:
    """Plot category IG enrichment (share of |attr| / share of words) across models."""
    models = [m for m in MODEL_ORDER if m in data.get("models", {})]
    if not models:
        return []

    first_cats = data["models"][models[0]]["category_enrichment"]
    cats = [c for c in CAT_LABELS if c in first_cats]
    # Sort categories by mean enrichment across models descending for readability.
    def _mean_enr(cat: str) -> float:
        vals = [
            data["models"][m]["category_enrichment"][cat]["enrichment"]
            for m in models
            if data["models"][m]["category_enrichment"][cat]["enrichment"] is not None
        ]
        return float(np.mean(vals)) if vals else 0.0

    cats.sort(key=_mean_enr)
    y = np.arange(len(cats))
    bar_h = 0.25
    offsets = [(i - (len(models) - 1) / 2.0) * bar_h for i in range(len(models))]

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for i, m_name in enumerate(models):
        st = MODEL_STYLE[m_name]
        vals, err_lo, err_hi = [], [], []
        cat_map = data["models"][m_name]["category_enrichment"]
        for c in cats:
            entry = cat_map[c]
            v = entry["enrichment"]
            ci = entry["enrichment_ci95"]
            if v is None or ci is None:
                vals.append(0.0)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                vals.append(float(v))
                err_lo.append(max(0.0, float(v) - float(ci[0])))
                err_hi.append(max(0.0, float(ci[1]) - float(v)))
        ax.barh(
            y + offsets[i],
            vals,
            height=bar_h,
            xerr=[err_lo, err_hi],
            capsize=2,
            color=st["color"],
            hatch=st["hatch"],
            edgecolor="black",
            linewidth=0.6,
            error_kw={"lw": 0.8},
            label=MODEL_LABEL.get(m_name, m_name),
        )

    ax.axvline(1.0, color="black", linestyle="--", linewidth=0.9, label="Parity (1.0)")
    ax.set_yticks(y)
    ax.set_yticklabels([CAT_LABELS[c] for c in cats])
    ax.set_xlabel("IG Attribution Enrichment (Share of |IG attr| / Share of words, 95% CI)")
    ax.set_title("Category Attribution Enrichment on Taglish Posts")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_category_enrichment.png"
    pdf_path = out_dir / "fig_category_enrichment.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def generate_all_figures(json_path: Path, figures_dir: Path) -> Dict[str, list[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    f1 = plot_faithfulness_drops(data, figures_dir)
    f2 = plot_category_enrichment(data, figures_dir)
    return {
        "faithfulness_drops": [str(p) for p in f1],
        "category_enrichment": [str(p) for p in f2],
    }
