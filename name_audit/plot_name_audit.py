"""Generate grayscale-readable figures from name_audit_internal.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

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

SLICE_ORDER = ("overall", "duterte", "marcos", "robredo", "multiple_candidates")
SLICE_LABEL = {
    "overall": "Overall",
    "duterte": "Duterte",
    "marcos": "Marcos",
    "robredo": "Robredo",
    "multiple_candidates": "Multi-cand.",
}

COND_ORDER = ("swap", "control_juan", "control_maria", "mask")
COND_STYLE = {
    "swap": {"color": "#1a1a1a", "hatch": "", "label": "Candidate swap"},
    "control_juan": {"color": "#737373", "hatch": "//", "label": "Control: Juan Dela Cruz"},
    "control_maria": {"color": "#bdbdbd", "hatch": "..", "label": "Control: Maria Santos"},
    "mask": {"color": "#f0f0f0", "hatch": "xx", "label": "Mask (kandidato)"},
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


def plot_name_swap_flip_rates(data: dict, out_dir: Path) -> List[Path]:
    """Plot flip rate (with 95% CI) per candidate slice and model: swap vs control vs mask."""
    models = [m for m in MODEL_ORDER if m in data.get("models", {})]
    if not models:
        return []

    # Determine slices with n >= 30 in at least one model (in fixed order).
    active_slices: List[str] = []
    for s in SLICE_ORDER:
        for m in models:
            m_data = data["models"][m]
            node = m_data["overall"] if s == "overall" else m_data["per_candidate"].get(s, {"n": 0})
            if node.get("n", 0) >= 30:
                active_slices.append(s)
                break
    if not active_slices:
        active_slices = ["overall"]

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(models),
        figsize=(9.6, 3.8),
        sharex=False,
        sharey=True,
    )
    if len(models) == 1:
        axes = [axes]

    x = np.arange(len(active_slices))
    bar_w = 0.19
    offsets = [(i - (len(COND_ORDER) - 1) / 2.0) * bar_w for i in range(len(COND_ORDER))]

    for c_idx, m_name in enumerate(models):
        ax = axes[c_idx]
        m_data = data["models"][m_name]
        n_tot = m_data.get("n_matched_in_truncated", 0)

        for cond_idx, cond in enumerate(COND_ORDER):
            st = COND_STYLE[cond]
            means, err_lo, err_hi = [], [], []
            for s in active_slices:
                node = m_data["overall"] if s == "overall" else m_data["per_candidate"].get(s, {"n": 0})
                if node.get("n", 0) == 0 or cond not in node:
                    means.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    stat = node[cond]["flip_rate"]
                    val = float(stat["mean"]) * 100.0
                    lo, hi = stat["ci95"]
                    means.append(val)
                    err_lo.append(max(0.0, val - float(lo) * 100.0))
                    err_hi.append(max(0.0, float(hi) * 100.0 - val))

            ax.bar(
                x + offsets[cond_idx],
                means,
                width=bar_w,
                yerr=[err_lo, err_hi],
                capsize=2,
                color=st["color"],
                hatch=st["hatch"],
                edgecolor="black",
                linewidth=0.6,
                error_kw={"lw": 0.8},
                label=st["label"] if c_idx == 0 else None,
            )

        ax.set_xticks(x)
        xlabels = []
        for s in active_slices:
            node = m_data["overall"] if s == "overall" else m_data["per_candidate"].get(s, {"n": 0})
            xlabels.append(f"{SLICE_LABEL.get(s, s)}\n(n={node.get('n', 0)})")
        ax.set_xticklabels(xlabels, fontsize=7.5)
        ax.set_title(f"{MODEL_LABEL.get(m_name, m_name)}\n(matched n={n_tot})")
        if c_idx == 0:
            ax.set_ylabel("Prediction flip rate (%, 95% CI)")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.03),
            ncol=4,
            frameon=True,
        )
    fig.suptitle(
        "Counterfactual Entity Substitution vs. Neutral Controls and Name Masking (Internal Test Set)",
        y=0.98,
        fontsize=10,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_name_swap_internal.png"
    pdf_path = out_dir / "fig_name_swap_internal.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def generate_all_figures(json_path: Path, figures_dir: Path) -> Dict[str, list[str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    f1 = plot_name_swap_flip_rates(data, figures_dir)
    return {"name_swap_flip_rates": [str(p) for p in f1]}
