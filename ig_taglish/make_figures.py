"""Generate the 3-panel top-20 primary IG predictors figure (PNG 300 dpi + PDF)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = ("roberta-tagalog", "mbert", "xlmr")
MODEL_DISPLAY = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
}
# Okabe-Ito color-blind-safe palette matching src/make_figures.py
MODEL_COLOR = {
    "roberta-tagalog": "#0072B2",
    "mbert": "#E69F00",
    "xlmr": "#009E73",
}

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.axisbelow": True,
    }
)


def plot_top20_primary(payload: dict, out_dir: Path) -> List[Path]:
    """Plot 3-panel horizontal bar chart of primary top-20 words toward not credible."""
    models_data: Dict[str, dict] = payload["models"]
    ms = [m for m in MODEL_ORDER if m in models_data]
    if not ms:
        return []

    fig, axes = plt.subplots(1, len(ms), figsize=(10.5, 5.4))
    axes = np.atleast_1d(axes)

    for ax, m in zip(axes, ms):
        grp = models_data[m]["groups"]["pred_not_credible"]
        rows = list(grp["toward_not_credible"])
        n_grp = grp["n_posts"]
        n_total = payload["dataset"]["n_posts"]
        if not rows:
            ax.text(0.5, 0.5, "No qualifying words\n(df >= 3)", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{MODEL_DISPLAY[m]}\n(pred NC: {n_grp}/{n_total})")
            continue

        rev = rows[::-1]
        words = [r["word"] for r in rev]
        vals = [float(r["sum_attr"]) for r in rev]
        dfs = [int(r["doc_freq"]) for r in rev]
        boots = [r.get("bootstrap_top20_share") for r in rev]
        y = np.arange(len(rev))

        ax.barh(y, vals, color=MODEL_COLOR[m], edgecolor="black", linewidth=0.5, height=0.72)
        max_v = max(vals) if vals else 1.0
        ax.set_xlim(0.0, max_v * 1.34)
        for yi, v, df_v, bs in zip(y, vals, dfs, boots):
            tag = f"df={df_v}, {bs * 100:.0f}%" if bs is not None else f"df={df_v}"
            ax.text(v + max_v * 0.02, yi, tag, va="center", ha="left", fontsize=6.5, color="#222222")

        ax.set_yticks(y)
        ax.set_yticklabels(words, fontsize=8)
        ax.set_xlabel("Summed normalized IG attribution")
        ax.set_title(f"{MODEL_DISPLAY[m]}\n(pred not credible: {n_grp}/{n_total})")

    fig.suptitle(
        "Taglish test set (n=152): top 20 words pushing toward 'not credible' (df >= 3)",
        fontsize=10.5,
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Shows what each single-seed model relies on, not ground truth; labels are AI-generated; "
        "@mentions, URLs, and punctuation-only tokens excluded; annotations show df and 1,000-bootstrap top-20 share.",
        ha="center",
        va="bottom",
        fontsize=7,
        color="#333333",
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_ig_taglish_top20.png"
    pdf_path = out_dir / "fig_ig_taglish_top20.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def main() -> int:
    res_dir = Path("results/taglish/ig_predictors")
    payload = json.loads((res_dir / "ig_predictors.json").read_text(encoding="utf-8"))
    paths = plot_top20_primary(payload, res_dir)
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
