"""Generate the complete, style-consistent set of thesis paper figures (PNG 300 dpi + PDF).

    python figures_paper/make_paper_figures.py

Reads ONLY saved result JSONs/CSVs (and read-only external_predictions.csv for ROC curves).
Positive class = not credible (0 = not credible, 1 = credible).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from auc_analysis import (  # noqa: E402
    DEFAULT_PRED_DIR,
    MODELS as ALL_MODELS,
    _load_aligned_predictions,
    compute_roc_points,
    paired_bootstrap_auc,
)

TRANSFORMERS = ["roberta-tagalog", "mbert", "xlmr"]

# Unified Okabe-Ito colour-blind-safe palette + greyscale-distinct hatches, markers, and linestyles.
MODEL_STYLE: dict[str, dict[str, str]] = {
    "roberta-tagalog": {"label": "RoBERTa-Tagalog", "short": "RoBERTa-T", "color": "#0072B2", "marker": "o", "ls": "-", "hatch": ""},
    "mbert": {"label": "mBERT", "short": "mBERT", "color": "#E69F00", "marker": "s", "ls": "--", "hatch": "//"},
    "xlmr": {"label": "XLM-RoBERTa", "short": "XLM-R", "color": "#009E73", "marker": "^", "ls": "-.", "hatch": ".."},
    "baseline-tfidf": {"label": "TF-IDF baseline", "short": "TF-IDF", "color": "#7F7F7F", "marker": "D", "ls": ":", "hatch": "xx"},
}

C_NEG = "#0072B2"  # credible (1) / no-link / mask
C_POS = "#D55E00"  # not credible (0) / with-link / swap
C_SKY = "#56B4E9"
C_AMB = "#E69F00"
C_GREY = "#999999"

FIG_WIDTH = 6.5  # inches; all text >= 9 pt at this width


def apply_paper_style() -> None:
    """Apply consistent matplotlib rcParams (>= 9 pt at 6.5 in width)."""
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "legend.title_fontsize": 9.0,
        "figure.titlesize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.axisbelow": True,
    })


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, out_dir: Path, name: str, done: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    done.append(name)
    print(f"saved {out_dir / name}.png/.pdf")


def _skip_fig(name: str, reason: str, skipped: list[str]) -> None:
    skipped.append(name)
    print(f"SKIP {name}: {reason}")


def _fmt_or_label(odds_info: dict[str, Any]) -> str:
    """Format odds ratio (with '*' if 95% CI excludes 1.0) concisely for figure annotation."""
    if "levels" in odds_info:
        ref = odds_info.get("reference", "ref")
        levels = odds_info["levels"]
        if len(levels) == 1:
            lvl, d = next(iter(levels.items()))
            or_v = d.get("odds_ratio")
            ci = d.get("ci95", [np.nan, np.nan])
            if or_v is None:
                return f"OR n/a ({lvl} vs {ref})"
            star = "*" if (ci[0] > 1.0 or ci[1] < 1.0) else ""
            return f"OR {or_v:.2f}{star} ({lvl} vs {ref})"
        vals = [d["odds_ratio"] for d in levels.values() if d.get("odds_ratio") is not None]
        all_sig = all(
            (d["ci95"][0] > 1.0 or d["ci95"][1] < 1.0)
            for d in levels.values()
            if d.get("odds_ratio") is not None
        )
        star = "*" if all_sig and vals else ""
        return f"OR {min(vals):.2f}-{max(vals):.2f}{star} (vs {ref})" if vals else f"OR n/a (vs {ref})"

    or_v = odds_info.get("odds_ratio")
    ci = odds_info.get("ci95", [np.nan, np.nan])
    if or_v is None:
        return "OR n/a"
    star = "*" if (ci[0] > 1.0 or ci[1] < 1.0) else ""
    return f"OR {or_v:.2f}{star} [{ci[0]:.2f}, {ci[1]:.2f}]"


def _ci_excludes_zero(ci: list[float]) -> bool:
    return bool(ci[0] > 0.0 or ci[1] < 0.0)


# ---------------------------------------------------------------------------
# (1) Funnel from 895 candidates to labelled set
# ---------------------------------------------------------------------------
def fig_01_candidate_funnel(data_report_dir: Path, taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    cf = _load_json(data_report_dir / "candidate_funnel.json")
    rep = _load_json(taglish_dir / "taglish_test.report.json")
    if not cf or not rep:
        return _skip_fig("fig_01_candidate_funnel", "missing candidate_funnel.json or taglish_test.report.json", skipped)

    st = cf["stages"]
    n_merged = int(st["all_merged_candidates"]["n"])
    n_text = int(st["with_text"]["n"])
    n_usable = int(st["annotation_tab_import"]["n_usable_in_tab"])
    n_elig = int(st["t05_eligible"]["n"])
    n_core = int(st["core_batch"]["n"])
    n_test = int(rep["rows_out"])
    n_cr = int(rep["label_counts"]["1_credible"])
    n_nc = int(rep["label_counts"]["0_not_credible"])

    labels = [
        "Merged candidates",
        "With post text",
        "Usable (screened)",
        "Eligible (Taglish rules)",
        "Core priority batch",
        "Labelled test set",
    ]
    vals = [n_merged, n_text, n_usable, n_elig, n_core, n_test]
    notes = [
        f"n = {n_merged}",
        f"n = {n_text} (-{st['with_text']['dropped_no_text']} no text)",
        f"n = {n_usable} (-{st['annotation_tab_import']['left_out_outside_window']} window, -{st['annotation_tab_import']['screen'].get('drop', 0)} drop)",
        f"n = {n_elig} ({st['t05_eligible']['has_factcheck_link']} link, {st['t05_eligible']['no_factcheck_link']} no link)",
        f"n = {n_core} ({st['core_batch']['spares_available']} spares)",
        f"n = {n_test} ({n_cr} credible [1], {n_nc} not cred. [0])",
    ]
    colors = ["#262626", "#4d4d4d", "#737373", "#969696", "#bdbdbd"]
    hatches = ["", "", "//", "", ".."]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.6))
    y = np.arange(len(labels))[::-1]
    for yi, val, col, h, note in zip(y[:-1], vals[:-1], colors, hatches, notes[:-1]):
        ax.barh(yi, val, color=col, hatch=h, edgecolor="black", linewidth=0.7)
        ax.text(val + 16, yi, note, va="center", fontsize=9.0)

    # Final labelled bar split by class (1=credible, 0=not credible)
    ax.barh(y[-1], n_cr, color=C_NEG, edgecolor="black", linewidth=0.7, label="Credible (1)")
    ax.barh(y[-1], n_nc, left=n_cr, color=C_POS, hatch="//", edgecolor="black", linewidth=0.7, label="Not credible (0)")
    ax.text(n_test + 16, y[-1], notes[-1], va="center", fontsize=9.0)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(vals) * 1.65)
    ax.set_xlabel("Number of Taglish social media posts")
    ax.set_title(f"Taglish candidate funnel ({n_merged} to {n_test} labelled)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_01_candidate_funnel", done)


# ---------------------------------------------------------------------------
# (2) Collection routes: label counts by route
# ---------------------------------------------------------------------------
def fig_02_collection_routes(taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    rk = _load_json(taglish_dir / "predictors" / "ranking.json")
    if not rk or "collection_route_check" not in rk:
        return _skip_fig("fig_02_collection_routes", "missing predictors/ranking.json", skipped)

    crc = rk["collection_route_check"]
    routes = crc["label_counts_per_route"]
    fc = routes["with_factcheck_link"]
    no = routes["without_factcheck_link"]
    n_tot = int(fc["n"]) + int(no["n"])
    route_auc = crc["predicting_route"]["source"]["metrics"]["roc_auc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.5), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Label counts by route
    x = np.arange(2)
    nc_counts = [int(fc["n_not_credible"]), int(no["n_not_credible"])]
    cr_counts = [int(fc["n_credible"]), int(no["n_credible"])]
    totals = [int(fc["n"]), int(no["n"])]
    w = 0.36
    b1 = ax1.bar(x - w / 2, nc_counts, w, color=C_POS, hatch="//", edgecolor="black", linewidth=0.7, label="Not credible (0)")
    b2 = ax1.bar(x + w / 2, cr_counts, w, color=C_NEG, edgecolor="black", linewidth=0.7, label="Credible (1)")
    for rect, cnt, tot in zip(b1, nc_counts, totals):
        ax1.text(rect.get_x() + rect.get_width() / 2, cnt + 2, f"{cnt}\n({cnt / tot:.0%})", ha="center", va="bottom", fontsize=9.0)
    for rect, cnt, tot in zip(b2, cr_counts, totals):
        ax1.text(rect.get_x() + rect.get_width() / 2, cnt + 2, f"{cnt}\n({cnt / tot:.0%})", ha="center", va="bottom", fontsize=9.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fact-check link\n(n={fc['n']})", f"No link\n(n={no['n']})"])
    ax1.set_ylim(0, max(nc_counts + cr_counts) * 1.25)
    ax1.set_ylabel("Number of posts")
    ax1.set_title("Label counts by route")
    ax1.legend(loc="upper left")

    # Panel B: Provenance differences across the same n=152 test posts
    cats = ["Unknown\nsource type", "Facebook\nplatform", "Missing\n2026 eng."]
    fc_shares = [
        fc["source_type_counts"].get("unknown", 0) / fc["n"],
        fc["platform_counts"].get("facebook", 0) / fc["n"],
        fc["n_missing_any_engagement"] / fc["n"],
    ]
    no_shares = [
        no["source_type_counts"].get("unknown", 0) / no["n"],
        no["platform_counts"].get("facebook", 0) / no["n"],
        no["n_missing_any_engagement"] / no["n"],
    ]
    xp = np.arange(len(cats))
    ax2.bar(xp - w / 2, fc_shares, w, color="#262626", edgecolor="black", linewidth=0.7, label=f"Fact-check link (n={fc['n']})")
    ax2.bar(xp + w / 2, no_shares, w, color="#D9D9D9", hatch="///", edgecolor="black", linewidth=0.7, label=f"No link (n={no['n']})")
    for xi, v in zip(xp - w / 2, fc_shares):
        ax2.text(xi, v + 0.025, f"{v:.0%}", ha="center", va="bottom", fontsize=9.0)
    for xi, v in zip(xp + w / 2, no_shares):
        ax2.text(xi, v + 0.025, f"{v:.0%}", ha="center", va="bottom", fontsize=9.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 1.22)
    ax2.set_ylabel("Share of route posts")
    ax2.set_title(f"Provenance (route AUC = {route_auc:.3f})")
    ax2.legend(loc="upper right")

    fig.suptitle(f"Collection routes on Taglish test set (n = {n_tot})", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_02_collection_routes", done)


# ---------------------------------------------------------------------------
# (3) Taglish metrics with 95% CIs + majority-class line
# ---------------------------------------------------------------------------
def fig_03_taglish_metrics(taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    ci_data = _load_json(taglish_dir / "external_bootstrap_ci.json")
    if not ci_data:
        return _skip_fig("fig_03_taglish_metrics", "missing external_bootstrap_ci.json", skipped)

    rep = _load_json(taglish_dir / "taglish_test.report.json")
    rk = _load_json(taglish_dir / "predictors" / "ranking.json")
    maj_acc = None
    if rk and rk.get("models", {}).get("M1_content", {}).get("metrics"):
        maj_acc = float(rk["models"]["M1_content"]["metrics"]["majority_class_accuracy"])
    elif rep:
        c0 = int(rep["label_counts"]["0_not_credible"])
        c1 = int(rep["label_counts"]["1_credible"])
        maj_acc = max(c0, c1) / (c0 + c1)

    per_model = ci_data["per_model"]
    models = [m for m in ALL_MODELS if m in per_model]
    metrics = [("accuracy", "Accuracy", ""), ("f1_not_credible", "F1 (not credible)", "//"), ("weighted_f1", "Weighted F1", "..")]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.8))
    x = np.arange(len(models))
    w = 0.25

    for i, (m_key, m_lab, hatch) in enumerate(metrics):
        vals = np.array([per_model[m][m_key] for m in models])
        cis = np.array([per_model[m][m_key + "_ci95"] for m in models])
        xpos = x + (i - 1.0) * w
        ax.bar(
            xpos,
            vals,
            w,
            yerr=[vals - cis[:, 0], cis[:, 1] - vals],
            capsize=3,
            color=[MODEL_STYLE[m]["color"] for m in models],
            hatch=hatch,
            edgecolor="black",
            linewidth=0.6,
            error_kw={"lw": 1.0},
        )
        for xi, vi, ci in zip(xpos, vals, cis):
            ax.text(xi, ci[1] + 0.015, f"{vi:.3f}", ha="center", va="bottom", fontsize=9.0, rotation=90)

    if maj_acc is not None:
        ax.axhline(maj_acc, color="black", linestyle="--", linewidth=1.2)
        ax.text(len(models) - 0.55, maj_acc + 0.02, f"Majority-class acc. = {maj_acc:.3f}", ha="right", va="bottom", fontsize=9.0)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_STYLE[m]["label"] for m in models])
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title(f"Taglish test-set metrics with 95% CIs (n = {ci_data['n']})")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", hatch=h) for _, _, h in metrics]
    labels = [lab for _, lab, _ in metrics]
    if maj_acc is not None:
        handles.append(plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.2))
        labels.append(f"Majority baseline ({maj_acc:.3f})")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_03_taglish_metrics", done)


# ---------------------------------------------------------------------------
# (4) Taglish confusion matrices, 4 panels all filled
# ---------------------------------------------------------------------------
def _load_taglish_cm(m_name: str, taglish_dir: Path, predictions_dir: Path) -> tuple[np.ndarray | None, int | None]:
    mpath = taglish_dir / m_name / "external_metrics.json"
    if mpath.exists():
        d = json.loads(mpath.read_text(encoding="utf-8"))
        key = "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible"
        if key in d:
            [[tn, fp], [fn, tp]] = d[key]
            return np.array([[tp, fn], [fp, tn]], dtype=int), int(d.get("n", tn + fp + fn + tp))
    ppath = predictions_dir / m_name / "external_predictions.csv"
    if ppath.exists():
        df = pd.read_csv(ppath)
        mat = np.zeros((2, 2), dtype=int)
        for yt, yp in zip(df["y_true"].astype(int), df["y_pred"].astype(int)):
            mat[yt, yp] += 1
        return mat, len(df)
    return None, None


def fig_04_taglish_confusion_matrices(taglish_dir: Path, predictions_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    cms, ns = {}, []
    for m in ALL_MODELS:
        mat, n_m = _load_taglish_cm(m, taglish_dir, predictions_dir)
        if mat is not None:
            cms[m] = mat
            ns.append(n_m)
    if len(cms) < len(ALL_MODELS):
        return _skip_fig("fig_04_taglish_confusion_matrices", "missing Taglish metrics/predictions for one or more models", skipped)

    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, 5.2), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, ALL_MODELS):
        mat = cms[m]
        shares = mat / np.maximum(mat.sum(1, keepdims=True), 1)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]}\n({shares[i, j]:.1%})",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="white" if shares[i, j] > 0.5 else "black",
                )
        ax.set_title(MODEL_STYLE[m]["label"])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Not cred. (0)", "Credible (1)"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Not cred. (0)", "Credible (1)"])
        ax.grid(False)

    axes[0, 0].set_ylabel("True label")
    axes[1, 0].set_ylabel("True label")
    axes[1, 0].set_xlabel("Predicted label")
    axes[1, 1].set_xlabel("Predicted label")

    n_str = f"n = {ns[0]}" if ns and len(set(ns)) == 1 else "Taglish"
    fig.suptitle(f"Taglish confusion matrices ({n_str}; pos = not credible)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_04_taglish_confusion_matrices", done)


# ---------------------------------------------------------------------------
# (5) Accuracy by length bin
# ---------------------------------------------------------------------------
def fig_05_taglish_by_length(taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    d = _load_json(taglish_dir / "external_length_bins.json")
    if not d:
        return _skip_fig("fig_05_taglish_by_length", "missing external_length_bins.json", skipped)

    bins = list(d["bins_words"])
    labs = ["<20", "20-39", "40-99", "100+"]
    models = [m for m in ALL_MODELS if m in d["models"]]
    first = next(iter(d["models"].values()))
    n_tot = int(first.get("all_posts", {}).get("n") or sum(first[b]["n"] for b in bins))

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.4))
    x = np.arange(len(bins))
    for m in models:
        st = MODEL_STYLE[m]
        ys = [d["models"][m][b]["accuracy"] if d["models"][m][b]["n"] else np.nan for b in bins]
        ax.plot(x, ys, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=1.8, markersize=6, label=st["label"])

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab} words\n(n={first[b]['n']})" for lab, b in zip(labs, bins)])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Taglish accuracy by post word-count bin (n = {n_tot})")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_05_taglish_by_length", done)


# ---------------------------------------------------------------------------
# (6) M1 and M3 feature importance with odds ratios
# ---------------------------------------------------------------------------
def fig_06_m1_m3_importance(taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    rk = _load_json(taglish_dir / "predictors" / "ranking.json")
    if not rk:
        return _skip_fig("fig_06_m1_m3_importance", "missing predictors/ranking.json", skipped)

    m1 = rk.get("models", {}).get("M1_content")
    m3 = rk.get("models", {}).get("M3_content_source")
    if not m1 or m1.get("status") != "fitted" or not m3 or m3.get("status") != "fitted":
        return _skip_fig("fig_06_m1_m3_importance", "M1_content or M3_content_source not fitted", skipped)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(FIG_WIDTH, 6.6), gridspec_kw={"height_ratios": [len(m1["ranking"]), len(m3["ranking"])]}
    )

    for ax, mod, panel_title in [
        (ax1, m1, f"M1: Content only (n = {m1['counts']['n']}, AUC = {m1['metrics']['roc_auc']:.3f})"),
        (ax2, m3, f"M3: Content + Source (n = {m3['counts']['n']}, AUC = {m3['metrics']['roc_auc']:.3f})"),
    ]:
        items = mod["ranking"][::-1]
        feats = [r["feature"] for r in items]
        vals = np.array([r["importance_auc_drop"] for r in items], dtype=float)
        lo = np.array([r["importance_ci95"][0] for r in items], dtype=float)
        hi = np.array([r["importance_ci95"][1] for r in items], dtype=float)
        y = np.arange(len(feats))

        for yi, v, l_, h_ in zip(y, vals, lo, hi):
            col = C_NEG if v > 0 else C_POS
            hat = "" if v > 0 else "//"
            ax.barh(yi, v, color=col, hatch=hat, edgecolor="black", linewidth=0.6, alpha=0.9)
            ax.errorbar(v, yi, xerr=[[max(0.0, v - l_)], [max(0.0, h_ - v)]], fmt="none", ecolor="black", elinewidth=1.0, capsize=3)

        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        xmin = min(-0.11, float(np.min(lo)) - 0.015)
        xmax_data = max(0.18, float(np.max(hi)) + 0.015)
        span = xmax_data - xmin
        text_x = xmax_data + 0.02 * span
        ax.set_xlim(xmin, xmax_data + 0.78 * span)
        # Keep x-ticks strictly inside the bar/CI area so ticks do not sit under the OR text column.
        step = 0.1 if span <= 0.45 else 0.2
        first_tick = np.ceil(xmin / step) * step
        ax.set_xticks(np.round(np.arange(first_tick, xmax_data + 1e-9, step), 2))

        for yi, r in zip(y, items):
            ax.text(text_x, yi, _fmt_or_label(r["odds_ratios"]), va="center", ha="left", fontsize=9.0)

        ax.set_yticks(y)
        ax.set_yticklabels(feats)
        ax.set_title(panel_title)

    ax2.set_xlabel("Held-out ROC AUC drop when permuted (95% OOB CI; * OR 95% CI excludes 1)")
    fig.suptitle(f"Predictor importance and odds ratios (n = {m1['counts']['n']}; target = not credible [0])", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_06_m1_m3_importance", done)


# ---------------------------------------------------------------------------
# (7) IG category enrichment
# ---------------------------------------------------------------------------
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


def fig_07_ig_category_enrichment(results_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    data = _load_json(results_dir / "faithfulness" / "faithfulness.json")
    if not data:
        return _skip_fig("fig_07_ig_category_enrichment", "missing faithfulness/faithfulness.json", skipped)

    models = [m for m in TRANSFORMERS if m in data.get("models", {})]
    if not models:
        return _skip_fig("fig_07_ig_category_enrichment", "no transformer entries in faithfulness.json", skipped)

    n_posts = int(data["models"][models[0]].get("n_posts", 0))
    first_cats = data["models"][models[0]]["category_enrichment"]
    cats = [c for c in CAT_LABELS if c in first_cats]
    cats.sort(key=lambda c: float(np.mean([
        data["models"][m]["category_enrichment"][c]["enrichment"]
        for m in models
        if data["models"][m]["category_enrichment"][c]["enrichment"] is not None
    ])))

    y = np.arange(len(cats))
    bar_h = 0.25
    offsets = [(i - (len(models) - 1) / 2.0) * bar_h for i in range(len(models))]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.9))
    for i, m in enumerate(models):
        st = MODEL_STYLE[m]
        vals, elo, ehi = [], [], []
        cmap = data["models"][m]["category_enrichment"]
        for c in cats:
            v = cmap[c]["enrichment"]
            ci = cmap[c]["enrichment_ci95"]
            if v is None or ci is None:
                vals.append(0.0); elo.append(0.0); ehi.append(0.0)
            else:
                vals.append(float(v))
                elo.append(max(0.0, float(v) - float(ci[0])))
                ehi.append(max(0.0, float(ci[1]) - float(v)))
        ax.barh(
            y + offsets[i], vals, height=bar_h, xerr=[elo, ehi], capsize=2,
            color=st["color"], hatch=st["hatch"], edgecolor="black", linewidth=0.6,
            error_kw={"lw": 0.9}, label=st["label"],
        )

    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, label="Parity (1.0)")
    ax.set_yticks(y)
    ax.set_yticklabels([CAT_LABELS[c] for c in cats])
    ax.set_xlabel("IG enrichment (share of |IG attr| / share of words, 95% CI)")
    ax.set_title(f"IG category enrichment on core Taglish posts (n = {n_posts})")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_07_ig_category_enrichment", done)


# ---------------------------------------------------------------------------
# (8) IG faithfulness drops
# ---------------------------------------------------------------------------
def fig_08_ig_faithfulness_drops(results_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    data = _load_json(results_dir / "faithfulness" / "faithfulness.json")
    if not data:
        return _skip_fig("fig_08_ig_faithfulness_drops", "missing faithfulness/faithfulness.json", skipped)

    models = [m for m in TRANSFORMERS if m in data.get("models", {})]
    if not models:
        return _skip_fig("fig_08_ig_faithfulness_drops", "no transformer entries in faithfulness.json", skipped)

    n_posts = int(data["models"][models[0]].get("n_posts", 0))
    ks = ["10%", "20%", "30%"]
    x = np.arange(len(ks))
    pred_groups = [
        ("pred_not_credible", "Pred: Not cred. (0)"),
        ("pred_credible", "Pred: Credible (1)"),
    ]
    series = [
        ("comprehensiveness", "top", "Comp. Top IG", C_NEG, ""),
        ("comprehensiveness", "random", "Comp. Random", C_SKY, "//"),
        ("sufficiency", "top", "Suff. Top IG", C_POS, ".."),
        ("sufficiency", "random", "Suff. Random", C_AMB, "xx"),
    ]

    fig, axes = plt.subplots(2, len(models), figsize=(FIG_WIDTH, 4.9), sharex=True, sharey="row")
    if len(models) == 1:
        axes = axes[:, np.newaxis]

    bar_w = 0.19
    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]

    for r_idx, (grp_key, grp_lbl) in enumerate(pred_groups):
        for c_idx, m in enumerate(models):
            ax = axes[r_idx, c_idx]
            grp = data["models"][m]["faithfulness"].get(grp_key, {"n": 0, "by_k": {}})
            n_grp = int(grp.get("n", 0))
            if n_grp == 0:
                ax.text(0.5, 0.5, "n = 0", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks(x); ax.set_xticklabels(ks)
                ax.set_title(f"{MODEL_STYLE[m]['short']}\n(n={n_grp})" if r_idx == 0 else f"n={n_grp}")
                continue

            for s_idx, (mode, kind, lab, col, hat) in enumerate(series):
                means, elo, ehi = [], [], []
                for k_lbl in ks:
                    stat = grp["by_k"][k_lbl][mode][kind]["drop"]
                    val = float(stat["mean"])
                    lo, hi = stat["ci95"]
                    means.append(val)
                    elo.append(max(0.0, val - float(lo)))
                    ehi.append(max(0.0, float(hi) - val))
                ax.bar(
                    x + offsets[s_idx], means, width=bar_w, yerr=[elo, ehi], capsize=2,
                    color=col, hatch=hat, edgecolor="black", linewidth=0.5, error_kw={"lw": 0.8},
                    label=lab if (r_idx == 0 and c_idx == 0) else None,
                )
            ax.axhline(0.0, color="black", linewidth=0.7)
            ax.set_xticks(x); ax.set_xticklabels(ks)
            ax.set_title(f"{MODEL_STYLE[m]['short']} (n={n_grp})" if r_idx == 0 else f"n={n_grp}")
            if c_idx == 0:
                ax.set_ylabel(f"{grp_lbl}\nProb. drop")
            if r_idx == 1:
                ax.set_xlabel("Top-k% tokens")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=True)
    fig.suptitle(f"IG faithfulness probability drops (n = {n_posts}, 95% CI)", y=0.99)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    _save_fig(fig, out_dir, "fig_08_ig_faithfulness_drops", done)


# ---------------------------------------------------------------------------
# (9) Name swap flip rates (Taglish core posts)
# ---------------------------------------------------------------------------
def fig_09_name_swap_flip_rates(results_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    data = _load_json(results_dir / "faithfulness" / "faithfulness.json")
    if not data:
        return _skip_fig("fig_09_name_swap_flip_rates", "missing faithfulness/faithfulness.json", skipped)

    models = [m for m in TRANSFORMERS if m in data.get("models", {}) and "name_swap" in data["models"][m]]
    if not models:
        return _skip_fig("fig_09_name_swap_flip_rates", "no name_swap entries in faithfulness.json", skipped)

    ref_ns = data["models"][models[0]]["name_swap"]
    n_matched = int(ref_ns["n_matched_in_truncated"])
    n_total = int(ref_ns["n_total_posts"])
    slices: list[tuple[str, str]] = [("overall", f"Overall (n={n_matched})")]
    for cand in ("marcos", "robredo", "duterte", "pacquiao", "moreno", "lacson", "sotto", "pangilinan"):
        c_n = int(ref_ns.get("per_candidate", {}).get(cand, {}).get("n", 0))
        if c_n >= 30:
            slices.append((cand, f"{cand.capitalize()} (n={c_n})"))

    fig, axes = plt.subplots(1, len(slices), figsize=(FIG_WIDTH, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(models))
    w = 0.36
    ymax = 0.0

    for ax, (s_key, s_title) in zip(axes, slices):
        for off, cond, lab, col, hat in [(-w / 2, "mask", "Mask", C_NEG, ""), (w / 2, "swap", "Swap", C_POS, "//")]:
            vals, elo, ehi = [], [], []
            for m in models:
                ns = data["models"][m]["name_swap"]
                entry = ns["overall"] if s_key == "overall" else ns["per_candidate"][s_key]
                fr = entry[cond]["flip_rate"]
                v = float(fr["mean"])
                lo, hi = fr["ci95"]
                vals.append(v)
                elo.append(max(0.0, v - float(lo)))
                ehi.append(max(0.0, float(hi) - v))
                ymax = max(ymax, float(hi))
            ax.bar(
                x + off, vals, w, yerr=[elo, ehi], capsize=2.5,
                color=col, hatch=hat, edgecolor="black", linewidth=0.6, error_kw={"lw": 0.9},
                label=lab if s_key == "overall" else None,
            )
            for xi, v, h_ in zip(x + off, vals, ehi):
                ax.text(xi, v + h_ + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9.0, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_STYLE[m]["short"] for m in models], rotation=15, ha="right")
        ax.set_title(s_title)

    axes[0].set_ylabel("Verdict flip rate")
    for ax in axes:
        ax.set_ylim(0.0, max(0.38, ymax + 0.10))
    axes[0].legend(loc="upper left", frameon=True)
    fig.suptitle(f"Candidate-name mask & swap flip rates (n = {n_matched} of {n_total} posts)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_09_name_swap_flip_rates", done)


# ---------------------------------------------------------------------------
# (10) Predictor scorecard
# ---------------------------------------------------------------------------
CAT_SHORT = {
    "emphasis": "Emphasis",
    "links_tags": "Links & tags",
    "candidate_names": "Candidate names",
    "numbers_dates": "Numbers & dates",
    "election_terms": "Election terms",
    "english_function": "English func.",
    "tagalog_function": "Tagalog func.",
    "news_outlets": "News outlets",
    "accusation_verdict": "Accusation/verd.",
    "hearsay_attribution": "Hearsay attr.",
}


def fig_10_predictor_scorecard(taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    sc = _load_json(taglish_dir / "scorecard" / "scorecard.json")
    if not sc:
        return _skip_fig("fig_10_predictor_scorecard", "missing scorecard/scorecard.json", skipped)

    rows = sc["rows"]
    models = sc["models"]
    src = sc["sources_present"]
    use_a = bool(src.get("corpus_a_taglish"))
    use_b = bool(src.get("corpus_b_internal_test"))
    n_tag = (sc.get("corpus_a_meta") or {}).get("n_total_posts", "?")
    n_trn = (sc.get("line_c_meta") or {}).get("n_rows", "?")

    n_cats = len(rows)
    y_pos = np.arange(n_cats)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    offsets = np.linspace(-0.22, 0.22, len(models))
    if use_a:
        for idx_m, m in enumerate(models):
            st = MODEL_STYLE[m]
            vals = np.array([r["taglish_excess_abs_per_model"][m] for r in rows], dtype=float)
            cis = np.array([r["taglish_excess_abs_ci95_per_model"][m] for r in rows], dtype=float)
            elo = np.maximum(0.0, vals - cis[:, 0])
            ehi = np.maximum(0.0, cis[:, 1] - vals)
            ax1.errorbar(
                vals, y_pos + offsets[idx_m], xerr=[elo, ehi],
                fmt=st["marker"], color=st["color"], ecolor=st["color"],
                markersize=5.0, elinewidth=1.0, capsize=2.0, label=st["short"],
            )
        ax1.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        unranked_idx = [i for i, r in enumerate(rows) if (r.get("taglish_n") or 0) < 30]
        if unranked_idx and min(unranked_idx) > 0:
            ax1.axhline(min(unranked_idx) - 0.5, color="#666666", linestyle=":", linewidth=1.0)
        ax1.set_xlabel("Excess |dP(NC)| vs control")
        ax1.set_title("A. Taglish sensitivity")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True, columnspacing=0.9, handletextpad=0.4)
    else:
        ax1.text(0.5, 0.5, "Taglish [pending]", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("A. Taglish sensitivity")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([
        f"{CAT_SHORT.get(r['category'], r['category'])} ({r['taglish_n']})" if r.get("taglish_n") is not None else r["category"]
        for r in rows
    ])
    ax1.invert_yaxis()
    ax1.grid(axis="x", alpha=0.3)

    col_labels = ["RT", "mB", "XR", "Tag\nCon"]
    if use_b:
        col_labels.append("Int\nCon")
    col_labels.extend(["Trn\nNews", "M1\nLbl"])

    mat = np.full((n_cats, len(col_labels)), np.nan)
    cell_texts = [[""] * len(col_labels) for _ in range(n_cats)]

    for i, r in enumerate(rows):
        a_n = r.get("taglish_n") or 0
        vals_row: list[Any] = [
            *(r["taglish_rank_per_model"][m] if (use_a and a_n >= 30) else None for m in models),
            r["taglish_consensus_median_rank"] if (use_a and a_n >= 30) else None,
        ]
        if use_b:
            vals_row.append(r["internal_consensus_median_rank"] if (r.get("internal_n") or 0) >= 30 else None)
        vals_row.extend([
            r["training_corpus_rank"] if src.get("line_c_training_association") else None,
            r["human_label_ranking"] if src.get("human_label_ranking") == "available" and isinstance(r["human_label_ranking"], int) else None,
        ])

        for j, v in enumerate(vals_row):
            if v is not None:
                fv = float(v)
                mat[i, j] = fv
                cell_texts[i][j] = str(int(fv)) if fv.is_integer() else f"{fv:.1f}"
            else:
                if j < 4 and use_a and a_n < 30:
                    cell_texts[i][j] = "<30"
                elif j == len(col_labels) - 1 and src.get("human_label_ranking") == "available" and not r["human_label_mapping"]["comparable"]:
                    cell_texts[i][j] = "-"
                else:
                    cell_texts[i][j] = "pend"

    shade = np.where(np.isnan(mat), 0.0, 1.0 - (mat - 1.0) / 11.0)
    ax2.imshow(shade, cmap="Greys", vmin=0.0, vmax=1.25, aspect="auto")
    for i in range(n_cats):
        for j in range(len(col_labels)):
            val = mat[i, j]
            txt_col = "white" if (not np.isnan(val) and val <= 2.5) else ("#666666" if np.isnan(val) else "#111111")
            wt = "bold" if (not np.isnan(val) and val <= 3.0) else "normal"
            ax2.text(j, i, cell_texts[i][j], ha="center", va="center", fontsize=9.0, color=txt_col, fontweight=wt)

    ax2.set_xticks(np.arange(len(col_labels)))
    ax2.set_xticklabels(col_labels)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_title("B. Rank (1 = strongest)")
    ax2.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, n_cats, 1), minor=True)
    ax2.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.5)
    ax2.tick_params(which="minor", bottom=False, left=False)

    fig.suptitle(f"Predictor scorecard (Taglish n = {n_tag}; Train n = {n_trn:,})", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_10_predictor_scorecard", done)


# ---------------------------------------------------------------------------
# (11) ROC curves per model on Taglish with AUC and 95% CI in legend
# ---------------------------------------------------------------------------
def fig_11_taglish_roc_curves(predictions_dir: Path, taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    try:
        _, y_pos, scores_by_model, _ = _load_aligned_predictions(predictions_dir, ALL_MODELS)
    except FileNotFoundError as e:
        return _skip_fig("fig_11_taglish_roc_curves", str(e), skipped)

    auc_json = _load_json(taglish_dir / "auc" / "auc_report.json")
    if auc_json and auc_json.get("n") == len(y_pos) and set(ALL_MODELS).issubset(auc_json.get("per_model", {})):
        per_model = auc_json["per_model"]
    else:
        per_model, _ = paired_bootstrap_auc(y_pos, scores_by_model, resamples=2000, seed=42)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.3))
    ax.plot([0, 1], [0, 1], color="#666666", linestyle="-", linewidth=1.0, alpha=0.6, label="Chance (AUC = 0.500)")

    for m in ALL_MODELS:
        st = MODEL_STYLE[m]
        fpr, tpr, _ = compute_roc_points(y_pos, scores_by_model[m])
        info = per_model[m]
        auc_v = info["roc_auc"]
        lo, hi = info["roc_auc_ci95"]
        ax.plot(
            fpr, tpr,
            color=st["color"], linestyle=st["ls"], linewidth=1.9,
            label=f"{st['label']} ({auc_v:.3f} [{lo:.3f}, {hi:.3f}])",
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False positive rate (credible called not credible)")
    ax.set_ylabel("True positive rate (not-credible recall)")
    ax.set_title(f"Taglish ROC curves (n = {len(y_pos)}; pos = not credible [0])")
    ax.legend(loc="lower right", frameon=True, title="Model: AUC [95% CI]")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_11_taglish_roc_curves", done)


# ---------------------------------------------------------------------------
# (12) Top IG words per model (optional: results/taglish/ig_predictors/)
# ---------------------------------------------------------------------------
def fig_12_taglish_ig_top_words(taglish_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    ig_dir = taglish_dir / "ig_predictors"
    if not ig_dir.exists():
        return _skip_fig("fig_12_taglish_ig_top_words", f"{ig_dir} does not exist", skipped)

    tok_path = ig_dir / "ig_top_tokens.json"
    if not tok_path.exists():
        return _skip_fig("fig_12_taglish_ig_top_words", f"missing {tok_path}", skipped)

    d = _load_json(tok_path) or {}
    tops = d.get("top_tokens", {})
    ms = [m for m in TRANSFORMERS if m in tops]
    if not ms:
        return _skip_fig("fig_12_taglish_ig_top_words", "no transformer entries in ig_top_tokens.json", skipped)

    fig, axes = plt.subplots(1, len(ms), figsize=(FIG_WIDTH, 3.8))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        rows = tops[m]["toward_not_credible"][:10][::-1]
        st = MODEL_STYLE[m]
        ax.barh([r["word"] for r in rows], [r["sum_attr"] for r in rows], color=st["color"], hatch=st["hatch"], edgecolor="black", linewidth=0.5)
        ax.set_title(f"{st['short']}\n(n = {tops[m]['n_posts']})")
        ax.set_xlabel("Summed IG attr.")

    fig.suptitle("Taglish IG top words toward not credible (0)", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_12_taglish_ig_top_words", done)


# ---------------------------------------------------------------------------
# (13) Name swap on internal test set (optional: results/name_audit/)
# ---------------------------------------------------------------------------
def fig_13_internal_name_swap(results_dir: Path, out_dir: Path, done: list[str], skipped: list[str]) -> None:
    audit_dir = results_dir / "name_audit"
    if not audit_dir.exists():
        return _skip_fig("fig_13_internal_name_swap", f"{audit_dir} does not exist", skipped)

    p_path = audit_dir / "perturbation_audit.json"
    if not p_path.exists():
        return _skip_fig("fig_13_internal_name_swap", f"missing {p_path}", skipped)

    d = _load_json(p_path) or {}
    models = [m for m in TRANSFORMERS if m in d.get("models", {}) and d["models"][m].get("overall", {}).get("n", 0) > 0]
    if not models:
        return _skip_fig("fig_13_internal_name_swap", "no matched internal models in perturbation_audit.json", skipped)

    n_matched = int(d["models"][models[0]]["overall"]["n"])
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
    x = np.arange(len(models))
    w = 0.25
    for off, cond, lab, col, hat in [
        (-w, "mask", "Mask", C_NEG, ""),
        (0.0, "swap", "Swap", C_POS, "//"),
        (w, "control", "Control (5x)", C_GREY, ".."),
    ]:
        vals, elo, ehi = [], [], []
        for m in models:
            fr = d["models"][m]["overall"][cond]["share_flipped"]
            v = float(fr["mean"])
            lo, hi = fr["ci95"]
            vals.append(v); elo.append(max(0.0, v - float(lo))); ehi.append(max(0.0, float(hi) - v))
        ax.bar(x + off, vals, w, yerr=[elo, ehi], capsize=2.5, color=col, hatch=hat, edgecolor="black", linewidth=0.6, label=lab)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_STYLE[m]["label"] for m in models])
    ax.set_ylabel("Verdict flip rate")
    ax.set_title(f"Internal test set: name mask/swap flip rates (n = {n_matched})")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_13_internal_name_swap", done)


def generate_all_paper_figures(
    results_dir: Path,
    taglish_dir: Path,
    predictions_dir: Path,
    out_dir: Path,
    data_report_dir: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Generate all available paper figures and return (done, skipped)."""
    apply_paper_style()
    dr_dir = data_report_dir or (ROOT / "data_report" / "out")
    done: list[str] = []
    skipped: list[str] = []

    fig_01_candidate_funnel(dr_dir, taglish_dir, out_dir, done, skipped)
    fig_02_collection_routes(taglish_dir, out_dir, done, skipped)
    fig_03_taglish_metrics(taglish_dir, out_dir, done, skipped)
    fig_04_taglish_confusion_matrices(taglish_dir, predictions_dir, out_dir, done, skipped)
    fig_05_taglish_by_length(taglish_dir, out_dir, done, skipped)
    fig_06_m1_m3_importance(taglish_dir, out_dir, done, skipped)
    fig_07_ig_category_enrichment(results_dir, out_dir, done, skipped)
    fig_08_ig_faithfulness_drops(results_dir, out_dir, done, skipped)
    fig_09_name_swap_flip_rates(results_dir, out_dir, done, skipped)
    fig_10_predictor_scorecard(taglish_dir, out_dir, done, skipped)
    fig_11_taglish_roc_curves(predictions_dir, taglish_dir, out_dir, done, skipped)
    fig_12_taglish_ig_top_words(taglish_dir, out_dir, done, skipped)
    fig_13_internal_name_swap(results_dir, out_dir, done, skipped)

    print(f"\nmade {len(done)}: {', '.join(done)}\nskipped {len(skipped)}: {', '.join(skipped)}")
    return done, skipped


def main(argv: list[str] | None = None) -> tuple[list[str], list[str]]:
    ap = argparse.ArgumentParser(description="Generate all paper figures (PNG 300 dpi + PDF) from saved results.")
    ap.add_argument("--results", default="results", help="Main results directory")
    ap.add_argument("--taglish-dir", default="results/taglish", help="Taglish results directory")
    ap.add_argument("--predictions-dir", default=str(DEFAULT_PRED_DIR), help="Read-only Taglish predictions directory")
    ap.add_argument("--out", default="results/paper_figures", help="Output directory for paper figures")
    ap.add_argument("--data-report", default=str(ROOT / "data_report" / "out"), help="Data report JSON directory")
    args = ap.parse_args(argv)
    return generate_all_paper_figures(
        results_dir=Path(args.results),
        taglish_dir=Path(args.taglish_dir),
        predictions_dir=Path(args.predictions_dir),
        out_dir=Path(args.out),
        data_report_dir=Path(args.data_report),
    )


if __name__ == "__main__":
    main()
