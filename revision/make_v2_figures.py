"""Generate Stage 7 publication figures from verified Revision v2 results.

Reads only verified outputs under results/revision_v2_2026-12-07/ and writes
PNG + PDF figures plus README.md to:
  - tsektxt-model-training/results/revision_v2_2026-12-07/figures/
  - tsektxt-thesis/outputs/figures_v2/
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TRAIN_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = TRAIN_ROOT.parent / "tsektxt-thesis"
RES_DIR = TRAIN_ROOT / "results" / "revision_v2_2026-12-07"
RES_V3_DIR = TRAIN_ROOT / "results" / "revision_v3_2026-12-08"
FIG_DIR = RES_DIR / "figures"
THESIS_FIG_DIR = THESIS_ROOT / "outputs" / "figures_v2"

MODELS = ["roberta-tagalog", "mbert", "xlmr"]
LABELS = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
    "baseline-tfidf-v2": "TF-IDF (3-gram, 128w)",
}
COLORS = {
    "roberta-tagalog": "#2563eb",
    "mbert": "#d97706",
    "xlmr": "#059669",
    "defended": "#94a3b8",
    "tfidf": "#64748b",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"{name}.{ext}"
        fig.savefig(out)
        shutil.copy2(out, THESIS_FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


def make_fig1_internal_vs_external(cmp_data: dict) -> None:
    """Compare TF-IDF and fine-tuned transformers across Internal n=3,798 and Taglish n=245."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Internal Test (n=3,798) Accuracy & Macro-F1
    ax = axes[0]
    cats = ["RoBERTa-Tagalog", "mBERT", "XLM-RoBERTa", "TF-IDF\n(128w)"]
    x = np.arange(len(cats))
    w = 0.34

    v2_acc = [cmp_data["v2_models"]["internal_full"][m]["accuracy"] for m in MODELS] + [
        cmp_data["baseline_tfidf"]["internal_full"]["accuracy"]
    ]
    v2_mf1 = [cmp_data["v2_models"]["internal_full"][m]["macro_f1"] for m in MODELS] + [
        cmp_data["baseline_tfidf"]["internal_full"]["macro_f1"]
    ]
    ci_acc = [cmp_data["stats"]["internal_full_ci95"][m]["accuracy_ci95"] for m in MODELS] + [
        cmp_data["stats"]["internal_full_ci95"]["baseline-tfidf-v2"]["accuracy_ci95"]
    ]
    err_lo = [max(0.0, v - c[0]) for v, c in zip(v2_acc, ci_acc)]
    err_hi = [max(0.0, c[1] - v) for v, c in zip(v2_acc, ci_acc)]

    bars_acc = ax.bar(x - w / 2, v2_acc, width=w, color="#1d4ed8", yerr=[err_lo, err_hi], capsize=3, label="Accuracy (95% CI)")
    bars_mf1 = ax.bar(x + w / 2, v2_mf1, width=w, color="#0ea5e9", label="Macro-F1")
    for b, val in zip(bars_acc, v2_acc):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    for b, val in zip(bars_mf1, v2_mf1):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.75, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Score")
    ax.set_title("A. Internal News Test (n = 3,798)")
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=True)

    # Panel B: Taglish-245 Accuracy, Macro-F1 & Credible Recall
    ax = axes[1]
    w3 = 0.25
    v2_ext_acc = [cmp_data["v2_models"]["external_taglish"][m]["accuracy"] for m in MODELS] + [
        cmp_data["baseline_tfidf"]["external_taglish"]["accuracy"]
    ]
    v2_ext_mf1 = [cmp_data["v2_models"]["external_taglish"][m]["macro_f1"] for m in MODELS] + [
        cmp_data["baseline_tfidf"]["external_taglish"]["macro_f1"]
    ]
    v2_ext_rc = [cmp_data["v2_models"]["external_taglish"][m]["recall_credible"] for m in MODELS] + [
        cmp_data["baseline_tfidf"]["external_taglish"]["recall_credible"]
    ]
    ci_mf1 = [cmp_data["stats"]["external_taglish_ci95"][m]["macro_f1_ci95"] for m in MODELS] + [
        cmp_data["stats"]["external_taglish_ci95"]["baseline-tfidf-v2"]["macro_f1_ci95"]
    ]
    err_lo_b = [max(0.0, v - c[0]) for v, c in zip(v2_ext_mf1, ci_mf1)]
    err_hi_b = [max(0.0, c[1] - v) for v, c in zip(v2_ext_mf1, ci_mf1)]

    bars_eacc = ax.bar(x - w3, v2_ext_acc, width=w3, color="#64748b", label="Accuracy")
    bars_mf1_b = ax.bar(x, v2_ext_mf1, width=w3, color="#059669", yerr=[err_lo_b, err_hi_b], capsize=3, label="Macro-F1 (95% CI)")
    bars_rc = ax.bar(x + w3, v2_ext_rc, width=w3, color="#f59e0b", label="Credible Recall")
    for b, val in zip(bars_eacc, v2_ext_acc):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    for b, val in zip(bars_mf1_b, v2_ext_mf1):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.072, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    for b, val in zip(bars_rc, v2_ext_rc):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.4167, color="#dc2626", linestyle="--", linewidth=1, label="Always-not-credible Macro-F1 (0.417)")
    ax.set_ylim(0.0, 0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Score")
    ax.set_title("B. External Taglish Benchmark (n = 245)")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle("In-Domain Philippine News Performance vs. Out-of-Domain Taglish Generalization", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig1_internal_vs_external_v2")


def make_fig2_ablations() -> None:
    """Section B ablations: 3-seed stability, max_length=256, and boilerplate stripping."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x = np.arange(len(MODELS))
    w = 0.22

    # Collect verified metrics
    s42_i = [load_json(RES_DIR / m / "metrics.json")["accuracy"] for m in MODELS]
    s43_i = [load_json(RES_DIR / "ablation_seed43" / m / "metrics.json")["accuracy"] for m in MODELS]
    s44_i = [load_json(RES_DIR / "ablation_seed44" / m / "metrics.json")["accuracy"] for m in MODELS]
    l256_i = [load_json(RES_DIR / "ablation_len256" / m / "metrics.json")["accuracy"] for m in MODELS]
    nobp_i = [load_json(RES_DIR / "ablation_no_boilerplate" / m / "metrics.json")["accuracy"] for m in MODELS]

    s42_e = [load_json(RES_DIR / m / "external_metrics_taglish245.json")["macro_f1"] for m in MODELS]
    s43_e = [load_json(RES_DIR / "ablation_seed43" / m / "external_metrics_taglish245.json")["macro_f1"] for m in MODELS]
    s44_e = [load_json(RES_DIR / "ablation_seed44" / m / "external_metrics_taglish245.json")["macro_f1"] for m in MODELS]
    l256_e = [load_json(RES_DIR / "ablation_len256" / m / "external_metrics_taglish245.json")["macro_f1"] for m in MODELS]
    nobp_e = [load_json(RES_DIR / "ablation_no_boilerplate" / m / "external_metrics_taglish245.json")["macro_f1"] for m in MODELS]

    mean_i = [float(np.mean([a, b, c])) for a, b, c in zip(s42_i, s43_i, s44_i)]
    sd_i = [float(np.std([a, b, c], ddof=1)) for a, b, c in zip(s42_i, s43_i, s44_i)]
    mean_e = [float(np.mean([a, b, c])) for a, b, c in zip(s42_e, s43_e, s44_e)]
    sd_e = [float(np.std([a, b, c], ddof=1)) for a, b, c in zip(s42_e, s43_e, s44_e)]

    # Panel A: Internal Accuracy
    ax = axes[0]
    ax.bar(x - w, mean_i, width=w, yerr=sd_i, capsize=3, color="#2563eb", label="3-Seed Mean ± SD (len=128)")
    ax.bar(x, l256_i, width=w, color="#7c3aed", label="Ablation: max_length=256")
    ax.bar(x + w, nobp_i, width=w, color="#0d9488", label="Ablation: no_boilerplate")
    for idx in range(len(MODELS)):
        ax.text(x[idx] - w, mean_i[idx] + sd_i[idx] + 0.003, f"{mean_i[idx]:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[idx], l256_i[idx] + 0.003, f"{l256_i[idx]:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[idx] + w, nobp_i[idx] + 0.003, f"{nobp_i[idx]:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.89, 0.992)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS])
    ax.set_ylabel("Accuracy")
    ax.set_title("A. Internal News Test Accuracy Across Ablations")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel B: Taglish-245 Macro-F1
    ax = axes[1]
    ax.bar(x - w, mean_e, width=w, yerr=sd_e, capsize=3, color="#2563eb", label="3-Seed Mean ± SD (len=128)")
    # Overlay individual seed dots
    for idx in range(len(MODELS)):
        for sv in (s42_e[idx], s43_e[idx], s44_e[idx]):
            ax.scatter(x[idx] - w, sv, color="#1e293b", s=18, zorder=5)
    ax.bar(x, l256_e, width=w, color="#7c3aed", label="Ablation: max_length=256")
    ax.bar(x + w, nobp_e, width=w, color="#0d9488", label="Ablation: no_boilerplate")
    for idx in range(len(MODELS)):
        ax.text(x[idx] - w, mean_e[idx] + sd_e[idx] + 0.012, f"{mean_e[idx]:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[idx], l256_e[idx] + 0.012, f"{l256_e[idx]:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[idx] + w, nobp_e[idx] + 0.012, f"{nobp_e[idx]:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.4167, color="#dc2626", linestyle="--", linewidth=1, label="Always-not-credible (0.417)")
    ax.set_ylim(0.35, 0.67)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS])
    ax.set_ylabel("Macro-F1")
    ax.set_title("B. External Taglish-245 Macro-F1 (dots = seeds 42/43/44)")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)

    fig.suptitle("Robustness Ablations: Longer Inputs & Boilerplate Stripping Do Not Solve Domain Shift", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig2_ablation_robustness_v2")


def make_fig3_confusions(cmp_data: dict) -> None:
    """1x4 grid of confusion matrices on Taglish n=245 across the 3 transformers + TF-IDF."""
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6))
    items = [
        ("RoBERTa-Tagalog", cmp_data["v2_models"]["external_taglish"]["roberta-tagalog"]),
        ("mBERT", cmp_data["v2_models"]["external_taglish"]["mbert"]),
        ("XLM-RoBERTa", cmp_data["v2_models"]["external_taglish"]["xlmr"]),
        ("TF-IDF (3-gram, 128w)", cmp_data["baseline_tfidf"]["external_taglish"]),
    ]
    for c_idx, (title, entry) in enumerate(items):
        ax = axes[c_idx]
        cm = np.array(entry["confusion_matrix_[[tp,fn],[fp,tn]]_not_credible_first"])
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = cm / np.maximum(row_sums, 1)
        ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                pct = 100.0 * norm[i, j]
                color = "white" if norm[i, j] > 0.55 else "#0f172a"
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred NC (0)", "Pred Cred (1)"], fontsize=8)
        if c_idx == 0:
            ax.set_yticklabels(["True NC (0)", "True Cred (1)"], fontsize=8)
        else:
            ax.set_yticklabels(["", ""])
        ax.set_title(f"{title}\nR_cred={entry['recall_credible']:.1%} | MF1={entry['macro_f1']:.3f}", fontsize=9)
    fig.suptitle("Taglish-245 Confusion Matrices (Seed 42, 128 Tokens vs. TF-IDF Baseline)", fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig3_confusion_matrices_taglish245_v2")


def make_fig4_calibration(cal_rep: dict, ext_cal_rep: dict) -> None:
    """2x3 reliability diagrams: Row A = Internal News (n=3,798) vs. Row B = Taglish-245 under frozen temperatures."""
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.4))
    cohorts = [
        ("A. Internal News Test (n = 3,798)", cal_rep, 10, 0.35, 1.04, "upper left"),
        ("B. External Taglish-245 (n = 245, Frozen News T)", ext_cal_rep["cohorts"]["taglish_245"], 3, -0.05, 1.08, "lower right"),
    ]
    for r_idx, (row_title, source_dict, min_bin_n, y_lo, y_hi, leg_loc) in enumerate(cohorts):
        for c_idx, m in enumerate(MODELS):
            ax = axes[r_idx, c_idx]
            rep = source_dict[m]
            for state, color, marker, lbl in [
                ("before", "#94a3b8", "o", f"Raw (ECE={rep['before']['ece_15_bins']:.4f})"),
                ("after", COLORS[m], "s", f"Scaled T={rep['after'].get('T', rep.get('T')):.2f} (ECE={rep['after']['ece_15_bins']:.4f})"),
            ]:
                bins = [b for b in rep[state]["reliability_bins"] if b["n"] and b["n"] >= min_bin_n]
                xs = [b["mean_confidence"] for b in bins]
                ys = [b["accuracy"] for b in bins]
                ax.plot(xs, ys, marker=marker, color=color, linewidth=1.8, markersize=4.5, label=lbl)
            ax.plot([0.45, 1.0], [0.45, 1.0], "k--", linewidth=1, alpha=0.6, label="Perfect calibration")
            ax.set_xlim(0.45, 1.02)
            ax.set_ylim(y_lo, y_hi)
            if r_idx == 1:
                ax.set_xlabel("Mean Confidence")
            if c_idx == 0:
                ax.set_ylabel("Empirical Accuracy")
            title_prefix = f"{row_title}\n" if c_idx == 1 else ""
            ax.set_title(f"{title_prefix}{LABELS[m]}")
            ax.legend(loc=leg_loc, fontsize=7.0, framealpha=0.92)
    fig.suptitle("Calibration Under Domain Shift: News-Fitted Temperature Scaling Halves News ECE-15 Yet Leaves Taglish Miscalibrated", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_calibration_reliability_v2")


def make_fig5_ig_and_entities(ig_sum: dict, ent: dict, agree: dict) -> None:
    """Phrase IG faithfulness, entity-category attribution share, and cross-model agreement."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    x = np.arange(len(MODELS))
    w = 0.32

    # Panel A: Masking faithfulness
    ax = axes[0]
    phrase_f = [ig_sum["models"][m]["masking_faithfulness"]["share_top_gt_control"] for m in MODELS]
    bigram_f = [ig_sum["models"][m]["masking_faithfulness"]["fixed_bigram_share_top_gt_control"] for m in MODELS]
    b1 = ax.bar(x - w / 2, phrase_f, width=w, color="#2563eb", label="Syntax-grouped Phrase IG")
    b2 = ax.bar(x + w / 2, bigram_f, width=w, color="#64748b", label="Fixed 2-word Bigram")
    for b, v in list(zip(b1, phrase_f)) + list(zip(b2, bigram_f)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.1%}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS])
    ax.set_ylabel("Share (|Δmargin_top| > |Δmargin_ctrl|)")
    ax.set_title("A. Masking Faithfulness (n = 245)")
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel B: Entity attribution share
    ax = axes[1]
    cats = [
        ("non_entity_claim_or_cue", "Non-entity claim/cue", "#2563eb"),
        ("person", "Person", "#d97706"),
        ("capitalized_entity", "Other cap. entity", "#94a3b8"),
        ("institution", "Institution", "#059669"),
        ("outlet_or_platform", "Outlet/platform", "#7c3aed"),
    ]
    bottom = np.zeros(len(MODELS))
    for key, label, col in cats:
        vals = np.array([ent[m]["attribution_share_by_category"].get(key, 0.0) for m in MODELS])
        ax.bar(x, vals, width=0.52, bottom=bottom, color=col, label=label)
        bottom += vals
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS])
    ax.set_ylabel("Share of Substantive |IG| Weight")
    ax.set_title("B. Attribution Share by Category")
    ax.legend(loc="lower left", fontsize=7, ncol=2)

    # Panel C: Cross-model signed Top-3 Jaccard overlap
    ax = axes[2]
    pairs = list(agree["pairwise_top3_phrase_agreement"].keys())
    pair_lbls = ["RoBERTa\nvs mBERT", "RoBERTa\nvs XLM-R", "mBERT\nvs XLM-R"]
    px = np.arange(len(pairs))
    pw = 0.26
    all_j = [agree["pairwise_top3_phrase_agreement"][p]["mean_top3_signed_jaccard"] for p in pairs]
    agr_j = [agree["pairwise_top3_phrase_agreement"][p]["mean_signed_jaccard_when_label_agree"] for p in pairs]
    dis_j = [agree["pairwise_top3_phrase_agreement"][p]["mean_signed_jaccard_when_label_disagree"] for p in pairs]
    ax.bar(px - pw, all_j, width=pw, color="#1d4ed8", label="All 245 posts")
    ax.bar(px, agr_j, width=pw, color="#059669", label="Label agree")
    ax.bar(px + pw, dis_j, width=pw, color="#dc2626", label="Label disagree")
    ax.set_ylim(0.0, 0.30)
    ax.set_xticks(px)
    ax.set_xticklabels(pair_lbls)
    ax.set_ylabel("Mean Top-3 Signed Jaccard")
    ax.set_title("C. Cross-Model Phrase Agreement")
    ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Taglish-245 Phrase Integrated Gradients: Faithfulness, Non-Entity Dominance & Cross-Model Overlap", fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig5_ig_faithfulness_and_entities_v2")


def make_fig6_diagnostics(diag: dict) -> None:
    """Diagnostics: Taglish length-bin Macro-F1 and political-name substitution spread."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Length bins on Taglish-245
    ax = axes[0]
    bins = ["under_20", "20_to_39", "40_to_99", "100_plus"]
    bin_lbls = ["<20w\n(n=47)", "20–39w\n(n=76)", "40–99w\n(n=80)", "100+w\n(n=42)"]
    bx = np.arange(len(bins))
    for m in MODELS:
        ys = [diag["models"][m]["length_bins_taglish_245"][b]["macro_f1"] for b in bins]
        ax.plot(bx, ys, marker="o", linewidth=2, color=COLORS[m], label=LABELS[m])
    ax.set_xticks(bx)
    ax.set_xticklabels(bin_lbls)
    ax.set_ylim(0.35, 0.70)
    ax.set_ylabel("Macro-F1")
    ax.set_title("A. Taglish-245 Macro-F1 by Post Word Length")
    ax.legend(loc="lower left", fontsize=8)

    # Panel B: Political-name substitution max probability spread
    ax = axes[1]
    tx = np.arange(len(MODELS))
    tw = 0.32
    t0 = [diag["models"][m]["political_name_sensitivity"][0]["max_prob_spread"] for m in MODELS]
    t1 = [diag["models"][m]["political_name_sensitivity"][1]["max_prob_spread"] for m in MODELS]
    b0 = ax.bar(tx - tw / 2, t0, width=tw, color="#0ea5e9", label="Template 0 (neutral statement)")
    b1 = ax.bar(tx + tw / 2, t1, width=tw, color="#ef4444", label="Template 1 (neutral inquiry)")
    for b, v in list(zip(b0, t0)) + list(zip(b1, t1)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.0, 1.24)
    ax.set_xticks(tx)
    ax.set_xticklabels([LABELS[m] for m in MODELS])
    ax.set_ylabel("Max P(not_credible) Spread Across 5 Names")
    ax.set_title("B. Political-Name Swap Spread in Neutral Contexts")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("Diagnostic Stress Tests: Length Sensitivity & Identity-Swap Stability", fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig6_diagnostics_v2")


def make_fig7_v3_probe(v3_cmp: dict, v3_diag: dict) -> None:
    """Compare Revision v2, Revision v3 (neg+entity+crop), and ablation_v3_neg_only on Taglish-245 & diagnostics."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    x = np.arange(len(MODELS))
    w = 0.26

    v2_mf1 = [v3_cmp["v2_reference"]["external_taglish"][m]["macro_f1"] for m in MODELS]
    v3_mf1 = [v3_cmp["v3_models"]["external_taglish"][m]["macro_f1"] for m in MODELS]
    neg_mf1 = [v3_cmp["ablations"]["ablation_v3_neg_only"][m]["taglish245_macro_f1"] for m in MODELS]

    v2_rc = [v3_cmp["v2_reference"]["external_taglish"][m]["recall_credible"] for m in MODELS]
    v3_rc = [v3_cmp["v3_models"]["external_taglish"][m]["recall_credible"] for m in MODELS]
    neg_rc = [v3_cmp["ablations"]["ablation_v3_neg_only"][m]["taglish245_recall_credible"] for m in MODELS]

    short_labels = ["RoBERTa-\nTagalog", "mBERT", "XLM-\nRoBERTa"]

    # Panel A: Taglish-245 Macro-F1
    ax = axes[0]
    b1 = ax.bar(x - w, v2_mf1, width=w, color="#2563eb", label="v2 baseline")
    b2 = ax.bar(x, v3_mf1, width=w, color="#dc2626", label="v3 (neg + entity + crop)")
    b3 = ax.bar(x + w, neg_mf1, width=w, color="#059669", label="v3 ablation (neg-only)")
    for b, val in list(zip(b1, v2_mf1)) + list(zip(b2, v3_mf1)) + list(zip(b3, neg_mf1)):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(0.4167, color="#94a3b8", linestyle="--", linewidth=1, label="Always-NC (0.417)")
    ax.set_ylim(0.30, 0.68)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Macro-F1")
    ax.set_title("A. Taglish-245 Macro-F1")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel B: Taglish-245 Credible Recall
    ax = axes[1]
    r1 = ax.bar(x - w, v2_rc, width=w, color="#2563eb", label="v2 baseline")
    r2 = ax.bar(x, v3_rc, width=w, color="#dc2626", label="v3 (neg + entity + crop)")
    r3 = ax.bar(x + w, neg_rc, width=w, color="#059669", label="v3 ablation (neg-only)")
    for b, val in list(zip(r1, v2_rc)) + list(zip(r2, v3_rc)) + list(zip(r3, neg_rc)):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.1%}", ha="center", va="bottom", fontsize=6.8)
    ax.set_ylim(0.0, 0.70)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Credible Recall (Label 1)")
    ax.set_title("B. Taglish-245 Credible Recall")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Panel C: Negation Flips (/3)
    ax = axes[2]
    v2_flips = [v3_diag["v2_summary"][m]["negation_exact_flips_1_to_0"] / v3_diag["v2_summary"][m]["negation_total_cases"] for m in MODELS]
    v3_flips = [v3_diag["v3_summary"][m]["negation_exact_flips_1_to_0"] / v3_diag["v3_summary"][m]["negation_total_cases"] for m in MODELS]
    neg_flips = [v3_diag["ablation_summaries"]["ablation_v3_neg_only"][m]["negation_exact_flips_1_to_0"] / v3_diag["ablation_summaries"]["ablation_v3_neg_only"][m]["negation_total_cases"] for m in MODELS]
    f1 = ax.bar(x - w, v2_flips, width=w, color="#2563eb", label="v2 baseline")
    f2 = ax.bar(x, v3_flips, width=w, color="#dc2626", label="v3 (neg + entity + crop)")
    f3 = ax.bar(x + w, neg_flips, width=w, color="#059669", label="v3 ablation (neg-only)")
    for b, raw_k in list(zip(f1, [v3_diag["v2_summary"][m]["negation_exact_flips_1_to_0"] for m in MODELS])) + \
                   list(zip(f2, [v3_diag["v3_summary"][m]["negation_exact_flips_1_to_0"] for m in MODELS])) + \
                   list(zip(f3, [v3_diag["ablation_summaries"]["ablation_v3_neg_only"][m]["negation_exact_flips_1_to_0"] for m in MODELS])):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{raw_k}/3", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0.0, 1.22)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Negation Flip Rate (out of 3)")
    ax.set_title("C. Short-Assertion Negation Flips")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    fig.suptitle("Revision v3 Follow-Up Probe: Counterfactual Negation Fixes Flips While Cropping Collapses Credible Recall", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig7_v3_counterfactual_probe")


def main() -> None:
    cmp_data = load_json(RES_DIR / "comparison_v2.json")
    cal_rep = load_json(RES_DIR / "calibration_report.json")
    ext_cal_rep = load_json(RES_DIR / "external_calibration_report.json")
    ig_sum = load_json(RES_DIR / "ig_phrases" / "ig_phrase_summary.json")
    ent = load_json(RES_DIR / "entity_ig_breakdown.json")
    agree = load_json(RES_DIR / "cross_model_ig_agreement.json")
    diag = load_json(RES_DIR / "diagnostics_v2.json")
    v3_cmp = load_json(RES_V3_DIR / "comparison_v3_vs_v2.json")
    v3_diag = load_json(RES_V3_DIR / "diagnostics_v3_vs_v2.json")

    make_fig1_internal_vs_external(cmp_data)
    make_fig2_ablations()
    make_fig3_confusions(cmp_data)
    make_fig4_calibration(cal_rep, ext_cal_rep)
    make_fig5_ig_and_entities(ig_sum, ent, agree)
    make_fig6_diagnostics(diag)
    make_fig7_v3_probe(v3_cmp, v3_diag)

    readme = """# TsekTxt Paper Figures

Generated by `tsektxt-model-training/revision/make_v2_figures.py` from verified Colab and local outputs (`results/revision_v2_2026-12-07/` and `results/revision_v3_2026-12-08/`).

1. `fig1_internal_vs_external_v2.{png,pdf}` — Internal news test (`n=3,798`) & external Taglish benchmark (`n=245`) comparing fine-tuned transformers and TF-IDF (`trigram_128w`) with 95% bootstrap CIs.
2. `fig2_ablation_robustness_v2.{png,pdf}` — Robustness ablations: 3-seed stability (`seeds 42/43/44`), `max_length=256`, and `no_boilerplate`.
3. `fig3_confusion_matrices_taglish245_v2.{png,pdf}` — Taglish-245 confusion matrices across the three transformers and TF-IDF baseline.
4. `fig4_calibration_reliability_v2.{png,pdf}` — Internal news (`n=3,798`) vs. external Taglish-245 (`n=245`) reliability diagrams under frozen validation temperature scaling.
5. `fig5_ig_faithfulness_and_entities_v2.{png,pdf}` — Corpus-wide Phrase IG masking faithfulness, attribution share by entity category, and cross-model Top-3 agreement (`n=245`).
6. `fig6_diagnostics_v2.{png,pdf}` — Taglish-245 Macro-F1 across word-length bins and political-name swap probability spreads.
7. `fig7_v3_counterfactual_probe.{png,pdf}` — Revision v3 follow-up probe comparing `v2`, `v3 (neg+entity+crop)`, and `v3 ablation (neg-only)`.
"""
    (FIG_DIR / "README.md").write_text(readme, encoding="utf-8")
    (THESIS_FIG_DIR / "README.md").write_text(readme, encoding="utf-8")
    print("Generated 7 v2/v3 figures in", FIG_DIR, "and mirrored to", THESIS_FIG_DIR)


if __name__ == "__main__":
    main()
