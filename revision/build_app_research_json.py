"""Update tsektxt-app/frontend/data/defense_results.json from verified Revision v2 outputs.

Preserves cohort-level cue_associations from the frozen 245-post Taglish workbook,
replaces all model benchmark metrics with Revision v2 (seed=42, TF-IDF, majority),
removes stale pre-defense model masking/error_groups, and adds verified Phrase IG
faithfulness, entity-attribution share, 3-seed/ablation summaries, and calibration metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

TRAIN_ROOT = Path(__file__).resolve().parents[1]
APP_DATA = TRAIN_ROOT.parent / "tsektxt-app" / "frontend" / "data" / "defense_results.json"
RES_DIR = TRAIN_ROOT / "results" / "revision_v2_2026-12-07"
RES_V3_DIR = TRAIN_ROOT / "results" / "revision_v3_2026-12-08"

MODELS = ["roberta-tagalog", "mbert", "xlmr"]


def _load(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_entry(
    block: dict,
    pred_csv: Path | None = None,
    cohort_filter: str | None = None,
    use_calibrated: bool = False,
) -> dict:
    r_nc = float(block["recall_not_credible"])
    r_c = float(block["recall_credible"])
    out = {
        "accuracy": float(block["accuracy"]),
        "balanced_accuracy": float(0.5 * (r_nc + r_c)),
        "weighted_f1": float(block["weighted_f1"]),
        "macro_f1": float(block["macro_f1"]),
        "not_credible_recall": r_nc,
        "credible_recall": r_c,
        "confusion_0_1": block["confusion_matrix_[[tp,fn],[fp,tn]]_not_credible_first"],
    }
    if pred_csv and pred_csv.exists():
        df = pd.read_csv(pred_csv)
        if cohort_filter in ("taglish", "non_taglish") and "is_taglish" not in df.columns:
            ext_meta = pd.read_csv(TRAIN_ROOT / "data" / "external" / "revision_v2_2026-12-07" / "taglish_test_v2.csv")[["id", "is_taglish"]]
            df = df.merge(ext_meta, on="id", how="left")
        if cohort_filter == "taglish":
            df = df[df["is_taglish"] == True]  # noqa: E712
        elif cohort_filter == "non_taglish":
            df = df[df["is_taglish"] == False]  # noqa: E712
        y_true = df["y_true"].astype(int).to_numpy()
        y_pred = df["y_pred"].astype(int).to_numpy()
        y_nc = (y_true == 0).astype(int)
        if use_calibrated and "prob_credible_calibrated" in df.columns:
            p_nc = 1.0 - df["prob_credible_calibrated"].astype(float).to_numpy()
        else:
            p_nc = df["prob_not_credible"].astype(float).to_numpy()
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        if len(np.unique(y_nc)) == 2:
            out["roc_auc_not_credible"] = float(roc_auc_score(y_nc, p_nc))
            out["average_precision_not_credible"] = float(average_precision_score(y_nc, p_nc))
    return out


def _always_not_credible(n_nc: int, n_c: int) -> dict:
    n = n_nc + n_c
    acc = n_nc / n
    f1_nc = (2 * n_nc) / (2 * n_nc + n_c) if (2 * n_nc + n_c) else 0.0
    macro_f1 = 0.5 * f1_nc
    weighted_f1 = (n_nc / n) * f1_nc
    return {
        "accuracy": float(acc),
        "balanced_accuracy": 0.5,
        "weighted_f1": float(weighted_f1),
        "macro_f1": float(macro_f1),
        "mcc": 0.0,
        "not_credible_recall": 1.0,
        "credible_recall": 0.0,
        "roc_auc_not_credible": 0.5,
        "average_precision_not_credible": float(acc),
        "confusion_0_1": [[n_nc, 0], [n_c, 0]],
    }


def _cohort_table(cmp_block: dict, n_nc: int, n_c: int, pred_name: str | None, cohort_filter: str | None, tfidf_block: dict | None = None, tfidf_csv: Path | None = None) -> dict:
    tbl = {
        "always-not-credible": _always_not_credible(n_nc, n_c),
    }
    for m in MODELS:
        pcsv = (RES_DIR / m / pred_name) if pred_name else None
        tbl[m] = _build_entry(cmp_block[m], pcsv, cohort_filter, use_calibrated=(pred_name == "test_predictions.csv"))
    if tfidf_block:
        tbl["tfidf"] = _build_entry(tfidf_block, tfidf_csv, cohort_filter, use_calibrated=False)
    return tbl


def main() -> None:
    old = _load(APP_DATA) if APP_DATA.exists() else {}
    cmp_data = _load(RES_DIR / "comparison_v2.json")
    s7 = _load(RES_DIR / "stage7_summary.json")
    ig_sum = _load(RES_DIR / "ig_phrases" / "ig_phrase_summary.json")
    ent = _load(RES_DIR / "entity_ig_breakdown.json")
    cal_rep = _load(RES_DIR / "calibration_report.json")
    ext_cal_rep = _load(RES_DIR / "external_calibration_report.json")
    cal = _load(RES_DIR / "calibration.json")
    v3_cmp = _load(RES_V3_DIR / "comparison_v3_vs_v2.json")
    v3_diag = _load(RES_V3_DIR / "diagnostics_v3_vs_v2.json")
    v2_diag = _load(RES_DIR / "diagnostics_v2.json")
    agree = _load(RES_DIR / "cross_model_ig_agreement.json")

    v2 = cmp_data["v2_models"]
    tf = cmp_data["baseline_tfidf"]

    taglish_metrics = _cohort_table(
        v2["external_taglish"], 175, 70, "external_predictions.csv", "taglish",
        tf["external_taglish"], RES_DIR / "baseline-tfidf" / "external_predictions.csv",
    )
    full_metrics = _cohort_table(
        v2["external_full"], 206, 94, "external_predictions.csv", None,
        tf["external_full"], RES_DIR / "baseline-tfidf" / "external_predictions.csv",
    )
    nontag_metrics = _cohort_table(
        v2["external_non_taglish"], 31, 24, "external_predictions.csv", "non_taglish",
    )
    internal_metrics = _cohort_table(
        v2["internal_full"], 1356, 2442, "test_predictions.csv", None,
        tf["internal_full"], RES_DIR / "baseline-tfidf" / "test_predictions.csv",
    )

    # Build verified Revision v2 summary sections
    ablations = []
    for m in MODELS:
        l2 = _load(RES_DIR / "ablation_len256" / m / "external_metrics_taglish245.json")
        l2_i = _load(RES_DIR / "ablation_len256" / m / "metrics.json")
        nb = _load(RES_DIR / "ablation_no_boilerplate" / m / "external_metrics_taglish245.json")
        nb_i = _load(RES_DIR / "ablation_no_boilerplate" / m / "metrics.json")
        ss = s7["seed_summary"][m]
        ablations.append({
            "model": m,
            "internal_acc_3seed": ss["internal_acc_summary"],
            "taglish_macro_f1_3seed": ss["taglish245_macro_f1_summary"],
            "len256_internal_acc": round(float(l2_i["accuracy"]), 4),
            "len256_taglish_macro_f1": round(float(l2["macro_f1"]), 4),
            "no_boilerplate_internal_acc": round(float(nb_i["accuracy"]), 4),
            "no_boilerplate_taglish_macro_f1": round(float(nb["macro_f1"]), 4),
        })

    phrase_ig_v2 = []
    for m in MODELS:
        md = ig_sum["models"][m]
        mf = md["masking_faithfulness"]
        ea = ent[m]["attribution_share_by_category"]
        cr = cal_rep[m]
        ecr = ext_cal_rep["cohorts"]["taglish_245"][m]
        phrase_ig_v2.append({
            "model": m,
            "faithfulness_top_gt_control": round(float(mf["share_top_gt_control"]), 4),
            "mean_faithfulness_margin": round(float(mf["mean_margin_top_minus_control"]), 4),
            "fixed_bigram_top_gt_control": round(float(mf["fixed_bigram_share_top_gt_control"]), 4),
            "wording_only_share": round(float(md["share_mainly_wording_or_formatting"]), 4),
            "non_entity_claim_share": round(float(ea["non_entity_claim_or_cue"]), 4),
            "person_share": round(float(ea["person"]), 4),
            "institution_outlet_share": round(float(ea["institution"] + ea["outlet_or_platform"]), 4),
            "cal_temp": round(float(cal["temperatures"][m]), 4),
            "ece_before": round(float(cr["before"]["ece_15_bins"]), 4),
            "ece_after": round(float(cr["after"]["ece_15_bins"]), 4),
            "taglish_ece_before": round(float(ecr["before"]["ece_15_bins"]), 4),
            "taglish_ece_after": round(float(ecr["after"]["ece_15_bins"]), 4),
            "taglish_nll_after": round(float(ecr["after"]["nll"]), 4),
            "taglish_errors_ge90_after": int(ecr["after"]["errors_conf_at_least_0.90"]),
        })

    def _taglish_roc_auc(pred_csv: Path) -> float | None:
        if not pred_csv.exists():
            return None
        df = pd.read_csv(pred_csv)
        if "is_taglish" in df.columns:
            df = df[df["is_taglish"] == True]  # noqa: E712
        y_nc = (df["y_true"].astype(int).to_numpy() == 0).astype(int)
        p_nc = df["prob_not_credible"].astype(float).to_numpy()
        return round(float(roc_auc_score(y_nc, p_nc)), 4)

    v3_probe = []
    variants = [
        ("v2", "v2 (baseline)", v3_cmp["v2_reference"], v3_diag["v2_summary"], RES_DIR),
        ("v3_primary", "v3 (neg + entity + crop)", v3_cmp["v3_models"], v3_diag["v3_summary"], RES_V3_DIR),
        ("v3_neg_only", "v3 ablation (neg-only)", v3_cmp["ablations"]["ablation_v3_neg_only"], v3_diag["ablation_summaries"]["ablation_v3_neg_only"], RES_V3_DIR / "ablation_v3_neg_only"),
    ]
    for var_key, var_label, cmp_blk, diag_blk, pred_base in variants:
        for m in MODELS:
            if "internal_full" in cmp_blk:
                i_acc = float(cmp_blk["internal_full"][m]["accuracy"])
                t_blk = cmp_blk["external_taglish"][m]
                t_acc = float(t_blk["accuracy"])
                t_mf1 = float(t_blk["macro_f1"])
                t_rcred = float(t_blk["recall_credible"])
            else:
                ab = cmp_blk[m]
                i_acc = float(ab["internal_acc"])
                t_acc = float(ab["taglish245_acc"])
                t_mf1 = float(ab["taglish245_macro_f1"])
                t_rcred = float(ab["taglish245_recall_credible"])
            d_blk = diag_blk[m]
            v3_probe.append({
                "variant": var_key,
                "variant_label": var_label,
                "model": m,
                "internal_acc": round(i_acc, 4),
                "taglish_acc": round(t_acc, 4),
                "taglish_macro_f1": round(t_mf1, 4),
                "taglish_credible_recall": round(t_rcred, 4),
                "taglish_roc_auc": _taglish_roc_auc(pred_base / m / "external_predictions.csv"),
                "negation_flips": int(d_blk["negation_exact_flips_1_to_0"]),
                "negation_total": int(d_blk["negation_total_cases"]),
                "max_name_spread": round(float(d_blk["political_name_max_spread"]), 4),
            })

    diagnostics_v2 = []
    for m in MODELS:
        dm = v2_diag["models"][m]
        neg_cases = dm["negation_sensitivity"]
        neg_flips = sum(1 for c in neg_cases if c.get("pred_affirmative") == 1 and c.get("pred_negated") == 0)
        fmt_max = max(float(c.get("cleaned_max_prob_diff", 0.0)) for c in dm["formatting_stability"])
        pns = dm["political_name_sensitivity"]
        diagnostics_v2.append({
            "model": m,
            "formatting_max_shift": round(fmt_max, 4),
            "negation_flips": neg_flips,
            "negation_total": len(neg_cases),
            "name_spread_t0": round(float(pns[0]["max_prob_spread"]), 4),
            "name_spread_t1": round(float(pns[1]["max_prob_spread"]), 4),
            "under20w_mf1": round(float(dm["length_bins_taglish_245"]["under_20"]["macro_f1"]), 4),
            "over100w_mf1": round(float(dm["length_bins_taglish_245"]["100_plus"]["macro_f1"]), 4),
        })

    ig_agreement = [
        {
            "pair": pair_key,
            "all_posts_jaccard": round(float(val["mean_top3_signed_jaccard"]), 4),
            "agree_jaccard": round(float(val["mean_signed_jaccard_when_label_agree"]), 4),
            "agree_n": int(val["n_label_agree"]),
            "disagree_jaccard": round(float(val["mean_signed_jaccard_when_label_disagree"]), 4),
            "disagree_n": int(val["n_label_disagree"]),
        }
        for pair_key, val in agree["pairwise_top3_phrase_agreement"].items()
    ]

    out = {
        "schema_version": 1,
        "revision_version": "v2.0.0-rev2026-12-07",
        "cohort": {"n": 245, "credible": 70, "not_credible": 175},
        "metrics": taglish_metrics,
        "cohorts": {
            "researcher_final": {"n": 300, "credible": 94, "not_credible": 206, "metrics": full_metrics},
            "taglish": {"n": 245, "credible": 70, "not_credible": 175, "metrics": taglish_metrics},
            "non_taglish": {"n": 55, "credible": 24, "not_credible": 31, "metrics": nontag_metrics},
            "internal_news": {"n": 3798, "credible": 2442, "not_credible": 1356, "metrics": internal_metrics},
        },
        "cue_associations": old.get("cue_associations", []),
        "cue_method": old.get("cue_method"),
        "cue_associations_evidence_url": old.get("cue_associations_evidence_url", []),
        "ablations_v2": ablations,
        "phrase_ig_v2": phrase_ig_v2,
        "diagnostics_v2": diagnostics_v2,
        "ig_agreement": ig_agreement,
        "v3_probe": v3_probe,
        "sources": [
            "Frozen leakage-free primary corpus v2 (25,339 articles; 17,739 / 3,802 / 3,798)",
            "Frozen researcher-adjudicated supplementary workbook (300 records; 245 Taglish; test-only)",
            "TsekTxt Revision v2 checkpoints (seeds 42/43/44, len=256, no_boilerplate), external calibration audit, & TF-IDF trigram_128w",
            "TsekTxt Revision v3 counterfactual negation & short-window cropping probe (comparison_v3_vs_v2.json)",
        ],
    }
    APP_DATA.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Wrote Revision v2 research bundle to", APP_DATA)


if __name__ == "__main__":
    main()
