"""Generate Stage 7 thesis tables, sensitivity summaries, and qualitative Taglish case gallery.

Reads verified outputs from results/revision_v2_2026-12-07/ (including any completed ablations)
and writes:
  - e:/repos/tsektxt-model-training/results/revision_v2_2026-12-07/stage7_summary.json
  - e:/repos/tsektxt-thesis/revision/generated_v2_tables.md
  - e:/repos/tsektxt-thesis/revision/QUALITATIVE_TAGLISH_GALLERY.md

Safe to re-run after results_cell7_remaining.zip arrives to auto-fill 3-seed mean +- SD and no_boilerplate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = TRAIN_ROOT.parent / "tsektxt-thesis"
RES_DIR = TRAIN_ROOT / "results" / "revision_v2_2026-12-07"
EXT_CSV = TRAIN_ROOT / "data" / "external" / "revision_v2_2026-12-07" / "taglish_test_v2.csv"
MODELS = ["roberta-tagalog", "mbert", "xlmr"]


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "PENDING"
    return f"{v:.{digits}f}"


def _mean_sd(vals: list[float]) -> str:
    if not vals:
        return "PENDING"
    if len(vals) == 1:
        return f"{vals[0]:.4f} (n=1)"
    return f"{float(np.mean(vals)):.4f} ± {float(np.std(vals, ddof=1)):.4f} (n={len(vals)})"


def main() -> None:
    cmp_data = _load_json(RES_DIR / "comparison_v2.json") or {}
    diag = _load_json(RES_DIR / "diagnostics_v2.json") or {}
    ig_sum = _load_json(RES_DIR / "ig_phrases" / "ig_phrase_summary.json") or {}
    agree = _load_json(RES_DIR / "cross_model_ig_agreement.json") or {}
    ent = _load_json(RES_DIR / "entity_ig_breakdown.json") or {}
    cal = _load_json(RES_DIR / "calibration.json") or {}
    cal_rep = _load_json(RES_DIR / "calibration_report.json") or {}
    ext_cal = _load_json(RES_DIR / "external_calibration_report.json") or {}

    # Seed & ablation collection
    seed_rows: dict[str, dict[int, dict]] = {m: {} for m in MODELS}
    for m in MODELS:
        mi = _load_json(RES_DIR / m / "metrics.json")
        me = _load_json(RES_DIR / m / "external_metrics_taglish245.json")
        if mi and me:
            seed_rows[m][42] = {"internal": mi, "taglish245": me}
        for s in (43, 44):
            si = _load_json(RES_DIR / f"ablation_seed{s}" / m / "metrics.json")
            se = _load_json(RES_DIR / f"ablation_seed{s}" / m / "external_metrics_taglish245.json")
            if si and se:
                seed_rows[m][s] = {"internal": si, "taglish245": se}

    len256_rows = {}
    nobp_rows = {}
    for m in MODELS:
        l_i = _load_json(RES_DIR / "ablation_len256" / m / "metrics.json")
        l_e = _load_json(RES_DIR / "ablation_len256" / m / "external_metrics_taglish245.json")
        if l_i and l_e:
            len256_rows[m] = {"internal": l_i, "taglish245": l_e}
        b_i = _load_json(RES_DIR / "ablation_no_boilerplate" / m / "metrics.json")
        b_e = _load_json(RES_DIR / "ablation_no_boilerplate" / m / "external_metrics_taglish245.json")
        if b_i and b_e:
            nobp_rows[m] = {"internal": b_i, "taglish245": b_e}

    seed_summary = {}
    for m in MODELS:
        int_accs = [v["internal"]["accuracy"] for v in seed_rows[m].values()]
        int_f1s = [v["internal"]["macro_f1"] for v in seed_rows[m].values()]
        ext_accs = [v["taglish245"]["accuracy"] for v in seed_rows[m].values()]
        ext_f1s = [v["taglish245"]["macro_f1"] for v in seed_rows[m].values()]
        seed_summary[m] = {
            "seeds_completed": sorted(seed_rows[m].keys()),
            "internal_acc_summary": _mean_sd(int_accs),
            "internal_macro_f1_summary": _mean_sd(int_f1s),
            "taglish245_acc_summary": _mean_sd(ext_accs),
            "taglish245_macro_f1_summary": _mean_sd(ext_f1s),
        }

    # Build Markdown Tables for Chapter IV / V
    lines: list[str] = [
        "# TsekTxt Revision v2 — Generated Thesis Tables",
        "",
        "Auto-generated from verified Colab & baseline outputs under `tsektxt-model-training/results/revision_v2_2026-12-07/`.",
        "",
        "## 1. Internal Test Performance (Full n=3,798 & Mutually Held-Out n=729)",
        "",
        "| Variant | Model | Internal Acc | Internal Macro-F1 | F1(not_cred) | F1(cred) | MHO Acc (n=729) | MHO Macro-F1 | Cal Temp (T) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        dv = cmp_data.get("defended_checkpoints", {}).get("internal_full", {}).get(m, {})
        dm = cmp_data.get("defended_checkpoints", {}).get("internal_mutually_held_out", {}).get(m, {})
        lines.append(
            f"| Defended (HF) | {m} | {_fmt(dv.get('accuracy'))} | {_fmt(dv.get('macro_f1'))} | "
            f"{_fmt(dv.get('f1_not_credible'))} | {_fmt(dv.get('f1_credible'))} | {_fmt(dm.get('accuracy'))} | {_fmt(dm.get('macro_f1'))} | — |"
        )
    bt = cmp_data.get("baseline_tfidf", {}).get("internal_full", {})
    if bt:
        lines.append(
            f"| Baseline (TF-IDF) | trigram_128w | {_fmt(bt.get('accuracy'))} | {_fmt(bt.get('macro_f1'))} | "
            f"{_fmt(bt.get('f1_not_credible'))} | {_fmt(bt.get('f1_credible'))} | — | — | — |"
        )
    for m in MODELS:
        vv = cmp_data.get("v2_models", {}).get("internal_full", {}).get(m, {})
        vm = cmp_data.get("v2_models", {}).get("internal_mutually_held_out", {}).get(m, {})
        tval = cal.get("temperatures", {}).get(m)
        lines.append(
            f"| Revised v2 (len=128) | {m} | {_fmt(vv.get('accuracy'))} | {_fmt(vv.get('macro_f1'))} | "
            f"{_fmt(vv.get('f1_not_credible'))} | {_fmt(vv.get('f1_credible'))} | {_fmt(vm.get('accuracy'))} | {_fmt(vm.get('macro_f1'))} | {_fmt(tval)} |"
        )
    for m in MODELS:
        l2 = len256_rows.get(m, {}).get("internal", {})
        if l2:
            lines.append(
                f"| Ablation (len=256) | {m} | {_fmt(l2.get('accuracy'))} | {_fmt(l2.get('macro_f1'))} | "
                f"{_fmt(l2.get('f1_not_credible'))} | {_fmt(l2.get('f1_credible'))} | — | — | {_fmt(l2.get('fitted_temperature'))} |"
            )

    lines.extend([
        "",
        "## 2. External Supplementary Benchmark (Full n=300, Taglish n=245, Non-Taglish n=55)",
        "",
        "| Variant | Model | Taglish Acc (n=245) | Taglish Macro-F1 | R(not_cred) | R(cred) | Full-300 Acc | Full-300 Macro-F1 | Non-Taglish-55 Macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in MODELS:
        dt = cmp_data.get("defended_checkpoints", {}).get("external_taglish", {}).get(m, {})
        df = cmp_data.get("defended_checkpoints", {}).get("external_full", {}).get(m, {})
        dn = cmp_data.get("defended_checkpoints", {}).get("external_non_taglish", {}).get(m, {})
        lines.append(
            f"| Defended (cleaned) | {m} | {_fmt(dt.get('accuracy'))} | {_fmt(dt.get('macro_f1'))} | "
            f"{_fmt(dt.get('recall_not_credible'))} | {_fmt(dt.get('recall_credible'))} | {_fmt(df.get('accuracy'))} | {_fmt(df.get('macro_f1'))} | {_fmt(dn.get('macro_f1'))} |"
        )
    be = cmp_data.get("baseline_tfidf", {}).get("external_taglish", {})
    bf = cmp_data.get("baseline_tfidf", {}).get("external_full", {})
    if be:
        lines.append(
            f"| Baseline (TF-IDF) | trigram_128w | {_fmt(be.get('accuracy'))} | {_fmt(be.get('macro_f1'))} | "
            f"{_fmt(be.get('recall_not_credible'))} | {_fmt(be.get('recall_credible'))} | {_fmt(bf.get('accuracy'))} | {_fmt(bf.get('macro_f1'))} | — |"
        )
    for m in MODELS:
        vt = cmp_data.get("v2_models", {}).get("external_taglish", {}).get(m, {})
        vf = cmp_data.get("v2_models", {}).get("external_full", {}).get(m, {})
        vn = cmp_data.get("v2_models", {}).get("external_non_taglish", {}).get(m, {})
        lines.append(
            f"| Revised v2 (len=128) | {m} | {_fmt(vt.get('accuracy'))} | {_fmt(vt.get('macro_f1'))} | "
            f"{_fmt(vt.get('recall_not_credible'))} | {_fmt(vt.get('recall_credible'))} | {_fmt(vf.get('accuracy'))} | {_fmt(vf.get('macro_f1'))} | {_fmt(vn.get('macro_f1'))} |"
        )

    lines.extend([
        "",
        "## 3. Section B Robustness Ablations (Multi-Seed Stability & Boilerplate Stripping)",
        "",
        "| Model | Completed Seeds | Internal Acc (mean ± SD) | Taglish-245 Macro-F1 (mean ± SD) | No-Boilerplate Int Acc | No-Boilerplate Taglish-245 Macro-F1 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for m in MODELS:
        ss = seed_summary[m]
        bi = nobp_rows.get(m, {}).get("internal", {})
        be_nb = nobp_rows.get(m, {}).get("taglish245", {})
        lines.append(
            f"| {m} | {ss['seeds_completed']} | {ss['internal_acc_summary']} | {ss['taglish245_macro_f1_summary']} | "
            f"{_fmt(bi.get('accuracy'))} | {_fmt(be_nb.get('macro_f1'))} |"
        )

    lines.extend([
        "",
        "## 4. Phrase Integrated Gradients, Faithfulness, Cross-Model Agreement & Entity Share (Taglish n=245)",
        "",
        "| Model | Phrase Faithfulness (Top > Control) | Mean Faithfulness Margin | Fixed-2-Word > Control | Wording/Formatting Only Share | Non-Entity Claim Attribution Share | Person Share | Institution Share | Outlet Share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in MODELS:
        md = ig_sum.get("models", {}).get(m, {})
        mf = md.get("masking_faithfulness", {})
        ea = ent.get(m, {}).get("attribution_share_by_category", {})
        lines.append(
            f"| {m} | {_fmt(mf.get('share_top_gt_control'))} | {_fmt(mf.get('mean_margin_top_minus_control'))} | "
            f"{_fmt(mf.get('fixed_bigram_share_top_gt_control'))} | {_fmt(md.get('share_mainly_wording_or_formatting'))} | "
            f"{_fmt(ea.get('non_entity_claim_or_cue'))} | {_fmt(ea.get('person'))} | {_fmt(ea.get('institution'))} | {_fmt(ea.get('outlet_or_platform'))} |"
        )

    lines.extend([
        "",
        "## 5. Calibration Summary (Test ECE/NLL/Brier Before -> After Validation Temperature Scaling)",
        "",
        "| Model | Fitted T | ECE-15 Before | ECE-15 After | NLL Before | NLL After | Brier After |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for m in MODELS:
        cr = cal_rep.get(m, {})
        bef, aft = cr.get("before", {}), cr.get("after", {})
        lines.append(
            f"| {m} | {_fmt(cal.get('temperatures', {}).get(m))} | {_fmt(bef.get('ece_15_bins'))} | {_fmt(aft.get('ece_15_bins'))} | "
            f"{_fmt(bef.get('nll'))} | {_fmt(aft.get('nll'))} | {_fmt(aft.get('brier_p_credible'))} |"
        )

    ext_tag_cal = ext_cal.get("cohorts", {}).get("taglish_245", {})
    if ext_tag_cal:
        lines.extend([
            "",
            "## 6. External Taglish-245 Calibration Under Frozen Internal Temperatures",
            "",
            "| Model | Frozen T | Taglish ECE Before | Taglish ECE After | Taglish NLL Before | Taglish NLL After | Err >=0.90 (After) | Err >=0.99 (After) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m in MODELS:
            ec = ext_tag_cal.get(m, {})
            eb, ea = ec.get("before", {}), ec.get("after", {})
            lines.append(
                f"| {m} | {_fmt(ec.get('T'))} | {_fmt(eb.get('ece_15_bins'))} | {_fmt(ea.get('ece_15_bins'))} | "
                f"{_fmt(eb.get('nll'))} | {_fmt(ea.get('nll'))} | {ea.get('errors_conf_at_least_0.90', '—')} | {ea.get('errors_conf_at_least_0.99', '—')} |"
            )

    tables_md = "\n".join(lines) + "\n"
    tables_out = THESIS_ROOT / "revision" / "generated_v2_tables.md"
    tables_out.write_text(tables_md, encoding="utf-8")

    # Build Qualitative Taglish Case Gallery from IG outputs + taglish_test_v2.csv
    ext_df = pd.read_csv(EXT_CSV)
    ext_map = {str(r["id"]): r for _, r in ext_df.iterrows()}
    per_model_ig = {}
    for m in MODELS:
        recs = _load_json(RES_DIR / "ig_phrases" / f"ig_phrases_{m}.json") or []
        per_model_ig[m] = {str(r["id"]): r for r in recs}

    gal_lines = [
        "# Qualitative Taglish Case Gallery (Revision v2 — n=245 Taglish Cohort)",
        "",
        "Representative cases sampled deterministically by `src/analyze_v2_results.py` across the four pre-specified qualitative buckets.",
        "",
    ]
    buckets = [
        ("all_agree_correct", "Bucket 1: All Three Models Agree & Predict Correctly"),
        ("credible_false_positives", "Bucket 2: Credible False Positives (True=Credible, All 3 Predicted Not Credible)"),
        ("model_disagreement", "Bucket 3: Cross-Model Disagreement Cases"),
        ("wording_sensitive", "Bucket 4: Wording/Function-Word Sensitive Cases (>50% Attribution Excluded)"),
    ]
    for key, title in buckets:
        gal_lines.extend([f"## {title}", ""])
        for pid in agree.get("sample_gallery_ids", {}).get(key, []):
            row = ext_map.get(str(pid), {})
            txt = str(row.get("text", ""))
            y_true = int(row.get("label", -1)) if row.get("label") is not None else -1
            gal_lines.append(f"### Post `{pid}` (y_true={y_true}: {'credible' if y_true == 1 else 'not_credible'})")
            gal_lines.append("")
            gal_lines.append(f"> {txt}")
            gal_lines.append("")
            for m in MODELS:
                rec = per_model_ig.get(m, {}).get(str(pid), {})
                top_nc = ", ".join(f"`{p['phrase']}` ({p['signed_attr']:+.3f})" for p in rec.get("toward_not_credible", [])[:3]) or "none"
                top_cr = ", ".join(f"`{p['phrase']}` ({p['signed_attr']:+.3f})" for p in rec.get("toward_credible", [])[:3]) or "none"
                gal_lines.append(
                    f"- **{m}**: pred=`{rec.get('pred_name')}` (p_not_cred={rec.get('prob_not_credible', 0.0):.3f}) | "
                    f"top toward not_credible: {top_nc} | top toward credible: {top_cr} | "
                    f"wording_only={rec.get('mainly_sensitive_to_wording_or_formatting')}"
                )
            gal_lines.append("")

    gal_out = THESIS_ROOT / "revision" / "QUALITATIVE_TAGLISH_GALLERY.md"
    gal_out.write_text("\n".join(gal_lines), encoding="utf-8")

    summary_json = {
        "seed_summary": seed_summary,
        "len256_completed": list(len256_rows.keys()),
        "no_boilerplate_completed": list(nobp_rows.keys()),
        "tables_markdown": str(tables_out),
        "gallery_markdown": str(gal_out),
    }
    (RES_DIR / "stage7_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
