"""Compare Revision v3 models and ablations directly against Revision v2.

    python src/evaluate_v3.py --external data/external/revision_v2_2026-12-07/taglish_test_v2.csv

Reads:
  - results/revision_v2_2026-12-07/{comparison_v2.json, diagnostics_v2.json, <model>/{test,external}_predictions.csv}
  - results/revision_v3_2026-12-08/<model>/{metrics,external_metrics_*,diagnostics_summary}.json
  - optional ablation subdirs under results/revision_v3_2026-12-08/ablation_v3_*

Writes:
  - results/revision_v3_2026-12-08/comparison_v3_vs_v2.json
  - results/revision_v3_2026-12-08/diagnostics_v3_vs_v2.json
  - results/revision_v3_2026-12-08/comparison_v3_vs_v2.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diagnostics_v2 import length_breakdown  # noqa: E402
from eval_metrics import metrics_from  # noqa: E402
from evaluate_v2 import mcnemar_holm, paired_bootstrap_ci  # noqa: E402
from text_cleaner import CLEANER_VERSION  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DEFAULT_V2_DIR = ROOT / "results" / "revision_v2_2026-12-07"
DEFAULT_V3_DIR = ROOT / "results" / "revision_v3_2026-12-08"
ABLATION_SUBDIRS = [
    "ablation_v3_neg_only",
    "ablation_v3_entity_only",
    "ablation_v3_short_crop",
    "ablation_v3_unweighted",
]


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _paired_v3_vs_v2_mcnemar(
    y_true: np.ndarray,
    v2_preds: dict[str, np.ndarray],
    v3_preds: dict[str, np.ndarray],
    models: list[str],
) -> list[dict]:
    rows = []
    for m in models:
        if m not in v2_preds or m not in v3_preds:
            continue
        c2 = v2_preds[m] == y_true
        c3 = v3_preds[m] == y_true
        n01 = int((~c2 & c3).sum())  # v3 only correct
        n10 = int((c2 & ~c3).sum())  # v2 only correct
        p = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        rows.append({
            "model": m,
            "v2_only_correct": n10,
            "v3_only_correct": n01,
            "net_correct_delta": n01 - n10,
            "p_raw": p,
        })
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_raw"])
    k = len(rows)
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev, rows[idx]["p_raw"] * (k - rank)))
        rows[idx]["p_holm"] = float(adj)
        prev = adj
    return rows


def _summarize_diag_model(d: dict) -> dict:
    neg = d.get("negation_sensitivity", [])
    names = d.get("political_name_sensitivity", [])
    fmt = d.get("formatting_stability", [])
    flips = sum(1 for x in neg if x.get("pred_affirmative") == 1 and x.get("pred_negated") == 0)
    pos_deltas = sum(1 for x in neg if float(x.get("delta_p_not_cred", 0.0)) > 0.10)
    max_spread = max((float(x.get("max_prob_spread", 0.0)) for x in names), default=0.0)
    any_name_flip = any(bool(x.get("any_label_flip")) for x in names)
    max_fmt_diff = max((float(x.get("cleaned_max_prob_diff", 0.0)) for x in fmt), default=0.0)
    return {
        "negation_exact_flips_1_to_0": flips,
        "negation_total_cases": len(neg),
        "negation_positive_delta_gt_0.10": pos_deltas,
        "negation_deltas": {x["case"]: round(float(x["delta_p_not_cred"]), 4) for x in neg},
        "political_name_max_spread": float(max_spread),
        "political_name_any_flip": any_name_flip,
        "formatting_cleaned_max_diff": float(max_fmt_diff),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    ap.add_argument("--v3-dir", type=Path, default=DEFAULT_V3_DIR)
    ap.add_argument("--external", type=Path, required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    models = list(cfg["models"])

    te = pd.read_csv(args.data_dir / "test.csv")
    exp = pd.read_csv(args.data_dir / "defended_test_exposure.csv")
    te = te.merge(exp, on="id", how="left")
    mho_mask = te["mutually_held_out"].astype(bool).values
    y_int = te["label"].astype(int).values

    ext = pd.read_csv(args.external)
    ext_y = ext["label"].astype(int).values
    tag_mask = ext["is_taglish"].astype(bool).values
    tag_df = ext[tag_mask].reset_index(drop=True)

    cmp_v2 = _load_json(args.v2_dir / "comparison_v2.json") or {}
    diag_v2 = _load_json(args.v2_dir / "diagnostics_v2.json") or {}

    v2_int_preds, v2_ext_preds = {}, {}
    v3_int_preds, v3_ext_preds = {}, {}
    v3_summary = {
        "cleaner_version": CLEANER_VERSION,
        "v3_models": {
            "internal_full": {},
            "internal_mutually_held_out": {},
            "external_full": {},
            "external_taglish": {},
            "external_non_taglish": {},
        },
        "v2_reference": cmp_v2.get("v2_models", {}),
        "deltas_v3_minus_v2": {
            "internal_full": {},
            "external_taglish": {},
        },
        "ablations": {},
    }

    diag_report = {
        "cleaner_version": CLEANER_VERSION,
        "v2_summary": {},
        "v3_models": {},
        "v3_summary": {},
        "ablation_summaries": {},
    }

    evaluated_models: list[str] = []
    for m in models:
        # Load v2 predictions if present
        p2_int_path = args.v2_dir / m / "test_predictions.csv"
        p2_ext_path = args.v2_dir / m / "external_predictions.csv"
        if p2_int_path.exists():
            v2_int_preds[m] = pd.read_csv(p2_int_path)["y_pred"].astype(int).values
        if p2_ext_path.exists():
            v2_ext_preds[m] = pd.read_csv(p2_ext_path)["y_pred"].astype(int).values

        # Load v3 predictions
        p3_int_path = args.v3_dir / m / "test_predictions.csv"
        p3_ext_path = args.v3_dir / m / "external_predictions.csv"
        if not p3_int_path.exists() or not p3_ext_path.exists():
            continue
        evaluated_models.append(m)
        p3_int = pd.read_csv(p3_int_path)
        p3_ext = pd.read_csv(p3_ext_path)
        y3_int = p3_int["y_pred"].astype(int).values
        y3_ext = p3_ext["y_pred"].astype(int).values
        v3_int_preds[m] = y3_int
        v3_ext_preds[m] = y3_ext

        m_int_full = metrics_from(y_int, y3_int, pos=0)
        m_int_mho = metrics_from(y_int[mho_mask], y3_int[mho_mask], pos=0)
        m_ext_full = metrics_from(ext_y, y3_ext, pos=0)
        m_ext_tag = metrics_from(ext_y[tag_mask], y3_ext[tag_mask], pos=0)
        m_ext_nontag = metrics_from(ext_y[~tag_mask], y3_ext[~tag_mask], pos=0)

        v3_summary["v3_models"]["internal_full"][m] = m_int_full
        v3_summary["v3_models"]["internal_mutually_held_out"][m] = m_int_mho
        v3_summary["v3_models"]["external_full"][m] = m_ext_full
        v3_summary["v3_models"]["external_taglish"][m] = m_ext_tag
        v3_summary["v3_models"]["external_non_taglish"][m] = m_ext_nontag

        v2_if = cmp_v2.get("v2_models", {}).get("internal_full", {}).get(m, {})
        v2_et = cmp_v2.get("v2_models", {}).get("external_taglish", {}).get(m, {})
        if v2_if:
            v3_summary["deltas_v3_minus_v2"]["internal_full"][m] = {
                k: round(float(m_int_full[k] - v2_if[k]), 4)
                for k in ("accuracy", "macro_f1", "recall_not_credible", "recall_credible", "f1_not_credible", "f1_credible")
            }
        if v2_et:
            v3_summary["deltas_v3_minus_v2"]["external_taglish"][m] = {
                k: round(float(m_ext_tag[k] - v2_et[k]), 4)
                for k in ("accuracy", "macro_f1", "recall_not_credible", "recall_credible", "f1_not_credible", "f1_credible")
            }

        # Diagnostics v3 vs v2
        d3 = _load_json(args.v3_dir / m / "diagnostics_summary.json") or {}
        d3_full = {
            "length_bins_internal_test": length_breakdown(te, y3_int),
            "length_bins_taglish_245": length_breakdown(tag_df, y3_ext[tag_mask]),
            **d3,
        }
        diag_report["v3_models"][m] = d3_full
        diag_report["v3_summary"][m] = _summarize_diag_model(d3_full)
        d2_m = diag_v2.get("models", {}).get(m)
        if d2_m:
            diag_report["v2_summary"][m] = _summarize_diag_model(d2_m)

    assert evaluated_models, f"No completed v3 model predictions found under {args.v3_dir}"

    # Bootstrap CIs & McNemar-Holm tests (within v3 and paired v3-vs-v2)
    v3_summary["stats"] = {
        "v3_internal_full_ci95": paired_bootstrap_ci(y_int, v3_int_preds),
        "v3_internal_full_mcnemar_holm": mcnemar_holm(y_int, v3_int_preds, evaluated_models),
        "v3_external_taglish_ci95": paired_bootstrap_ci(ext_y[tag_mask], {k: v[tag_mask] for k, v in v3_ext_preds.items()}),
        "v3_external_taglish_mcnemar_holm": mcnemar_holm(ext_y[tag_mask], {k: v[tag_mask] for k, v in v3_ext_preds.items()}, evaluated_models),
        "paired_v3_vs_v2_internal_full": _paired_v3_vs_v2_mcnemar(y_int, v2_int_preds, v3_int_preds, evaluated_models),
        "paired_v3_vs_v2_external_taglish": _paired_v3_vs_v2_mcnemar(
            ext_y[tag_mask],
            {k: v[tag_mask] for k, v in v2_ext_preds.items()},
            {k: v[tag_mask] for k, v in v3_ext_preds.items()},
            evaluated_models,
        ),
    }

    # Collect completed ablations
    for sub in ABLATION_SUBDIRS:
        sub_dir = args.v3_dir / sub
        if not sub_dir.exists():
            continue
        sub_out, sub_diag = {}, {}
        for m in models:
            mi = _load_json(sub_dir / m / "metrics.json")
            me = _load_json(sub_dir / m / "external_metrics_taglish245.json")
            ds = _load_json(sub_dir / m / "diagnostics_summary.json")
            if mi and me:
                sub_out[m] = {
                    "internal_acc": mi["accuracy"],
                    "internal_macro_f1": mi["macro_f1"],
                    "taglish245_acc": me["accuracy"],
                    "taglish245_macro_f1": me["macro_f1"],
                    "taglish245_recall_not_credible": me["recall_not_credible"],
                    "taglish245_recall_credible": me["recall_credible"],
                }
            if ds:
                sub_diag[m] = _summarize_diag_model(ds)
        if sub_out:
            v3_summary["ablations"][sub] = sub_out
        if sub_diag:
            diag_report["ablation_summaries"][sub] = sub_diag

    args.v3_dir.mkdir(parents=True, exist_ok=True)
    (args.v3_dir / "comparison_v3_vs_v2.json").write_text(json.dumps(v3_summary, indent=2), encoding="utf-8")
    (args.v3_dir / "diagnostics_v3_vs_v2.json").write_text(json.dumps(diag_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Readable Markdown summary
    md = [
        "# TsekTxt Revision v3 vs. Revision v2 Comparison",
        "",
        "## 1. Classification Performance (Internal n=3,798 & Taglish-245)",
        "",
        "| Variant | Model | Int Acc | Int Macro-F1 | Tag245 Acc | Tag245 Macro-F1 | R(not_cred) | R(cred) | Neg Flips | Max Name Spread |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in evaluated_models:
        v2i = v3_summary["v2_reference"].get("internal_full", {}).get(m, {})
        v2t = v3_summary["v2_reference"].get("external_taglish", {}).get(m, {})
        d2s = diag_report["v2_summary"].get(m, {})
        md.append(
            f"| v2 | {m} | {v2i.get('accuracy', 0):.4f} | {v2i.get('macro_f1', 0):.4f} | "
            f"{v2t.get('accuracy', 0):.4f} | {v2t.get('macro_f1', 0):.4f} | "
            f"{v2t.get('recall_not_credible', 0):.4f} | {v2t.get('recall_credible', 0):.4f} | "
            f"{d2s.get('negation_exact_flips_1_to_0', 0)}/{d2s.get('negation_total_cases', 3)} | "
            f"{d2s.get('political_name_max_spread', 0):.4f} |"
        )
        v3i = v3_summary["v3_models"]["internal_full"][m]
        v3t = v3_summary["v3_models"]["external_taglish"][m]
        d3s = diag_report["v3_summary"][m]
        md.append(
            f"| v3 | {m} | {v3i['accuracy']:.4f} | {v3i['macro_f1']:.4f} | "
            f"{v3t['accuracy']:.4f} | {v3t['macro_f1']:.4f} | "
            f"{v3t['recall_not_credible']:.4f} | {v3t['recall_credible']:.4f} | "
            f"{d3s['negation_exact_flips_1_to_0']}/{d3s['negation_total_cases']} | "
            f"{d3s['political_name_max_spread']:.4f} |"
        )

    if v3_summary["ablations"]:
        md.extend([
            "",
            "## 2. Revision v3 Ablations",
            "",
            "| Ablation | Model | Int Acc | Int Macro-F1 | Tag245 Acc | Tag245 Macro-F1 | R(cred) | Neg Flips | Max Name Spread |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sub, mdict in v3_summary["ablations"].items():
            for m, vals in mdict.items():
                ds = diag_report["ablation_summaries"].get(sub, {}).get(m, {})
                md.append(
                    f"| {sub} | {m} | {vals['internal_acc']:.4f} | {vals['internal_macro_f1']:.4f} | "
                    f"{vals['taglish245_acc']:.4f} | {vals['taglish245_macro_f1']:.4f} | "
                    f"{vals['taglish245_recall_credible']:.4f} | "
                    f"{ds.get('negation_exact_flips_1_to_0', 0)}/{ds.get('negation_total_cases', 3)} | "
                    f"{ds.get('political_name_max_spread', 0):.4f} |"
                )

    (args.v3_dir / "comparison_v3_vs_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.v3_dir / 'comparison_v3_vs_v2.json'} and diagnostics_v3_vs_v2.json")


if __name__ == "__main__":
    main()
