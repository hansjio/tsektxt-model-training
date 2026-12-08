"""Compute post-by-post cross-model IG phrase agreement and ablation summaries."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from entity_mentions import extract_mentions, tag_phrase_entity_types  # noqa: E402

MODELS = ["roberta-tagalog", "mbert", "xlmr"]


def _top_norm_phrases(rec: dict, k: int = 3) -> set[str]:
    ranked = sorted(rec.get("phrases", []), key=lambda p: -abs(p["signed_attr"]))[:k]
    return {p["phrase"].strip().lower() for p in ranked if p.get("phrase")}


def _top_dir_phrases(rec: dict, k: int = 3) -> set[str]:
    # Include sign so matching phrase must push in the same direction
    ranked = sorted(rec.get("phrases", []), key=lambda p: -abs(p["signed_attr"]))[:k]
    return {f"{p['direction']}:{p['phrase'].strip().lower()}" for p in ranked if p.get("phrase")}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def compute_cross_model_ig_agreement(ig_dir: Path) -> dict:
    per_model = {}
    for m in MODELS:
        p = ig_dir / f"ig_phrases_{m}.json"
        if not p.exists():
            return {"status": "missing_ig_files"}
        per_model[m] = {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}

    common_ids = sorted(set.intersection(*(set(v) for v in per_model.values())))
    pair_stats = {}
    for a, b in combinations(MODELS, 2):
        jac_all, jac_dir, jac_agree_label, jac_disagree_label = [], [], [], []
        for pid in common_ids:
            ra, rb = per_model[a][pid], per_model[b][pid]
            ja = _jaccard(_top_norm_phrases(ra, 3), _top_norm_phrases(rb, 3))
            jd = _jaccard(_top_dir_phrases(ra, 3), _top_dir_phrases(rb, 3))
            jac_all.append(ja)
            jac_dir.append(jd)
            if ra["pred_label"] == rb["pred_label"]:
                jac_agree_label.append(jd)
            else:
                jac_disagree_label.append(jd)
        pair_stats[f"{a}__vs__{b}"] = {
            "n_posts": len(common_ids),
            "mean_top3_phrase_jaccard": float(np.mean(jac_all)) if jac_all else None,
            "mean_top3_signed_jaccard": float(np.mean(jac_dir)) if jac_dir else None,
            "n_label_agree": len(jac_agree_label),
            "mean_signed_jaccard_when_label_agree": float(np.mean(jac_agree_label)) if jac_agree_label else None,
            "n_label_disagree": len(jac_disagree_label),
            "mean_signed_jaccard_when_label_disagree": float(np.mean(jac_disagree_label)) if jac_disagree_label else None,
        }

    # Three-way label agreement & case candidates for qualitative gallery
    all_agree_correct = []
    credible_fp_gallery = []
    disagree_gallery = []
    wording_sensitive_gallery = []
    for pid in common_ids:
        preds = [per_model[m][pid]["pred_label"] for m in MODELS]
        y_true = per_model[MODELS[0]][pid]["y_true"]
        if len(set(preds)) == 1:
            if preds[0] == y_true:
                all_agree_correct.append(pid)
            elif y_true == 1 and preds[0] == 0:
                credible_fp_gallery.append(pid)
        else:
            disagree_gallery.append(pid)
        if any(per_model[m][pid].get("mainly_sensitive_to_wording_or_formatting") for m in MODELS):
            wording_sensitive_gallery.append(pid)

    return {
        "n_common_posts": len(common_ids),
        "pairwise_top3_phrase_agreement": pair_stats,
        "three_way_label_agree_correct_count": len(all_agree_correct),
        "three_way_credible_false_positive_count": len(credible_fp_gallery),
        "disagreement_count": len(disagree_gallery),
        "wording_sensitive_any_model_count": len(wording_sensitive_gallery),
        "sample_gallery_ids": {
            "all_agree_correct": all_agree_correct[:5],
            "credible_false_positives": credible_fp_gallery[:5],
            "model_disagreement": disagree_gallery[:5],
            "wording_sensitive": wording_sensitive_gallery[:5],
        },
    }


def compute_entity_ig_breakdown(ig_dir: Path) -> dict:
    """Measure how much substantive IG phrase attribution overlaps named people, outlets, institutions, etc."""
    out = {}
    for m in MODELS:
        p = ig_dir / f"ig_phrases_{m}.json"
        if not p.exists():
            return {"status": "missing_ig_files"}
        recs = json.loads(p.read_text(encoding="utf-8"))
        cat_abs = defaultdict(float)
        cat_hits = defaultdict(int)
        total_phrase_abs = 0.0
        for r in recs:
            text = r.get("cleaned_text", "")
            mentions = extract_mentions(text)
            for ph in r.get("phrases", []):
                a = abs(float(ph["signed_attr"]))
                total_phrase_abs += a
                cats = tag_phrase_entity_types(ph, mentions)
                if not cats:
                    cat_abs["non_entity_claim_or_cue"] += a
                    cat_hits["non_entity_claim_or_cue"] += 1
                else:
                    for c in cats:
                        cat_abs[c] += a
                        cat_hits[c] += 1
        denom = total_phrase_abs or 1.0
        out[m] = {
            "n_posts": len(recs),
            "total_substantive_abs_attr": total_phrase_abs,
            "attribution_share_by_category": {k: float(v / denom) for k, v in sorted(cat_abs.items(), key=lambda x: -x[1])},
            "phrase_count_by_category": dict(sorted(cat_hits.items(), key=lambda x: -x[1])),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results" / "revision_v2_2026-12-07")
    args = ap.parse_args()

    out = compute_cross_model_ig_agreement(args.results_dir / "ig_phrases")
    (args.results_dir / "cross_model_ig_agreement.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ent = compute_entity_ig_breakdown(args.results_dir / "ig_phrases")
    (args.results_dir / "entity_ig_breakdown.json").write_text(
        json.dumps(ent, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in out.items() if k != "pairwise_top3_phrase_agreement"}, indent=2))


if __name__ == "__main__":
    main()
