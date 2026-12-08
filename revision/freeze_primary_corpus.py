"""Freeze the adjudicated v2 primary corpus and build leakage-free 70/15/15 splits.

Preserves all raw inputs, verified source labels, and primary-text audit files.
Writes versioned outputs to data/processed/revision_v2_2026-12-07/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Pure-Python fallback for ftfy/pyyaml if running outside the app venv
APP_SITE = ROOT.parent / "tsektxt-app" / ".venv" / "Lib" / "site-packages"
if APP_SITE.exists() and str(APP_SITE) not in sys.path:
    sys.path.append(str(APP_SITE))

from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

AUDIT_DIR = ROOT / "data" / "external" / "primary_text_audit_2026-12-07"
ADJ_DIR = ROOT / "data" / "external" / "researcher_adjudication_2026-12-07"
REVIEW_CSV = ROOT / "data" / "external" / "revision_v1_review" / "primary_review.csv"
V2_LABELS_CSV = ROOT / "data" / "external" / "revision_source_check" / "verified_project_labels_v2.csv"
OUT_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"

SEED = 42
MIN_WORDS = 10


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pr_rows = {int(r["worksheet_row"]): r for r in read_csv_rows(REVIEW_CSV)}
    v2_rows = {int(r["worksheet_row"]): r for r in read_csv_rows(V2_LABELS_CSV)}
    assert set(pr_rows) == set(v2_rows) and len(pr_rows) == 25398

    reviews = {r["worksheet_row"]: r for r in read_jsonl(AUDIT_DIR / "text_review.jsonl")}
    proposals = {int(r["worksheet_row"]): r for r in read_csv_rows(AUDIT_DIR / "master_proposals.csv")}
    group_decisions = read_csv_rows(ADJ_DIR / "duplicate_group_decisions.csv")
    held_decisions = {int(r["worksheet_row"]): r for r in read_csv_rows(ADJ_DIR / "held_text_decisions.csv")}
    prop_review = {int(r["worksheet_row"]): r for r in read_csv_rows(ADJ_DIR / "master_proposals_review.csv")}

    assert all(r["approval_status"] == "APPROVED" for r in group_decisions), "Unapproved duplicate group"
    assert all(r["approval_status"] == "APPROVED" for r in held_decisions.values()), "Unapproved held text"
    assert all(r["approval_status"] == "APPROVED" for r in prop_review.values()), "Unapproved proposal"
    assert len(group_decisions) == 77 and len(held_decisions) == 27 and len(proposals) == 276

    # 1. Reconstruct and clean every primary text deterministically
    cleaned_texts: dict[int, str] = {}
    clean_sources: dict[int, str] = {}
    for k, pr in pr_rows.items():
        v2 = v2_rows[k]
        label = int(v2["verified_project_label"])
        cand = pr["clean_candidate"]

        if k in reviews:
            assert sha256_text(cand) == reviews[k]["candidate_sha256"]
            assert label == reviews[k]["verified_project_label"]

        if k in proposals:
            p = proposals[k]
            assert sha256_text(cand) == p["candidate_sha256_decoded"]
            assert label == int(p["verified_project_label"])
            base_text = p["proposed_text"]
            clean_sources[k] = "approved_proposal"
        elif k in held_decisions:
            base_text = reviews[k]["proposed_text"] if reviews[k]["edits"] else cand
            if k == 6265:
                assert "**Om Mani Padme Hum**" in base_text and "**cough**carlos***cough**celdran**" in base_text
                base_text = base_text.replace("**Om Mani Padme Hum**", "Om Mani Padme Hum ")
                base_text = base_text.replace("**cough**carlos***cough**celdran**", "*cough* carlos *cough* celdran ")
            clean_sources[k] = f"approved_hold:{held_decisions[k]['researcher_decision']}"
        else:
            base_text = cand
            clean_sources[k] = "verified_candidate"

        final_text = clean_text(base_text)
        assert clean_text(final_text) == final_text, f"Non-idempotent clean_text on {k}"
        for ch in final_text:
            cp = ord(ch)
            assert cp >= 32 and not (0x7F <= cp <= 0x9F) and cp not in (0x00AD, 0xFFFD) and not (0xE000 <= cp <= 0xF8FF), (
                f"Forbidden char U+{cp:04X} in row {k}"
            )
        cleaned_texts[k] = final_text

    # 2. Apply approved duplicate/overlap adjudications
    excluded: dict[int, dict[str, str | int]] = {}
    split_group_map: dict[int, str] = {}

    for g in group_decisions:
        cid = int(g["component_id"])
        members = [int(x) for x in g["worksheet_rows"].split("|")]
        dec = g["researcher_decision"]

        if dec == "EXCLUDE_BOTH":
            for m in members:
                excluded[m] = {
                    "worksheet_row": m,
                    "corpus": v2_rows[m]["matched_corpus"],
                    "label": int(v2_rows[m]["verified_project_label"]),
                    "exclusion_reason": "opposite_label_syndicated_copy",
                    "component_id": cid,
                    "kept_representative_id": "",
                }
        elif dec == "KEEP_SEPARATE":
            for m in members:
                split_group_map[m] = f"row_{m}"
        elif dec == "GROUP_IN_SAME_SPLIT":
            for m in members:
                split_group_map[m] = f"grp_{cid}"
        elif dec.startswith("DEDUPLICATE_KEEP_"):
            keep_id = int(dec.replace("DEDUPLICATE_KEEP_", ""))
            assert keep_id in members
            split_group_map[keep_id] = f"row_{keep_id}"
            for m in members:
                if m != keep_id:
                    excluded[m] = {
                        "worksheet_row": m,
                        "corpus": v2_rows[m]["matched_corpus"],
                        "label": int(v2_rows[m]["verified_project_label"]),
                        "exclusion_reason": f"duplicate_or_excerpt_of_{keep_id}",
                        "component_id": cid,
                        "kept_representative_id": keep_id,
                    }
        elif dec == "DEDUPLICATE_15835_AND_GROUP_7659_12120_22777":
            excluded[15835] = {
                "worksheet_row": 15835,
                "corpus": v2_rows[15835]["matched_corpus"],
                "label": int(v2_rows[15835]["verified_project_label"]),
                "exclusion_reason": "embedded_excerpt_of_12120",
                "component_id": cid,
                "kept_representative_id": 12120,
            }
            for m in (7659, 12120, 22777):
                split_group_map[m] = f"grp_{cid}"
        elif dec == "DEDUPLICATE_18753_AND_GROUP_16816_19346":
            excluded[18753] = {
                "worksheet_row": 18753,
                "corpus": v2_rows[18753]["matched_corpus"],
                "label": int(v2_rows[18753]["verified_project_label"]),
                "exclusion_reason": "bare_excerpt_of_shared_statement",
                "component_id": cid,
                "kept_representative_id": 16816,
            }
            for m in (16816, 19346):
                split_group_map[m] = f"grp_{cid}"
        else:
            raise ValueError(f"Unhandled decision: {dec} for component {cid}")

    # 3. Filter min_words >= 10 and check exact text duplicates
    kept_records = []
    for k in sorted(pr_rows):
        if k in excluded:
            continue
        text = cleaned_texts[k]
        wc = len(text.split())
        if wc < MIN_WORDS:
            excluded[k] = {
                "worksheet_row": k,
                "corpus": v2_rows[k]["matched_corpus"],
                "label": int(v2_rows[k]["verified_project_label"]),
                "exclusion_reason": f"below_min_words_{MIN_WORDS} (words={wc})",
                "component_id": "",
                "kept_representative_id": "",
            }
            continue
        kept_records.append(
            {
                "id": k,
                "text": text,
                "label": int(v2_rows[k]["verified_project_label"]),
                "corpus": v2_rows[k]["matched_corpus"],
                "split_group_id": split_group_map.get(k, f"row_{k}"),
                "word_count": wc,
                "text_sha256": sha256_text(text),
                "curation_source": clean_sources[k],
            }
        )

    df = pd.DataFrame(kept_records)
    # Check for any remaining exact-text duplicates after cleaning
    exact_dups = df[df.duplicated("text_sha256", keep=False)]
    assert len(exact_dups) == 0, f"Unexpected exact duplicates remain: {exact_dups['id'].tolist()}"

    # 4. Stratified grouped 70/15/15 split at split_group_id level (stratify by corpus + label)
    group_df = (
        df.groupby("split_group_id", as_index=False)
        .agg(label=("label", "first"), corpus=("corpus", "first"), size=("id", "count"))
    )
    # Verify label homogeneity inside every split group
    assert (df.groupby("split_group_id")["label"].nunique() == 1).all()
    group_df["strat_key"] = group_df["corpus"] + "_" + group_df["label"].astype(str)

    g_train, g_rest = train_test_split(
        group_df, test_size=0.30, stratify=group_df["strat_key"], random_state=SEED
    )
    g_val, g_test = train_test_split(
        g_rest, test_size=0.50, stratify=g_rest["strat_key"], random_state=SEED
    )

    split_lookup = {}
    for sname, gpart in [("train", g_train), ("val", g_val), ("test", g_test)]:
        for gid in gpart["split_group_id"]:
            split_lookup[gid] = sname

    df["split"] = df["split_group_id"].map(split_lookup)
    assert df["split"].notna().all()

    train_df = df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val_df = df[df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = df[df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)

    # Leakage assertions
    tr_ids, va_ids, te_ids = set(train_df["id"]), set(val_df["id"]), set(test_df["id"])
    assert not (tr_ids & va_ids or tr_ids & te_ids or va_ids & te_ids), "ID leakage!"
    tr_grps = set(train_df["split_group_id"])
    va_grps = set(val_df["split_group_id"])
    te_grps = set(test_df["split_group_id"])
    assert not (tr_grps & va_grps or tr_grps & te_grps or va_grps & te_grps), "Group leakage!"

    # Save versioned outputs
    cleaned_path = OUT_DIR / "cleaned.csv"
    train_path = OUT_DIR / "train.csv"
    val_path = OUT_DIR / "val.csv"
    test_path = OUT_DIR / "test.csv"
    excl_path = OUT_DIR / "excluded_rows.csv"
    report_path = OUT_DIR / "freeze_report.json"

    df.drop(columns=["split"]).to_csv(cleaned_path, index=False, encoding="utf-8")
    train_df.to_csv(train_path, index=False, encoding="utf-8")
    val_df.to_csv(val_path, index=False, encoding="utf-8")
    test_df.to_csv(test_path, index=False, encoding="utf-8")
    pd.DataFrame([excluded[k] for k in sorted(excluded)]).to_csv(excl_path, index=False, encoding="utf-8")

    def summarize(part: pd.DataFrame) -> dict:
        return {
            "n": int(len(part)),
            "groups": int(part["split_group_id"].nunique()),
            "label_counts": {str(k): int(v) for k, v in part["label"].value_counts().sort_index().items()},
            "corpus_counts": {str(k): int(v) for k, v in part["corpus"].value_counts().sort_index().items()},
            "corpus_label_counts": {
                f"{c}_{l}": int(n)
                for (c, l), n in part.groupby(["corpus", "label"]).size().items()
            },
        }

    report = {
        "cleaner_version": CLEANER_VERSION,
        "seed": SEED,
        "min_words": MIN_WORDS,
        "rows_in_primary_master": len(pr_rows),
        "rows_excluded": len(excluded),
        "exclusion_reasons": dict(Counter(str(v["exclusion_reason"]).split(" (")[0] for v in excluded.values())),
        "rows_frozen": len(df),
        "unique_split_groups": int(df["split_group_id"].nunique()),
        "multi_member_split_groups": int((group_df["size"] > 1).sum()),
        "label_counts_total": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "corpus_counts_total": {str(k): int(v) for k, v in df["corpus"].value_counts().sort_index().items()},
        "splits": {
            "train": summarize(train_df),
            "val": summarize(val_df),
            "test": summarize(test_df),
        },
        "output_sha256": {
            p.name: sha256_file(p)
            for p in (cleaned_path, train_path, val_path, test_path, excl_path)
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
