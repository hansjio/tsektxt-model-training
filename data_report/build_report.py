"""Regenerate all data-handling counts, JSON summaries, and grayscale-safe figures.

    python data_report/build_report.py
    python data_report/build_report.py --data-dir E:/repos/tsektxt-model-training/data --results-dir E:/repos/tsektxt-model-training/results

Reads ONLY from the main repo data/ and results/ directories (never modifies them)
and writes all JSON outputs to data_report/out/ and PNG/PDF figures to data_report/figures/.

Safety rules enforced by this script:
- Never runs any model on Taglish posts.
- Never reads or computes anything from label, hint, or verdict columns of Taglish files
  (only boolean presence of a fact-check link is checked for the collection-route table
  and T05 stratum counts).
- Never writes post text, URLs, or account names to any output file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_DATA_DEFAULT = Path(r"E:\repos\tsektxt-model-training\data")
MAIN_RESULTS_DEFAULT = Path(r"E:\repos\tsektxt-model-training\results")
OUT_DEFAULT = Path(__file__).resolve().parent

sys.path.insert(0, str(REPO_ROOT / "src"))
import build_features as bf  # noqa: E402

# Columns in Taglish files that must NEVER be read or summarized (except boolean link presence).
FORBIDDEN_TAGLISH_COLS = frozenset({
    "factcheck_verdict_hint",
    "factcheck_rating",
    "ai_prelabel_hint",
    "credible_hint",
    "annotator_1_label",
    "annotator_2_label",
    "final_label",
    "annotator_notes",
    "label_source",
    "claim_summary",
    "source_account",
})

# Fixed alias list from .agy/tasks/T02_name_audit.md decision 4.
# Whole word; capitalised or all-caps forms only; "sara" only when directly followed by Duterte.
CANDIDATE_ALIASES: dict[str, tuple[str, ...]] = {
    "marcos": ("marcos", "bongbong", "bbm"),
    "robredo": ("robredo", "leni"),
    "duterte": ("duterte", "digong", "rodrigo"),
    "pacquiao": ("pacquiao",),
    "moreno": ("moreno", "isko"),
    "lacson": ("lacson",),
    "sotto": ("sotto",),
    "pangilinan": ("pangilinan", "kiko"),
}

ELECTION_DAY = "2022-05-09"
WINDOW_START = "2022-02-08"
WINDOW_END = "2022-05-09"

# Grayscale-safe, high-contrast styling (distinct luminance + hatching + line styles).
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError(f"k={k} must be in [0, n={n}]")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def _cap_or_allcaps(word: str) -> str:
    return rf"(?:{word[0].upper()}{word[1:].lower()}|{word.upper()})"


def build_candidate_regexes() -> dict[str, re.Pattern[str]]:
    """Build whole-word capitalised/all-caps regexes matching T02 decision 4."""
    pats: dict[str, re.Pattern[str]] = {}
    for group, words in CANDIDATE_ALIASES.items():
        alts = [_cap_or_allcaps(w) for w in words]
        if group == "duterte":
            alts.append(_cap_or_allcaps("sara") + r"\s+" + _cap_or_allcaps("duterte"))
        pats[group] = re.compile(r"\b(?:" + "|".join(alts) + r")\b")
    return pats


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_safe_taglish(path: Path, keep_fc_presence_col: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load a Taglish CSV while stripping forbidden columns and converting link/url columns to booleans."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    allowed_cols = [c for c in header if c not in FORBIDDEN_TAGLISH_COLS]
    if keep_fc_presence_col and keep_fc_presence_col in header and keep_fc_presence_col not in allowed_cols:
        allowed_cols.append(keep_fc_presence_col)
    df = pd.read_csv(path, usecols=allowed_cols, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    if keep_fc_presence_col and keep_fc_presence_col in df.columns:
        if keep_fc_presence_col == "factcheck_link":
            has_fc = df[keep_fc_presence_col].str.strip().str.lower().str.startswith("http")
        else:
            has_fc = df[keep_fc_presence_col].str.strip() != ""
        df = df.drop(columns=[keep_fc_presence_col])
    else:
        has_fc = pd.Series(False, index=df.index)

    if "url" in df.columns:
        df["url_starts_with_http"] = df["url"].str.strip().str.lower().str.startswith("http")
        df = df.drop(columns=["url"])
    else:
        df["url_starts_with_http"] = False

    # Double-check no forbidden column remains
    assert not FORBIDDEN_TAGLISH_COLS.intersection(df.columns)
    return df, has_fc


def _label_counts(df: pd.DataFrame, col: str = "label") -> dict[str, int]:
    vc = df[col].astype(str).value_counts().to_dict()
    return {
        "n": int(len(df)),
        "credible_1": int(vc.get("1", 0)),
        "not_credible_0": int(vc.get("0", 0)),
        "not_credible_share": round(vc.get("0", 0) / len(df), 6) if len(df) else 0.0,
    }


def compute_training_funnel(data_dir: Path, results_dir: Path) -> dict[str, Any]:
    """Compute primary formal-news training corpus funnel from raw, cleaned, splits, and reports."""
    raw_df = pd.read_csv(data_dir / "raw/combined_dataset_clean.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw_lbl_col = "Label" if "Label" in raw_df.columns else "label"
    cleaned_df = pd.read_csv(data_dir / "processed/cleaned.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    train_df = pd.read_csv(data_dir / "processed/train.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    val_df = pd.read_csv(data_dir / "processed/val.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    test_df = pd.read_csv(data_dir / "processed/test.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")

    proc_report = _read_json_if_exists(data_dir / "processed/cleaning_report.json") or {}
    res_report = _read_json_if_exists(results_dir / "cleaning_report.json") or {}

    raw_counts = _label_counts(raw_df, col=raw_lbl_col)
    cleaned_counts = _label_counts(cleaned_df, col="label")
    drops_by_reason = {
        "dropped_too_short_lt_10_words": int(proc_report.get("dropped_too_short", 0)),
        "dropped_conflicting_label_duplicates": int(proc_report.get("dropped_conflicting_label_duplicates", 0)),
        "dropped_exact_or_near_duplicates": int(proc_report.get("dropped_duplicates", 0)),
    }
    total_dropped = sum(drops_by_reason.values())

    discrepancies = []
    if proc_report != res_report and res_report:
        discrepancies.append({
            "source_a": "data/processed/cleaning_report.json",
            "source_b": "results/cleaning_report.json",
            "note": "Committed cleaning reports differ.",
        })
    discrepancies.append({
        "source_a": "results/cleaning_report.json & data/raw/combined_dataset_clean.csv",
        "source_b": "Earlier thesis text / THESIS_INPUTS.md sec. 16",
        "note": (
            "Raw combined CSV starts at 25,398 rows (cleaning drops 46 -> 25,352). "
            "THESIS_INPUTS.md sec. 16 documents a 266-row pre-cleaning gap from the two source corpora "
            "(3,206 + 22,458 = 25,664, earlier written as 25,668) that occurred before clean_data.py "
            "and has no saved results JSON."
        ),
    })

    return {
        "raw": raw_counts,
        "cleaning": {
            "rows_modified_by_text_repair_and_regex": int(proc_report.get("rows_modified_by_basic_cleaning", 0)),
            "leftover_mojibake_rows": int(proc_report.get("leftover_mojibake_rows", 0)),
            "drops_by_reason": drops_by_reason,
            "total_dropped": int(total_dropped),
            "reports_match": proc_report == res_report,
        },
        "final_cleaned": cleaned_counts,
        "splits": {
            "train": _label_counts(train_df, col="label"),
            "val": _label_counts(val_df, col="label"),
            "test": _label_counts(test_df, col="label"),
        },
        "discrepancies": discrepancies,
    }


def _t05_eligibility_mask(tab_df: pd.DataFrame, min_words: int = 10, keep_english: bool = False) -> tuple[pd.Series, dict[str, int], dict[str, int]]:
    """Apply T05 labeling_pack eligibility rules to annotation_tab_import rows."""
    screen_drop = tab_df["screen"].str.strip().str.lower() == "drop"
    lang_en = (tab_df["language_check"].str.strip().str.lower() == "english") if not keep_english else pd.Series(False, index=tab_df.index)
    below_words = tab_df["text"].map(lambda t: len(str(t).split()) < min_words)
    bad_url = ~tab_df["url_starts_with_http"].astype(bool)

    primary = Counter()
    conditions = Counter()
    for sd, le, bw, bu in zip(screen_drop, lang_en, below_words, bad_url):
        fails = []
        if sd:
            fails.append("screen_drop")
        if le:
            fails.append("language_english")
        if bw:
            fails.append(f"below_{min_words}_words")
        if bu:
            fails.append("missing_or_non_http_url")
        if fails:
            primary[fails[0]] += 1
            for f in fails:
                conditions[f] += 1

    eligible_mask = ~(screen_drop | lang_en | below_words | bad_url)
    return eligible_mask, dict(primary), dict(conditions)


def compute_candidate_funnel(
    data_dir: Path,
    results_dir: Path,
    min_words: int = 10,
    core_size: int = 220,
) -> dict[str, Any]:
    """Compute collected Taglish candidate funnel and document CSV-vs-results disagreements."""
    merged_df, merged_has_fc = _read_csv_safe_taglish(data_dir / "external/merged_for_annotation.csv", "all_factcheck_urls")
    scr_df = pd.read_csv(data_dir / "external/candidate_screening.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    tab_df, tab_has_fc = _read_csv_safe_taglish(data_dir / "external/annotation_tab_import.csv", "factcheck_link")

    merged_rep = _read_json_if_exists(data_dir / "external/merged_for_annotation.report.json") or {}
    scr_summary = _read_json_if_exists(results_dir / "candidate_screening_summary.json") or {}
    tab_rep = _read_json_if_exists(data_dir / "external/annotation_tab_import.report.json") or {}
    batch_rep = _read_json_if_exists(data_dir / "external/labeling/batch_report.json") or {}
    len_dist = _read_json_if_exists(results_dir / "length_distribution.json") or {}

    with_text_mask = merged_df["text"].str.strip() != ""
    outside_window_notes = merged_df["merge_notes"].str.contains("OUTSIDE WINDOW", na=False)

    scr_counts = Counter(scr_df["screen"].str.strip())
    scr_drop_reasons = Counter(
        reason.split("_of_")[0]
        for rs in scr_df.loc[scr_df["screen"] == "drop", "screen_reasons"]
        for reason in rs.split("; ")
        if reason
    )
    scr_check_reasons = Counter(
        reason
        for rs in scr_df.loc[scr_df["screen"] == "check", "screen_reasons"]
        for reason in rs.split("; ")
        if reason
    )

    tab_screen_counts = Counter(tab_df["screen"].str.strip())
    tab_drop_reasons = Counter(
        reason.split("_of_")[0]
        for rs in tab_df.loc[tab_df["screen"] == "drop", "screen_reasons"]
        for reason in rs.split("; ")
        if reason
    )

    elig_mask, primary_excl, cond_excl = _t05_eligibility_mask(tab_df, min_words=min_words, keep_english=False)
    n_eligible = int(elig_mask.sum())
    elig_has_fc = int((elig_mask & tab_has_fc).sum())
    elig_no_fc = int((elig_mask & ~tab_has_fc).sum())
    elig_screen = Counter(tab_df.loc[elig_mask, "screen"].str.strip())

    core_actual = min(core_size, n_eligible)
    spares_actual = max(0, n_eligible - core_actual)
    core_fc = int(batch_rep.get("strata_core", {}).get("has_factcheck_link", min(elig_has_fc, core_actual)))
    core_no_fc = int(batch_rep.get("strata_core", {}).get("no_factcheck_link", core_actual - core_fc))

    # Catalog exact disagreements between committed result files and current CSVs.
    len_meta_posts = (len_dist.get("meta") or {}).get("collected_posts") or {}
    discrepancies = [
        {
            "topic": "Usable candidates after screening (ready + check)",
            "committed_results": {
                "results/candidate_screening_summary.json": {
                    "rows_in": scr_summary.get("rows_in"),
                    "drop": scr_summary.get("drop"),
                    "ready": scr_summary.get("ready"),
                    "check": scr_summary.get("check"),
                    "usable": scr_summary.get("usable_ready_plus_check"),
                },
                "results/length_distribution.json": {
                    "n_before": len_meta_posts.get("n_before"),
                    "n_after": len_meta_posts.get("n_after"),
                    "note": "Stale snapshot (715 after screening) created before screening was updated to 718.",
                },
                "THESIS_INPUTS.md_sec_14": {
                    "usable": 701,
                    "ready": 607,
                    "check": 94,
                    "drop": 194,
                    "note": "Earlier 10-word screening snapshot (74 under 10 words) before screen_candidates.py reverted MIN_WORDS to 5.",
                },
            },
            "current_csvs": {
                "data/external/candidate_screening.csv": {
                    "rows_in": int(len(scr_df)),
                    "drop": int(scr_counts.get("drop", 0)),
                    "ready": int(scr_counts.get("ready", 0)),
                    "check": int(scr_counts.get("check", 0)),
                    "usable": int(scr_counts.get("ready", 0) + scr_counts.get("check", 0)),
                },
                "data/external/annotation_tab_import.csv": {
                    "rows_in_tab": int(len(tab_df)),
                    "left_out_before_tab": int(len(merged_df) - len(tab_df)),
                    "drop_in_tab": int(tab_screen_counts.get("drop", 0)),
                    "ready": int(tab_screen_counts.get("ready", 0)),
                    "check": int(tab_screen_counts.get("check", 0)),
                    "usable": int(tab_screen_counts.get("ready", 0) + tab_screen_counts.get("check", 0)),
                    "note": "Merges language_check.csv notes: 4 off_topic drops and 2 ready->check moves.",
                },
            },
        },
        {
            "topic": "Fact-check link counts across stages",
            "committed_results": {
                "results/candidate_screening_summary.json": {
                    "usable_with_factcheck_link": scr_summary.get("usable_with_factcheck_link"),
                },
                "data/external/merged_for_annotation.report.json": {
                    "with_factcheck_link_all_895": merged_rep.get("with_factcheck_link"),
                },
                "data/external/labeling/batch_report.json": {
                    "eligible_with_factcheck_link": batch_rep.get("strata_overall", {}).get("has_factcheck_link"),
                    "core_with_factcheck_link": batch_rep.get("strata_core", {}).get("has_factcheck_link"),
                },
            },
            "current_csvs": {
                "merged_for_annotation_with_text": int((with_text_mask & merged_has_fc).sum()),
                "annotation_tab_import_all_825": int(tab_has_fc.sum()),
                "eligible_448": elig_has_fc,
            },
        },
    ]

    return {
        "stages": {
            "all_merged_candidates": {
                "n": int(len(merged_df)),
                "duplicates_merged_before": int(merged_rep.get("duplicates_merged", 0)),
                "rejected_before_merge": merged_rep.get("rejected", {}),
            },
            "with_text": {
                "n": int(with_text_mask.sum()),
                "dropped_no_text": int((~with_text_mask).sum()),
            },
            "screening_csv": {
                "n_usable": int(scr_counts.get("ready", 0) + scr_counts.get("check", 0)),
                "ready": int(scr_counts.get("ready", 0)),
                "check": int(scr_counts.get("check", 0)),
                "dropped": int(scr_counts.get("drop", 0)),
                "drop_reasons_multi_tag": dict(scr_drop_reasons),
                "check_reasons_multi_tag": dict(scr_check_reasons),
            },
            "annotation_tab_import": {
                "n_in_tab": int(len(tab_df)),
                "left_out_no_text": int((~with_text_mask).sum()),
                "left_out_outside_window": int(outside_window_notes.sum()),
                "screen": dict(tab_screen_counts),
                "n_usable_in_tab": int(tab_screen_counts.get("ready", 0) + tab_screen_counts.get("check", 0)),
                "drop_reasons_in_tab_multi_tag": dict(tab_drop_reasons),
            },
            "t05_eligible": {
                "n": n_eligible,
                "rules": {
                    "screen_not_drop": True,
                    "language_check_not_english": True,
                    "min_words": min_words,
                    "url_starts_with_http": True,
                },
                "excluded_total": int(len(tab_df) - n_eligible),
                "excluded_primary_sequential": primary_excl,
                "excluded_condition_counts": cond_excl,
                "screen_breakdown": dict(elig_screen),
                "has_factcheck_link": elig_has_fc,
                "no_factcheck_link": elig_no_fc,
            },
            "core_batch": {
                "n": core_actual,
                "has_factcheck_link": core_fc,
                "no_factcheck_link": core_no_fc,
                "spares_available": spares_actual,
                "batch_report_matches": (
                    batch_rep.get("rows_eligible") == n_eligible and batch_rep.get("core_rows") == core_actual
                ) if batch_rep else None,
            },
            "labeled_posts": {"status": "PENDING", "n": None},
            "final_taglish_test_set": {"status": "PENDING", "n": None},
        },
        "discrepancies": discrepancies,
    }


def _numeric_summary(series: pd.Series, total_n: int) -> dict[str, Any]:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    filled = int(len(valid))
    missing = int(total_n - filled)
    if filled == 0:
        return {"filled": 0, "missing": missing, "share_filled": 0.0}
    return {
        "filled": filled,
        "missing": missing,
        "share_filled": round(filled / total_n, 4) if total_n else 0.0,
        "min": float(valid.min()),
        "q25": float(valid.quantile(0.25)),
        "median": float(valid.median()),
        "mean": round(float(valid.mean()), 2),
        "q75": float(valid.quantile(0.75)),
        "max": float(valid.max()),
    }


def _vc_dict(series: pd.Series, blank_label: str = "missing_or_blank") -> dict[str, int]:
    cleaned = series.fillna("").astype(str).str.strip().replace("", blank_label)
    return {str(k): int(v) for k, v in cleaned.value_counts().items()}


def describe_collected_posts(
    df: pd.DataFrame,
    has_fc_series: pd.Series,
    cohort_name: str,
    date_col: str = "post_date",
    lang_hint_series: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics for collected Taglish posts using src/build_features.py."""
    n = int(len(df))
    work = df.copy()
    if date_col != "post_date" and date_col in work.columns:
        work["post_date"] = work[date_col]

    feat = bf.build_features(work)

    # Weekly post_date counts within Feb 8 - May 9, 2022 window (Mon-Sun weeks)
    raw_dates = work["post_date"].fillna("").astype(str).str.strip().replace("", pd.NA)
    parsed_dates = pd.to_datetime(raw_dates, format="mixed", errors="coerce")
    in_window = (parsed_dates >= WINDOW_START) & (parsed_dates <= WINDOW_END)
    outside_window = parsed_dates.notna() & ~in_window
    weekly_counts = (
        parsed_dates[in_window]
        .dt.to_period("W-SUN")
        .astype(str)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Language columns
    language_summary: dict[str, Any] = {
        "tl_ratio_from_build_features": _numeric_summary(feat["tl_ratio"], n),
    }
    if lang_hint_series is not None:
        language_summary["language_hint"] = _vc_dict(lang_hint_series)
    elif "language_hint" in work.columns:
        language_summary["language_hint"] = _vc_dict(work["language_hint"])
    if "language_check" in work.columns:
        language_summary["language_check"] = _vc_dict(work["language_check"])
    if "language_pattern" in work.columns:
        language_summary["language_pattern"] = _vc_dict(work["language_pattern"])

    # Candidate mentions: both build_features regexes (text-based) and metadata column filled counts
    regex_mentions = {
        col.replace("mentions_", ""): int(feat[col].sum())
        for col in feat.columns
        if col.startswith("mentions_") and col != "mentions_politician"
    }
    regex_mentions["any_politician"] = int(feat["mentions_politician"].sum())

    # Metadata columns filled counts and breakdowns (no post text, URLs, or account names)
    meta_fields = {}
    for col in [
        "candidate_political_actor",
        "institution mentioned",
        "issue_category",
        "claim_type",
        "has_checkable_claim",
        "text_origin",
        "collector",
        "stratum",
        "needs_text",
    ]:
        if col in work.columns:
            filled = int((work[col].astype(str).str.strip() != "").sum())
            meta_fields[col] = {
                "filled": filled,
                "missing": n - filled,
                "share_filled": round(filled / n, 4) if n else 0.0,
                "counts": _vc_dict(work[col]),
            }

    # Engagement overall and by platform (captured in 2026)
    engagement_overall = {}
    engagement_by_platform = {}
    platforms = sorted(feat["platform"].astype(str).unique().tolist())
    for metric in ("reactions", "shares", "comments"):
        engagement_overall[metric] = {
            **_numeric_summary(feat[metric], n),
            "bins": {b: int((feat[f"{metric}_bin"] == b).sum()) for b in bf.ENGAGEMENT_BINS},
        }
        engagement_by_platform[metric] = {}
        for plat in platforms:
            mask = feat["platform"].astype(str) == plat
            sub = feat.loc[mask, metric]
            sub_bins = feat.loc[mask, f"{metric}_bin"]
            engagement_by_platform[metric][plat] = {
                **_numeric_summary(sub, int(mask.sum())),
                "bins": {b: int((sub_bins == b).sum()) for b in bf.ENGAGEMENT_BINS},
            }

    return {
        "cohort": cohort_name,
        "n": n,
        "engagement_captured_in": 2026,
        "engagement_note": "Engagement counts were captured in 2026 and reflect surviving 2026 counts rather than 2022 reach.",
        "platform": _vc_dict(feat["platform"].astype(str)),
        "source_type": _vc_dict(feat["source_type"].astype(str)),
        "post_dates": {
            "filled": int(parsed_dates.notna().sum()),
            "missing": int(parsed_dates.isna().sum()),
            "in_window_2022_02_08_to_2022_05_09": int(in_window.sum()),
            "outside_window": int(outside_window.sum()),
            "election_day": ELECTION_DAY,
            "weekly_counts_in_window": {str(k): int(v) for k, v in weekly_counts.items()},
        },
        "length": {
            "words_summary": _numeric_summary(feat["n_words"], n),
            "length_bins": {b: int((feat["length_bin"] == b).sum()) for b in bf.LENGTH_BINS},
        },
        "language": language_summary,
        "candidates_mentioned_in_text_build_features": regex_mentions,
        "metadata_fields": meta_fields,
        "links": {
            "posts_with_url_in_text": int(feat["has_url"].sum()),
            "posts_without_url_in_text": int((feat["has_url"] == 0).sum()),
            "posts_with_factcheck_link": int(has_fc_series.sum()),
            "posts_without_factcheck_link": int((~has_fc_series).sum()),
        },
        "engagement": {
            "overall": engagement_overall,
            "by_platform": engagement_by_platform,
        },
    }


def compute_collection_routes(
    df: pd.DataFrame,
    has_fc_series: pd.Series,
    cohort_name: str,
) -> dict[str, Any]:
    """Compare posts with vs without a fact-check link across platform, source_type, missing engagement, and length."""
    feat = bf.build_features(df)
    has_fc = has_fc_series.astype(bool).values

    routes = {}
    for route_name, mask in [
        ("with_factcheck_link", has_fc),
        ("without_factcheck_link", ~has_fc),
    ]:
        sub = feat.loc[mask]
        m = int(len(sub))
        any_eng_missing = (
            (sub["reactions_missing"] == 1)
            | (sub["shares_missing"] == 1)
            | (sub["comments_missing"] == 1)
        )
        all_eng_missing = (
            (sub["reactions_missing"] == 1)
            & (sub["shares_missing"] == 1)
            & (sub["comments_missing"] == 1)
        )
        routes[route_name] = {
            "n": m,
            "share_of_cohort": round(m / len(feat), 4) if len(feat) else 0.0,
            "platform": _vc_dict(sub["platform"].astype(str)),
            "source_type": _vc_dict(sub["source_type"].astype(str)),
            "missing_engagement": {
                "reactions_missing": int(sub["reactions_missing"].sum()),
                "shares_missing": int(sub["shares_missing"].sum()),
                "comments_missing": int(sub["comments_missing"].sum()),
                "any_engagement_missing": int(any_eng_missing.sum()),
                "all_engagement_missing": int(all_eng_missing.sum()),
                "share_reactions_missing": round(float(sub["reactions_missing"].mean()), 4) if m else 0.0,
                "share_all_engagement_missing": round(float(all_eng_missing.mean()), 4) if m else 0.0,
            },
            "length": {
                "words_summary": _numeric_summary(sub["n_words"], m),
                "length_bins": {b: int((sub["length_bin"] == b).sum()) for b in bf.LENGTH_BINS},
            },
        }
    return {"cohort": cohort_name, "n_total": int(len(feat)), "routes": routes}


def compute_name_base_rates(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute candidate-name base rates (share labeled not credible) with 95% Wilson CIs on training split."""
    pats = build_candidate_regexes()
    labels = train_df["label"].astype(int).tolist()
    texts = train_df["text"].fillna("").astype(str).tolist()
    n_total = len(labels)
    n_nc_total = sum(1 for y in labels if y == 0)
    base_share = n_nc_total / n_total if n_total else 0.0
    base_lo, base_hi = wilson_interval(n_nc_total, n_total)

    per_candidate = []
    any_matched = [False] * n_total
    for group, pat in pats.items():
        matched_idx = [i for i, t in enumerate(texts) if pat.search(t)]
        for i in matched_idx:
            any_matched[i] = True
        n = len(matched_idx)
        nc = sum(1 for i in matched_idx if labels[i] == 0)
        share = nc / n if n else 0.0
        lo, hi = wilson_interval(nc, n)
        per_candidate.append({
            "candidate": group,
            "aliases": list(CANDIDATE_ALIASES[group]) + (["Sara Duterte"] if group == "duterte" else []),
            "n_articles": n,
            "n_not_credible": nc,
            "n_credible": n - nc,
            "share_not_credible": round(share, 6),
            "wilson_ci95": [round(lo, 6), round(hi, 6)],
            "diff_from_corpus_base_pp": round((share - base_share) * 100.0, 2) if n else None,
        })

    by_label = {}
    for lbl, name in [(0, "not_credible_0"), (1, "credible_1")]:
        idxs = [i for i, y in enumerate(labels) if y == lbl]
        tot = len(idxs)
        with_cand = sum(1 for i in idxs if any_matched[i])
        share = with_cand / tot if tot else 0.0
        lo, hi = wilson_interval(with_cand, tot)
        by_label[name] = {
            "n_articles": tot,
            "n_mentioning_any_candidate": with_cand,
            "share_mentioning_any_candidate": round(share, 6),
            "wilson_ci95": [round(lo, 6), round(hi, 6)],
        }

    return {
        "split": "train",
        "matching_rule": "Whole word; capitalised or all-caps forms only; 'Sara' only when directly followed by 'Duterte' (T02 decision 4).",
        "corpus_base_rate": {
            "n_articles": n_total,
            "n_not_credible": n_nc_total,
            "share_not_credible": round(base_share, 6),
            "wilson_ci95": [round(base_lo, 6), round(base_hi, 6)],
        },
        "per_candidate": per_candidate,
        "any_candidate_by_label": by_label,
    }


def _save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figures(
    fig_dir: Path,
    training_funnel: dict[str, Any],
    candidate_funnel: dict[str, Any],
    desc_all: dict[str, Any],
    desc_elig: dict[str, Any],
    routes_elig: dict[str, Any],
    name_rates: dict[str, Any],
) -> list[str]:
    """Generate all PNG + PDF figures, readable in grayscale with n shown."""
    saved = []

    # 1. Training corpus funnel
    tf_stages = [
        ("Raw combined CSV", training_funnel["raw"]["credible_1"], training_funnel["raw"]["not_credible_0"]),
        ("Final cleaned corpus\n(-46 dropped)", training_funnel["final_cleaned"]["credible_1"], training_funnel["final_cleaned"]["not_credible_0"]),
        ("Train split (70%)", training_funnel["splits"]["train"]["credible_1"], training_funnel["splits"]["train"]["not_credible_0"]),
        ("Validation split (15%)", training_funnel["splits"]["val"]["credible_1"], training_funnel["splits"]["val"]["not_credible_0"]),
        ("Test split (15%)", training_funnel["splits"]["test"]["credible_1"], training_funnel["splits"]["test"]["not_credible_0"]),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    y = np.arange(len(tf_stages))[::-1]
    cred = np.array([s[1] for s in tf_stages])
    nc = np.array([s[2] for s in tf_stages])
    ax.barh(y, cred, color="#4D4D4D", edgecolor="black", linewidth=0.7, label="Credible (1)")
    ax.barh(y, nc, left=cred, color="#D9D9D9", hatch="///", edgecolor="black", linewidth=0.7, label="Not credible (0)")
    for yi, c_v, n_v in zip(y, cred, nc):
        tot = c_v + n_v
        ax.text(tot + 350, yi, f"n = {tot:,} ({c_v:,} / {n_v:,})", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in tf_stages])
    max_tf = int(max(cred + nc))
    ax.set_xlim(0, max(max_tf * 1.35, 30))
    ax.set_xlabel("Number of articles")
    ax.set_title(f"Primary formal-news corpus funnel (n_raw = {training_funnel['raw']['n']:,} -> n_clean = {training_funnel['final_cleaned']['n']:,})")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_training_funnel")
    saved.append("fig_training_funnel")

    # 2. Candidate Taglish funnel
    st = candidate_funnel["stages"]
    cf_labels = [
        "Merged candidates",
        "With post text",
        "Usable (screen != drop)",
        "Eligible (T05 rules:\nnot EN, >=10w, http)",
        "Core batch (priority)",
        "Labeled & final test\n[pending annotation]",
    ]
    cf_vals = [
        st["all_merged_candidates"]["n"],
        st["with_text"]["n"],
        st["annotation_tab_import"]["n_usable_in_tab"],
        st["t05_eligible"]["n"],
        st["core_batch"]["n"],
        0,
    ]
    cf_notes = [
        f"n = {cf_vals[0]}",
        f"n = {cf_vals[1]} (-{st['with_text']['dropped_no_text']} no text)",
        f"n = {cf_vals[2]} (-{st['annotation_tab_import']['left_out_outside_window']} outside window, -{st['annotation_tab_import']['screen'].get('drop', 0)} screen drop)",
        f"n = {cf_vals[3]} ({st['t05_eligible']['has_factcheck_link']} w/ link, {st['t05_eligible']['no_factcheck_link']} no link)",
        f"n = {cf_vals[4]} ({st['core_batch']['has_factcheck_link']} w/ link, {st['core_batch']['no_factcheck_link']} no link; {st['core_batch']['spares_available']} spares)",
        "[pending]",
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    y = np.arange(len(cf_labels))[::-1]
    colors = ["#252525", "#525252", "#737373", "#969696", "#BDBDBD", "#FFFFFF"]
    hatches = ["", "", "//", "", "..", "xx"]
    for yi, val, col, h, note in zip(y, cf_vals, colors, hatches, cf_notes):
        if val > 0:
            ax.barh(yi, val, color=col, hatch=h, edgecolor="black", linewidth=0.7)
            ax.text(val + 14, yi, note, va="center", fontsize=7.5)
        else:
            ax.barh(yi, 60, color="white", hatch="xx", edgecolor="black", linestyle="--", linewidth=0.7)
            ax.text(74, yi, note, va="center", fontsize=7.5, style="italic")
    ax.set_yticks(y)
    ax.set_yticklabels(cf_labels, fontsize=8)
    max_cf = max(cf_vals)
    ax.set_xlim(0, max(max_cf * 1.48, 30))
    ax.set_xlabel("Number of collected Taglish social-media posts")
    ax.set_title(f"Collected Taglish candidate funnel (n_merged = {cf_vals[0]} -> n_eligible = {cf_vals[3]} -> core {cf_vals[4]})")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_candidate_funnel")
    saved.append("fig_candidate_funnel")

    # 3. Weekly post timeline with election day marked
    w_all = desc_all["post_dates"]["weekly_counts_in_window"]
    w_elig = desc_elig["post_dates"]["weekly_counts_in_window"]
    weeks = sorted(set(w_all) | set(w_elig))
    short_labels = [w.split("/")[0][5:] for w in weeks]
    x = np.arange(len(weeks))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(x - 0.18, [w_all.get(w, 0) for w in weeks], width=0.36, color="#D9D9D9", edgecolor="black", linewidth=0.6,
           label=f"All with text in window (n = {desc_all['post_dates']['in_window_2022_02_08_to_2022_05_09']} of {desc_all['n']})")
    ax.bar(x + 0.18, [w_elig.get(w, 0) for w in weeks], width=0.36, color="#4D4D4D", hatch="///", edgecolor="black", linewidth=0.6,
           label=f"Eligible subset in window (n = {desc_elig['post_dates']['in_window_2022_02_08_to_2022_05_09']} of {desc_elig['n']})")
    # Mark election week (2022-05-09 falls in 2022-05-09/2022-05-15)
    elec_idx = next((i for i, w in enumerate(weeks) if "2022-05-09" in w), len(weeks) - 1)
    ymax_tl = max(max(w_all.values(), default=0), max(w_elig.values(), default=0)) * 1.18
    ax.set_ylim(0, ymax_tl)
    ax.axvline(elec_idx, color="black", linestyle="--", linewidth=1.2)
    ax.text(elec_idx - 0.15, ymax_tl * 0.95, "Election day\n(2022-05-09)", ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="black", linewidth=0.5))
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_xlabel("Week starting (2022)")
    ax.set_ylabel("Number of posts")
    ax.set_title("Collected posts by week during the 2022 Philippine campaign window")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_collected_timeline")
    saved.append("fig_collected_timeline")

    # 4. Engagement by platform (eligible subset & all with text), captured in 2026
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    metrics = ["reactions", "shares", "comments"]
    x = np.arange(len(metrics))
    for ax, cohort, title in [
        (axes[0], desc_all, f"All with text (n = {desc_all['n']})"),
        (axes[1], desc_elig, f"Eligible subset (n = {desc_elig['n']})"),
    ]:
        for offset, plat, col, hatch in [(-0.18, "x", "#BDBDBD", ""), (0.18, "facebook", "#4D4D4D", "///")]:
            meds = []
            q25s = []
            q75s = []
            for m in metrics:
                st_p = cohort["engagement"]["by_platform"][m].get(plat, {})
                med = st_p.get("median", 0) or 0
                meds.append(med)
                q25s.append(max(0, med - (st_p.get("q25", med) or med)))
                q75s.append(max(0, (st_p.get("q75", med) or med) - med))
            n_plat = cohort["platform"].get(plat, 0)
            ax.bar(x + offset, meds, width=0.36, color=col, hatch=hatch, edgecolor="black", linewidth=0.6,
                   label=f"{plat.upper() if plat == 'x' else 'Facebook'} (n={n_plat})")
            ax.errorbar(x + offset, meds, yerr=[q25s, q75s], fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
            for xi, med, q75_err in zip(x + offset, meds, q75s):
                ax.text(xi, (med + q75_err) * 1.18 + 1.0, f"{int(round(med)):,}", ha="center", va="bottom", fontsize=6.5)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_ylim(0, 4.5e5)
        ax.set_xticks(x)
        ax.set_xticklabels([m.capitalize() for m in metrics])
        ax.set_title(title, fontsize=9)
        ax.legend(loc="upper left", fontsize=7.5)
    axes[0].set_ylabel("Median count with IQR (symlog scale)")
    fig.suptitle("Surviving post engagement by platform (captured in 2026)", y=1.02, fontsize=10)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_collected_engagement")
    saved.append("fig_collected_engagement")

    # 5. Collection routes: with vs without fact-check link (eligible n=448)
    r_fc = routes_elig["routes"]["with_factcheck_link"]
    r_no = routes_elig["routes"]["without_factcheck_link"]
    fc_den = max(r_fc["n"], 1)
    no_den = max(r_no["n"], 1)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))

    # Panel A: Platform share
    ax = axes[0, 0]
    plats = ["x", "facebook"]
    xp = np.arange(len(plats))
    ax.bar(xp - 0.18, [r_fc["platform"].get(p, 0) / fc_den for p in plats], 0.36, color="#252525", edgecolor="black", label=f"With link (n={r_fc['n']})")
    ax.bar(xp + 0.18, [r_no["platform"].get(p, 0) / no_den for p in plats], 0.36, color="#D9D9D9", hatch="///", edgecolor="black", label=f"No link (n={r_no['n']})")
    ax.set_xticks(xp); ax.set_xticklabels(["X", "Facebook"]); ax.set_ylim(0, 1.05); ax.set_ylabel("Share"); ax.set_title("Platform"); ax.legend(fontsize=7)

    # Panel B: Missing engagement share
    ax = axes[0, 1]
    eng_keys = [("reactions_missing", "Reactions\nmissing"), ("shares_missing", "Shares\nmissing"), ("comments_missing", "Comments\nmissing"), ("all_engagement_missing", "All 3\nmissing")]
    xe = np.arange(len(eng_keys))
    ax.bar(xe - 0.18, [r_fc["missing_engagement"][k] / fc_den for k, _ in eng_keys], 0.36, color="#252525", edgecolor="black")
    ax.bar(xe + 0.18, [r_no["missing_engagement"][k] / no_den for k, _ in eng_keys], 0.36, color="#D9D9D9", hatch="///", edgecolor="black")
    ax.set_xticks(xe); ax.set_xticklabels([l for _, l in eng_keys], fontsize=7.5); ax.set_ylim(0, 1.05); ax.set_title("Missing engagement (2026 capture)")

    # Panel C: Length bins
    ax = axes[1, 0]
    lb_labels = [("<20w", "under_20"), ("20-39w", "20_39"), ("40-99w", "40_99"), ("100+w", "100_plus")]
    xl = np.arange(len(lb_labels))
    ax.bar(xl - 0.18, [r_fc["length"]["length_bins"].get(k, 0) / fc_den for _, k in lb_labels], 0.36, color="#252525", edgecolor="black")
    ax.bar(xl + 0.18, [r_no["length"]["length_bins"].get(k, 0) / no_den for _, k in lb_labels], 0.36, color="#D9D9D9", hatch="///", edgecolor="black")
    ax.set_xticks(xl); ax.set_xticklabels([l for l, _ in lb_labels]); ax.set_ylim(0, 0.8); ax.set_ylabel("Share"); ax.set_title("Word length bins")

    # Panel D: Source type
    ax = axes[1, 1]
    src_keys = ["ordinary_user", "news_outlet", "politician_or_official", "public_figure_or_influencer", "page_or_group", "unknown"]
    src_short = ["Ordinary", "News", "Politician", "Influencer", "Page/Grp", "Unknown"]
    xs = np.arange(len(src_keys))
    ax.bar(xs - 0.18, [r_fc["source_type"].get(k, 0) / fc_den for k in src_keys], 0.36, color="#252525", edgecolor="black")
    ax.bar(xs + 0.18, [r_no["source_type"].get(k, 0) / no_den for k in src_keys], 0.36, color="#D9D9D9", hatch="///", edgecolor="black")
    ax.set_xticks(xs); ax.set_xticklabels(src_short, rotation=25, ha="right", fontsize=7.5); ax.set_ylim(0, 1.05); ax.set_title("Source type")

    fig.suptitle(f"Collection-route comparison: with vs without fact-check link (eligible subset, n = {routes_elig['n_total']})", y=1.01, fontsize=10)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_collection_routes")
    saved.append("fig_collection_routes")

    # 6. Candidate name base rates in TRAINING split
    cands = sorted(name_rates["per_candidate"], key=lambda r: r["share_not_credible"], reverse=True)
    base_rate = name_rates["corpus_base_rate"]["share_not_credible"]
    base_ci = name_rates["corpus_base_rate"]["wilson_ci95"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    y = np.arange(len(cands))[::-1]
    shares = np.array([c["share_not_credible"] for c in cands])
    lo_err = np.array([c["share_not_credible"] - c["wilson_ci95"][0] for c in cands])
    hi_err = np.array([c["wilson_ci95"][1] - c["share_not_credible"] for c in cands])
    ax.axvspan(base_ci[0], base_ci[1], color="#E0E0E0", alpha=0.8, zorder=1)
    ax.axvline(base_rate, color="black", linestyle="--", linewidth=1.2, zorder=2,
               label=f"Training corpus base rate ({base_rate:.1%}, n={name_rates['corpus_base_rate']['n_articles']:,})")
    ax.errorbar(shares, y, xerr=[lo_err, hi_err], fmt="o", color="black", ecolor="black", elinewidth=1.2, capsize=3, markersize=5, zorder=4)
    for yi, c in zip(y, cands):
        ax.text(c["wilson_ci95"][1] + 0.015, yi, f"{c['share_not_credible']:.1%} (n={c['n_articles']:,})",
                va="center", fontsize=7.5, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    ax.set_yticks(y)
    ax.set_yticklabels([c["candidate"].capitalize() for c in cands])
    ax.set_xlim(0.0, 0.92)
    ax.set_xlabel("Share of mentioning articles labeled not credible (0) with 95% Wilson CI")
    ax.set_title(f"Candidate-name base rates in training split (n = {name_rates['corpus_base_rate']['n_articles']:,})")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig_name_base_rates")
    saved.append("fig_name_base_rates")

    return saved


def run_all(data_dir: Path, results_dir: Path, out_root: Path) -> dict[str, Path]:
    """Run all data-report calculations, write JSON files, and generate PNG/PDF figures."""
    out_dir = out_root / "out"
    fig_dir = out_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    training_funnel = compute_training_funnel(data_dir, results_dir)
    candidate_funnel = compute_candidate_funnel(data_dir, results_dir)

    # Load Taglish cohorts safely (no forbidden columns)
    merged_df, merged_has_fc = _read_csv_safe_taglish(data_dir / "external/merged_for_annotation.csv", "all_factcheck_urls")
    scr_df = pd.read_csv(data_dir / "external/candidate_screening.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    # candidate_screening.csv aligns row-for-row with merged_for_annotation.csv
    assert list(merged_df["post_id"]) == list(scr_df["post_id"])
    with_text_mask = merged_df["text"].str.strip() != ""
    merged_txt_df = merged_df.loc[with_text_mask].copy()
    merged_txt_fc = merged_has_fc.loc[with_text_mask].copy()
    merged_txt_lang_hint = scr_df.loc[with_text_mask, "language_hint"].copy()

    tab_df, tab_has_fc = _read_csv_safe_taglish(data_dir / "external/annotation_tab_import.csv", "factcheck_link")
    elig_mask, _, _ = _t05_eligibility_mask(tab_df, min_words=10, keep_english=False)
    elig_df = tab_df.loc[elig_mask].copy()
    elig_fc = tab_has_fc.loc[elig_mask].copy()

    desc_all = describe_collected_posts(
        merged_txt_df, merged_txt_fc, cohort_name="all_candidates_with_text", date_col="collection date",
        lang_hint_series=merged_txt_lang_hint,
    )
    desc_elig = describe_collected_posts(
        elig_df, elig_fc, cohort_name="eligible_subset_t05", date_col="post_date",
    )
    collected_description = {
        "all_candidates_with_text": desc_all,
        "eligible_subset_t05": desc_elig,
    }

    routes_all = compute_collection_routes(merged_txt_df, merged_txt_fc, cohort_name="all_candidates_with_text")
    routes_elig = compute_collection_routes(elig_df, elig_fc, cohort_name="eligible_subset_t05")
    collection_routes = {
        "all_candidates_with_text": routes_all,
        "eligible_subset_t05": routes_elig,
    }

    train_df = pd.read_csv(data_dir / "processed/train.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    name_rates = compute_name_base_rates(train_df)

    outputs = {
        "training_funnel": out_dir / "training_funnel.json",
        "candidate_funnel": out_dir / "candidate_funnel.json",
        "collected_posts_description": out_dir / "collected_posts_description.json",
        "collection_routes": out_dir / "collection_routes.json",
        "name_base_rates": out_dir / "name_base_rates.json",
    }
    payloads = {
        "training_funnel": training_funnel,
        "candidate_funnel": candidate_funnel,
        "collected_posts_description": collected_description,
        "collection_routes": collection_routes,
        "name_base_rates": name_rates,
    }
    for key, path in outputs.items():
        path.write_text(json.dumps(payloads[key], indent=2, ensure_ascii=False), encoding="utf-8")

    figs = make_figures(
        fig_dir,
        training_funnel=training_funnel,
        candidate_funnel=candidate_funnel,
        desc_all=desc_all,
        desc_elig=desc_elig,
        routes_elig=routes_elig,
        name_rates=name_rates,
    )
    print(f"Wrote {len(outputs)} JSON files to {out_dir} and {len(figs)} PNG/PDF figure pairs to {fig_dir}.")
    print(f"Training funnel final cleaned count: {training_funnel['final_cleaned']['n']}")
    return outputs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build data-handling JSON reports and grayscale-safe figures.")
    ap.add_argument("--data-dir", default=str(MAIN_DATA_DEFAULT), help="Path to main repo data/ directory (read-only)")
    ap.add_argument("--results-dir", default=str(MAIN_RESULTS_DEFAULT), help="Path to main repo results/ directory (read-only)")
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT), help="Output directory (writes out/ and figures/ underneath)")
    args = ap.parse_args(argv)
    run_all(Path(args.data_dir), Path(args.results_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
