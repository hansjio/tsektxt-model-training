"""Synthetic unit tests for data_report/build_report.py (funnels, Wilson CIs, name matching, safety guards)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report as br  # noqa: E402


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def test_wilson_interval_known_and_edge_cases():
    assert br.wilson_interval(0, 0) == (0.0, 0.0)

    lo0, hi0 = br.wilson_interval(0, 100)
    assert lo0 == 0.0
    assert 0.03 < hi0 < 0.045

    lo1, hi1 = br.wilson_interval(100, 100)
    assert hi1 == 1.0
    assert 0.955 < lo1 < 0.97

    # Exact formula check for k=50, n=100, z=1.96
    lo, hi = br.wilson_interval(50, 100, z=1.96)
    z2 = 1.96 ** 2
    expected_half = (1.96 * math.sqrt(0.25 / 100 + z2 / (4 * 10000))) / (1 + z2 / 100)
    assert math.isclose(lo, 0.5 - expected_half, rel_tol=1e-9)
    assert math.isclose(hi, 0.5 + expected_half, rel_tol=1e-9)

    with pytest.raises(ValueError):
        br.wilson_interval(5, 4)


def test_candidate_regex_rules():
    pats = br.build_candidate_regexes()
    # Whole word, capitalised or all-caps only
    assert pats["marcos"].search("Marcos spoke today")
    assert pats["marcos"].search("BBM rally")
    assert not pats["marcos"].search("marcos spoke today")
    assert not pats["marcos"].search("bbm rally")
    assert not pats["marcos"].search("DeMarcos spoke")

    # Sara only when directly followed by Duterte
    assert pats["duterte"].search("Sara Duterte visited")
    assert pats["duterte"].search("SARA DUTERTE visited")
    assert not pats["duterte"].search("Sara spoke alone")
    assert pats["duterte"].search("Digong said")
    assert not pats["duterte"].search("digong said")

    # T02 excludes manny/ping/tito nicknames
    assert not pats["pacquiao"].search("Manny spoke")
    assert pats["pacquiao"].search("Pacquiao spoke")
    assert not pats["lacson"].search("Ping spoke")
    assert not pats["sotto"].search("Tito spoke")


def test_synthetic_training_and_candidate_funnels(tmp_path: Path):
    data_dir = tmp_path / "data"
    res_dir = tmp_path / "results"
    out_dir = tmp_path / "out_report"
    res_dir.mkdir(parents=True)

    # Synthetic training corpus: 6 raw -> 1 dropped -> 5 cleaned -> 3 train, 1 val, 1 test
    raw_rows = [{"Label": "1" if i < 3 else "0", "Content": f"Marcos article text number {i} " * 4} for i in range(6)]
    _write_csv(data_dir / "raw/combined_dataset_clean.csv", raw_rows)
    clean_rows = [{"id": str(i), "text": r["Content"], "label": r["Label"]} for i, r in enumerate(raw_rows[:5])]
    _write_csv(data_dir / "processed/cleaned.csv", clean_rows)
    _write_csv(data_dir / "processed/train.csv", clean_rows[:3])
    _write_csv(data_dir / "processed/val.csv", clean_rows[3:4])
    _write_csv(data_dir / "processed/test.csv", clean_rows[4:5])

    clean_rep = {
        "rows_in": 6,
        "rows_modified_by_basic_cleaning": 2,
        "dropped_too_short": 1,
        "dropped_conflicting_label_duplicates": 0,
        "dropped_duplicates": 0,
        "rows_out": 5,
        "label_counts": {"1": 3, "0": 2},
        "leftover_mojibake_rows": 0,
    }
    (data_dir / "processed/cleaning_report.json").write_text(json.dumps(clean_rep), encoding="utf-8")
    (res_dir / "cleaning_report.json").write_text(json.dumps(clean_rep), encoding="utf-8")

    # Synthetic Taglish candidates: 6 merged (1 no text, 1 outside window, 1 screen drop, 1 english, 2 eligible: 1 link + 1 no-link)
    long_txt = " ".join(["salita"] * 12)
    merged_rows = [
        {"post_id": "p1", "text": "", "platform": "x", "url": "https://x.com/1", "collection date": "2022-03-01", "reactions_count": "", "shares_reposts_count": "", "comments_count": "", "collector": "c", "source_type": "ordinary_user", "all_factcheck_urls": "", "merge_notes": "", "final_label": "SENTINEL_FORBIDDEN"},
        {"post_id": "p2", "text": long_txt, "platform": "x", "url": "https://x.com/2", "collection date": "2021-10-01", "reactions_count": "10", "shares_reposts_count": "2", "comments_count": "1", "collector": "c", "source_type": "ordinary_user", "all_factcheck_urls": "", "merge_notes": "OUTSIDE WINDOW", "final_label": "SENTINEL_FORBIDDEN"},
        {"post_id": "p3", "text": long_txt, "platform": "facebook", "url": "https://fb.com/3", "collection date": "2022-05-01", "reactions_count": "1K", "shares_reposts_count": "50", "comments_count": "5", "collector": "c", "source_type": "unknown", "all_factcheck_urls": "https://fc.org/3", "merge_notes": "", "final_label": "SENTINEL_FORBIDDEN"},
        {"post_id": "p4", "text": long_txt, "platform": "x", "url": "https://x.com/4", "collection date": "2022-05-02", "reactions_count": "20", "shares_reposts_count": "", "comments_count": "", "collector": "c", "source_type": "news_outlet", "all_factcheck_urls": "", "merge_notes": "", "final_label": "SENTINEL_FORBIDDEN"},
        {"post_id": "p5", "text": long_txt, "platform": "x", "url": "https://x.com/5", "collection date": "2022-05-09", "reactions_count": "15", "shares_reposts_count": "3", "comments_count": "2", "collector": "c", "source_type": "ordinary_user", "all_factcheck_urls": "https://fc.org/5", "merge_notes": "", "final_label": "SENTINEL_FORBIDDEN"},
        {"post_id": "p6", "text": long_txt, "platform": "x", "url": "https://x.com/6", "collection date": "2022-05-09", "reactions_count": "", "shares_reposts_count": "", "comments_count": "", "collector": "c", "source_type": "news_outlet", "all_factcheck_urls": "", "merge_notes": "", "final_label": "SENTINEL_FORBIDDEN"},
    ]
    _write_csv(data_dir / "external/merged_for_annotation.csv", merged_rows)
    (data_dir / "external/merged_for_annotation.report.json").write_text(
        json.dumps({"unique_posts": 6, "duplicates_merged": 1, "rejected": {}, "with_factcheck_link": 2}), encoding="utf-8"
    )

    scr_rows = [
        {"post_id": "p1", "screen": "drop", "screen_reasons": "no_text", "language_hint": "unknown"},
        {"post_id": "p2", "screen": "drop", "screen_reasons": "outside_window", "language_hint": "filipino"},
        {"post_id": "p3", "screen": "drop", "screen_reasons": "post_by_factchecker", "language_hint": "filipino"},
        {"post_id": "p4", "screen": "ready", "screen_reasons": "", "language_hint": "english"},
        {"post_id": "p5", "screen": "ready", "screen_reasons": "", "language_hint": "taglish"},
        {"post_id": "p6", "screen": "ready", "screen_reasons": "", "language_hint": "taglish"},
    ]
    _write_csv(data_dir / "external/candidate_screening.csv", scr_rows)

    tab_rows = [
        {"post_id": "p3", "url": "https://fb.com/3", "text": long_txt, "platform": "facebook", "post_date": "2022-05-01", "factcheck_link": "https://fc.org/3", "screen": "drop", "screen_reasons": "post_by_factchecker", "language_hint": "filipino", "language_check": "", "language_pattern": "taglish", "reactions_count": "1K", "shares_reposts_count": "50", "comments_count": "5", "source_type": "unknown", "collector": "c", "factcheck_verdict_hint": "SENTINEL_HINT"},
        {"post_id": "p4", "url": "https://x.com/4", "text": long_txt, "platform": "x", "post_date": "2022-05-02", "factcheck_link": "", "screen": "ready", "screen_reasons": "", "language_hint": "english", "language_check": "english", "language_pattern": "english", "reactions_count": "20", "shares_reposts_count": "", "comments_count": "", "source_type": "news_outlet", "collector": "c", "factcheck_verdict_hint": "SENTINEL_HINT"},
        {"post_id": "p5", "url": "https://x.com/5", "text": long_txt, "platform": "x", "post_date": "2022-05-09", "factcheck_link": "https://fc.org/5", "screen": "ready", "screen_reasons": "", "language_hint": "taglish", "language_check": "taglish", "language_pattern": "taglish", "reactions_count": "15", "shares_reposts_count": "3", "comments_count": "2", "source_type": "ordinary_user", "collector": "c", "factcheck_verdict_hint": "SENTINEL_HINT"},
        {"post_id": "p6", "url": "https://x.com/6", "text": long_txt, "platform": "x", "post_date": "2022-05-09", "factcheck_link": "", "screen": "ready", "screen_reasons": "", "language_hint": "taglish", "language_check": "taglish", "language_pattern": "taglish", "reactions_count": "", "shares_reposts_count": "", "comments_count": "", "source_type": "news_outlet", "collector": "c", "factcheck_verdict_hint": "SENTINEL_HINT"},
    ]
    _write_csv(data_dir / "external/annotation_tab_import.csv", tab_rows)
    (data_dir / "external/annotation_tab_import.report.json").write_text(json.dumps({"rows_in_tab": 4}), encoding="utf-8")
    (data_dir / "external/labeling").mkdir(parents=True, exist_ok=True)
    (data_dir / "external/labeling/batch_report.json").write_text(
        json.dumps({"rows_eligible": 2, "core_rows": 2, "strata_core": {"has_factcheck_link": 1, "no_factcheck_link": 1}}),
        encoding="utf-8",
    )
    (res_dir / "candidate_screening_summary.json").write_text(
        json.dumps({"rows_in": 6, "drop": 3, "ready": 3, "check": 0, "usable_ready_plus_check": 3, "usable_with_factcheck_link": 1}),
        encoding="utf-8",
    )

    outputs = br.run_all(data_dir, res_dir, out_dir)
    tf = json.loads(outputs["training_funnel"].read_text(encoding="utf-8"))
    cf = json.loads(outputs["candidate_funnel"].read_text(encoding="utf-8"))
    cr = json.loads(outputs["collection_routes"].read_text(encoding="utf-8"))
    nr = json.loads(outputs["name_base_rates"].read_text(encoding="utf-8"))

    assert tf["raw"]["n"] == 6
    assert tf["cleaning"]["total_dropped"] == 1
    assert tf["final_cleaned"]["n"] == 5
    assert tf["splits"]["train"]["n"] == 3

    assert cf["stages"]["all_merged_candidates"]["n"] == 6
    assert cf["stages"]["with_text"]["n"] == 5
    assert cf["stages"]["t05_eligible"]["n"] == 2
    assert cf["stages"]["t05_eligible"]["has_factcheck_link"] == 1
    assert cf["stages"]["t05_eligible"]["no_factcheck_link"] == 1
    assert cr["eligible_subset_t05"]["routes"]["without_factcheck_link"]["missing_engagement"]["all_engagement_missing"] == 1

    # Marcos matched in all 3 train rows (all label 1 -> 0 not credible)
    marcos_row = next(r for r in nr["per_candidate"] if r["candidate"] == "marcos")
    assert marcos_row["n_articles"] == 3
    assert marcos_row["n_not_credible"] == 0

    # Ensure forbidden sentinel strings, URLs, and post text never appear in any JSON output
    for out_path in outputs.values():
        raw_json = out_path.read_text(encoding="utf-8")
        assert "SENTINEL_FORBIDDEN" not in raw_json
        assert "SENTINEL_HINT" not in raw_json
        assert "https://x.com" not in raw_json
        assert "https://fc.org" not in raw_json
        assert "salita salita" not in raw_json
