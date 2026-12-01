"""Unit and integration tests for review_pack/build_review_pack.py.

Run:
    python -m unittest review_pack.test_build_review_pack -v
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from review_pack import build_review_pack as brp  # noqa: E402


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _write_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _create_fake_workspace(root: Path, include_ig_predictors: bool = False) -> Path:
    ext = root / "data" / "external"
    taglish = ext / "taglish_final"
    labeling = ext / "labeling"
    ai_dir = labeling / "ai_internal_DO_NOT_SHARE"
    results = root / "results"
    res_tag = results / "taglish"
    dr_out = root / "data_report" / "out"

    # 1. taglish_test.csv (2 rows: 1 credible, 1 not credible)
    _write_csv(
        taglish / "taglish_test.csv",
        [
            "id", "text", "label", "order", "core", "post_id", "url", "platform",
            "post_date", "factcheck_link", "source_type", "source_account",
            "reactions_count", "shares_reposts_count", "comments_count",
            "label_origin", "label_source", "ai_model", "ai_date", "ai_source_file",
            "label_provenance", "run_stamps",
        ],
        [
            {
                "id": "0", "text": "Clean post text credible example one", "label": "1",
                "order": "1", "core": "1", "post_id": "p1", "url": "https://x.com/a/1",
                "platform": "x", "post_date": "2022-04-01", "factcheck_link": "",
                "source_type": "news_outlet", "source_account": "acct1",
                "reactions_count": "10", "shares_reposts_count": "2", "comments_count": "1",
                "label_origin": "ai", "label_source": "https://ev.example/1",
                "ai_model": "FakeModel", "ai_date": "2026-12-01", "ai_source_file": "ai_1.csv",
                "label_provenance": "AI", "run_stamps": "STANDARD",
            },
            {
                "id": "1", "text": "=Leading equals post text false claim", "label": "0",
                "order": "2", "core": "0", "post_id": "p2", "url": "https://fb.com/b/2",
                "platform": "facebook", "post_date": "2022-04-02",
                "factcheck_link": "https://fc.example/2",
                "source_type": "", "source_account": "",
                "reactions_count": "", "shares_reposts_count": "", "comments_count": "",
                "label_origin": "ai", "label_source": "https://fc.example/2",
                "ai_model": "FakeModel", "ai_date": "2026-12-01", "ai_source_file": "ai_1.csv",
                "label_provenance": "AI", "run_stamps": "STANDARD",
            },
        ],
    )
    _write_csv(
        taglish / "taglish_test.rejects.csv",
        ["reason", "post_id", "text", "url", "label_source", "label_provenance", "run_stamps"],
        [
            {
                "reason": "ai_skipped_or_unlabeled", "post_id": "p3",
                "text": "Opinion only post text", "url": "https://x.com/c/3",
                "label_source": "", "label_provenance": "AI", "run_stamps": "STANDARD",
            }
        ],
    )
    _write_json(
        taglish / "taglish_test.report.json",
        {
            "inputs": {"ai_csvs": [str(ai_dir / "ai_1.csv")]},
            "total_ai_rows_read": 3,
            "unique_ai_post_ids": 3,
            "pre_filter_rejects": {"ai_skipped_or_unlabeled": 1},
            "rows_out": 2,
            "label_counts": {"0_not_credible": 1, "1_credible": 1},
            "t03_guard": {"passed": True},
        },
    )
    _write_json(taglish / "agreement.json", {"status": "no_human_files", "note": "Human verification pending."})

    # 2. batch, removals, ai_1, import, screening, merged, language_check
    _write_csv(
        labeling / "batch.csv",
        ["order", "core", "post_id", "url", "text", "platform", "post_date", "factcheck_link"],
        [
            {"order": "1", "core": "1", "post_id": "p1", "url": "https://x.com/a/1", "text": "Clean post text credible example one", "platform": "x", "post_date": "2022-04-01", "factcheck_link": ""},
            {"order": "2", "core": "0", "post_id": "p2", "url": "https://fb.com/b/2", "text": "=Leading equals post text false claim", "platform": "facebook", "post_date": "2022-04-02", "factcheck_link": "https://fc.example/2"},
            {"order": "3", "core": "1", "post_id": "p3", "url": "https://x.com/c/3", "text": "Opinion only post text", "platform": "x", "post_date": "2022-04-03", "factcheck_link": ""},
        ],
    )
    _write_json(labeling / "batch_report.json", {"rows_in": 4, "rows_eligible": 3, "rows_excluded": 1, "excluded_counts": {"language_english": 1}, "core_rows": 2, "spare_rows": 1})
    _write_csv(
        labeling / "text_removals.csv",
        ["order", "post_id", "remove_text", "reason"],
        [{"order": "2", "post_id": "p2", "remove_text": "(translated)", "reason": "added English translation"}],
    )
    _write_csv(
        ai_dir / "ai_1.csv",
        [
            "post_id", "order", "ai_label", "ai_evidence_url", "ai_evidence_quote",
            "ai_claim_checked", "ai_reason", "ai_confidence", "post_page_opened",
            "evidence_opened", "skip_reason", "ai_model", "ai_date",
        ],
        [
            {"post_id": "p1", "order": "1", "ai_label": "1", "ai_evidence_url": "https://ev.example/1", "ai_evidence_quote": "verified official report quote", "ai_claim_checked": "claim 1", "ai_reason": "matches report", "ai_confidence": "high", "post_page_opened": "yes", "evidence_opened": "yes", "skip_reason": "", "ai_model": "FakeModel", "ai_date": "2026-12-01"},
            {"post_id": "p2", "order": "2", "ai_label": "0", "ai_evidence_url": "https://fc.example/2", "ai_evidence_quote": "claim is false", "ai_claim_checked": "claim 2", "ai_reason": "debunked", "ai_confidence": "high", "post_page_opened": "yes", "evidence_opened": "yes", "skip_reason": "", "ai_model": "FakeModel", "ai_date": "2026-12-01"},
            {"post_id": "p3", "order": "3", "ai_label": "skip", "ai_evidence_url": "", "ai_evidence_quote": "", "ai_claim_checked": "opinion", "ai_reason": "no checkable claim", "ai_confidence": "high", "post_page_opened": "yes", "evidence_opened": "no", "skip_reason": "opinion or no claim", "ai_model": "FakeModel", "ai_date": "2026-12-01"},
        ],
    )
    _write_csv(
        ext / "annotation_tab_import.csv",
        ["post_id", "url", "text", "platform", "post_date", "screen", "screen_reasons", "language_hint", "language_check", "annotator_notes", "merge_notes", "source_type", "source_account", "reactions_count", "shares_reposts_count", "comments_count"],
        [
            {"post_id": "p1", "url": "https://x.com/a/1", "text": "Clean post text credible example one", "platform": "x", "post_date": "2022-04-01", "screen": "ready", "screen_reasons": "", "language_hint": "taglish", "language_check": "", "annotator_notes": "", "merge_notes": "", "source_type": "news_outlet", "source_account": "acct1", "reactions_count": "10", "shares_reposts_count": "2", "comments_count": "1"},
            {"post_id": "p2", "url": "https://fb.com/b/2", "text": "=Leading equals post text false claim", "platform": "facebook", "post_date": "2022-04-02", "screen": "check", "screen_reasons": "no_election_terms_found", "language_hint": "filipino", "language_check": "", "annotator_notes": "", "merge_notes": "note2", "source_type": "", "source_account": "", "reactions_count": "", "shares_reposts_count": "", "comments_count": ""},
            {"post_id": "p3", "url": "https://x.com/c/3", "text": "Opinion only post text", "platform": "x", "post_date": "2022-04-03", "screen": "ready", "screen_reasons": "", "language_hint": "taglish", "language_check": "", "annotator_notes": "", "merge_notes": "", "source_type": "ordinary_user", "source_account": "u3", "reactions_count": "", "shares_reposts_count": "", "comments_count": ""},
            {"post_id": "p4", "url": "https://x.com/d/4", "text": "Pure English post excluded from batch here", "platform": "x", "post_date": "2022-04-04", "screen": "ready", "screen_reasons": "", "language_hint": "english", "language_check": "english", "annotator_notes": "", "merge_notes": "", "source_type": "ordinary_user", "source_account": "u4", "reactions_count": "", "shares_reposts_count": "", "comments_count": ""},
        ],
    )
    _write_csv(
        ext / "candidate_screening.csv",
        ["post_id", "words", "language_hint", "screen", "screen_reasons"],
        [
            {"post_id": "p1", "words": "6", "language_hint": "taglish", "screen": "ready", "screen_reasons": ""},
            {"post_id": "p2", "words": "6", "language_hint": "filipino", "screen": "check", "screen_reasons": "no_election_terms_found"},
            {"post_id": "p3", "words": "4", "language_hint": "taglish", "screen": "ready", "screen_reasons": ""},
            {"post_id": "p4", "words": "7", "language_hint": "english", "screen": "ready", "screen_reasons": ""},
            {"post_id": "p5", "words": "0", "language_hint": "unknown", "screen": "drop", "screen_reasons": "no_text"},
        ],
    )
    _write_csv(
        ext / "merged_for_annotation.csv",
        ["post_id", "text", "platform", "url", "collection date", "merge_notes"],
        [
            {"post_id": "p1", "text": "Clean post text credible example one", "platform": "x", "url": "https://x.com/a/1", "collection date": "2022-04-01", "merge_notes": ""},
            {"post_id": "p2", "text": "=Leading equals post text false claim", "platform": "facebook", "url": "https://fb.com/b/2", "collection date": "2022-04-02", "merge_notes": "note2"},
            {"post_id": "p3", "text": "Opinion only post text", "platform": "x", "url": "https://x.com/c/3", "collection date": "2022-04-03", "merge_notes": ""},
            {"post_id": "p4", "text": "Pure English post excluded from batch here", "platform": "x", "url": "https://x.com/d/4", "collection date": "2022-04-04", "merge_notes": ""},
            {"post_id": "p5", "text": "", "platform": "x", "url": "https://x.com/e/5", "collection date": "2022-04-05", "merge_notes": ""},
        ],
    )
    _write_csv(
        ext / "merged_for_annotation.rejects.csv",
        ["reason", "source", "url", "date", "rating", "evidence_url"],
        [{"reason": "page_or_profile_not_a_post", "source": "s1", "url": "https://fb.com/profile", "date": "2022-04-01", "rating": "", "evidence_url": ""}],
    )
    _write_json(ext / "merged_for_annotation.report.json", {"unique_posts": 5, "with_text": 4, "needs_text": 1, "duplicates_merged": 0, "rejected": {"page_or_profile_not_a_post": 1}})
    _write_csv(ext / "language_check.csv", ["post_id", "url", "language_check", "note"], [{"post_id": "p4", "url": "https://x.com/d/4", "language_check": "english", "note": "checked english"}])

    # 3. Predictions & metrics (all 4 models)
    for m in brp.MODELS_ORDER:
        pred_rows = [
            {"id": "0", "y_true": "1", "y_pred": "1", "prob_credible": "0.9", **({"prob_credible_calibrated": "0.85"} if m != "baseline-tfidf" else {})},
            {"id": "1", "y_true": "0", "y_pred": "0", "prob_credible": "0.2", **({"prob_credible_calibrated": "0.25"} if m != "baseline-tfidf" else {})},
        ]
        _write_csv(taglish / m / "external_predictions.csv", list(pred_rows[0].keys()), pred_rows)
        _write_json(
            res_tag / m / "external_metrics.json",
            {
                "accuracy": 1.0, "precision_not_credible": 1.0, "recall_not_credible": 1.0,
                "f1_not_credible": 1.0, "macro_f1": 1.0, "weighted_f1": 1.0,
                "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": [[1, 0], [0, 1]],
                "n": 2, "model": m,
            },
        )
        _write_json(
            results / m / "metrics.json",
            {
                "accuracy": 0.9, "precision_not_credible": 0.9, "recall_not_credible": 0.9,
                "f1_not_credible": 0.9, "macro_f1": 0.9, "weighted_f1": 0.9,
                "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": [[5, 1], [1, 3]],
                "n": 10, "model": m,
            },
        )

    _write_json(res_tag / "external_bootstrap_ci.json", {
        "n": 2, "resamples": 100,
        "per_model": {m: {"accuracy": 1.0, "accuracy_ci95": [0.5, 1.0], "f1_not_credible_ci95": [0.5, 1.0], "weighted_f1_ci95": [0.5, 1.0]} for m in brp.MODELS_ORDER},
        "paired_accuracy_difference": {"roberta-tagalog minus mbert": {"mean": 0.0, "ci95": [0.0, 0.0], "ci_excludes_zero": False}},
    })
    _write_json(res_tag / "external_mcnemar_holm.json", {
        "n": 2, "tests": [{"pair": "roberta-tagalog vs mbert", "b": 0, "c": 0, "p": 1.0, "family": True, "p_holm": 1.0, "significant_holm_0.05": False}],
    })
    _write_json(res_tag / "external_length_bins.json", {
        "models": {"roberta-tagalog": {"all_posts": {"n": 2, "n_credible": 1, "n_not_credible": 1, "accuracy": 1.0, "accuracy_95ci_wilson": [0.3, 1.0], "credible_called_not_credible": 0.0, "not_credible_recall": 1.0}}},
    })
    _write_json(res_tag / "external_confidence_check.json", {
        "models": {"roberta-tagalog": {"n": 2, "errors": 0, "median_confidence_when_wrong": None, "median_confidence_when_right": 0.9, "errors_with_confidence_at_least_0.90": 0, "errors_with_confidence_at_least_0.99": 0, "calibrated": {"T": 1.5, "n": 2, "errors": 0, "median_confidence_when_wrong": None, "median_confidence_when_right": 0.85, "errors_with_confidence_at_least_0.90": 0, "errors_with_confidence_at_least_0.99": 0}}},
    })

    # 4. Ranking, Faithfulness, Scorecard, Data Report, Internal Probes
    _write_json(res_tag / "predictors" / "ranking.json", {
        "models": {
            "M1_content": {
                "status": "fitted", "counts": {"n": 2},
                "metrics": {"roc_auc": 0.75, "roc_auc_fold_sd": 0.1, "brier": 0.2, "log_loss": 0.5, "accuracy": 0.8},
                "ranking": [{"rank": 1, "feature": "tl_ratio", "importance_auc_drop": 0.1, "importance_ci95": [0.0, 0.2], "top5_share": 1.0, "odds_ratios": {"scale": "per 1 SD", "odds_ratio": 0.8, "ci95": [0.5, 1.1]}}],
            },
        },
        "label_shuffle_tests": {"M1_content": {"p_value": 0.04}},
        "block_comparisons": [{"comparison": "M3 minus M1", "row_scope": "all_rows", "observed_auc_diff": 0.2, "bootstrap_mean_diff": 0.2, "ci95": [0.1, 0.3], "ci_excludes_zero": True}],
        "collection_route_check": {
            "label_counts_per_route": {"with_factcheck_link": {"n": 1, "n_not_credible": 1, "n_credible": 0, "share_not_credible": 1.0, "n_missing_any_engagement": 1, "platform_counts": {"facebook": 1}, "source_type_counts": {"unknown": 1}}},
            "predicting_route": {"content": {"status": "fitted", "counts": {"n": 2}, "metrics": {"roc_auc": 0.6, "roc_auc_fold_sd": 0.1, "brier": 0.2, "log_loss": 0.6, "accuracy": 0.5}}},
        },
    })
    _write_json(results / "faithfulness" / "faithfulness.json", {
        "models": {
            "roberta-tagalog": {
                "faithfulness": {"overall": {"n": 2, "by_k": {"10%": {"comprehensiveness": {"top": {"drop": {"mean": 0.1, "ci95": [0.0, 0.2]}, "flip_rate": {"mean": 0.1, "ci95": [0.0, 0.2]}}}}}}},
                "category_enrichment": {"emphasis": {"word_count": 3, "post_freq": 2, "share_of_abs_attr": 0.2, "share_of_words": 0.1, "enrichment": 2.0, "enrichment_ci95": [1.1, 3.0], "signed_mean_attr": 0.3, "signed_mean_attr_ci95": [0.1, 0.5]}},
                "name_swap": {"n_matched_in_truncated": 1, "overall": {"n": 1, "mask": {"flip_rate": {"mean": 0.0, "ci95": [0.0, 0.0]}}, "swap": {"flip_rate": {"mean": 0.0, "ci95": [0.0, 0.0]}}}, "per_candidate": {"marcos": {"n": 1, "too_small": True, "mask": {"flip_rate": {"mean": 0.0, "ci95": [0.0, 0.0]}}}}},
                "top_words_not_credible": {"toward_not_credible": [{"word": "peke", "sum_attr": 1.2, "mean_attr": 0.6, "doc_freq": 2}]},
            }
        }
    })
    _write_json(res_tag / "scorecard" / "scorecard.json", {
        "rows": [{
            "category": "emphasis", "taglish_n": 2, "taglish_share": 0.5,
            "taglish_rank_per_model": {"roberta-tagalog": 1},
            "taglish_excess_abs_per_model": {"roberta-tagalog": 0.1},
            "taglish_excess_abs_ci95_per_model": {"roberta-tagalog": [0.01, 0.2]},
            "taglish_excess_signed_per_model": {"roberta-tagalog": 0.05},
            "taglish_excess_flip_per_model": {"roberta-tagalog": 0.1},
            "taglish_consensus_median_rank": 1.0, "taglish_consensus_order": 1,
            "training_corpus_rank": 2, "training_corpus_auc_drop": 0.02,
        }]
    })
    if include_ig_predictors:
        _write_json(res_tag / "ig_predictors" / "top_words.json", {"roberta-tagalog": [{"word": "scam", "mean_attr": 0.42, "doc_freq": 5}]})

    _write_json(dr_out / "candidate_funnel.json", {"stages": {"screening_csv": {"n_usable": 3, "ready": 2, "check": 1, "dropped": 2}, "annotation_tab_import": {"n_in_tab": 4, "left_out_no_text": 1, "left_out_outside_window": 0}}})
    _write_json(dr_out / "training_funnel.json", {"raw": {"n": 100, "credible_1": 60, "not_credible_0": 40}, "cleaning": {"total_dropped": 2, "drops_by_reason": {"dup": 2}}, "final_cleaned": {"n": 98, "credible_1": 59, "not_credible_0": 39}, "splits": {"train": {"n": 70, "credible_1": 42, "not_credible_0": 28}, "val": {"n": 18, "credible_1": 11, "not_credible_0": 7}, "test": {"n": 10, "credible_1": 6, "not_credible_0": 4}}})

    _write_json(results / "bootstrap_ci.json", {"n_test": 10, "per_model": {"roberta-tagalog": {"accuracy_ci95": [0.7, 1.0], "weighted_f1_ci95": [0.7, 1.0]}}, "paired_accuracy_difference": {}})
    _write_json(results / "leakage_probe.json", {"majority_class_accuracy": 0.6, "full_text": {"accuracy": 0.9, "macro_f1": 0.89}})
    _write_json(results / "domain_shift.json", {"n_internal_rows": 10, "models": {"roberta-tagalog": {"length": {"first_15_words": {"accuracy": 0.7, "credible_called_not_credible": 0.2, "not_credible_recall": 0.9, "mean_p_not_credible": 0.5}}, "links": {}}}})
    _write_json(results / "calibration_report.json", {"models": {"roberta-tagalog": {"n_test": 10, "before": {"T": 1.0, "ece_15_bins": 0.05, "nll": 0.2}, "after": {"T": 1.8, "ece_15_bins": 0.02, "nll": 0.15}}}})
    _write_json(results / "fit_diagnosis.json", {"roberta-tagalog": {"best_epoch": 2, "gap_at_best": 0.05, "gap_at_last": 0.2, "notes": ["ok"]}})

    return root


class ReviewPackTests(unittest.TestCase):
    def test_build_pack_from_tiny_fake_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_root = _create_fake_workspace(tmp_path / "repo", include_ig_predictors=False)
            out_dir = tmp_path / "out"
            args = brp.parse_args(["--data-root", str(fake_root), "--out-dir", str(out_dir), "--build-date", "2026-12-02T00:00:00Z"])
            paths = brp.resolve_paths(args)
            summary = brp.build_pack(paths, out_dir, build_date="2026-12-02T00:00:00Z", command_str="test_cmd")

            xlsx_path = Path(summary["xlsx_path"])
            self.assertTrue(xlsx_path.exists())
            wb = openpyxl.load_workbook(xlsx_path)
            self.assertEqual(tuple(wb.sheetnames), brp.SHEET_ORDER)

            # Check every CSV exists with UTF-8 BOM
            for sname in brp.SHEET_ORDER:
                csv_p = out_dir / f"{sname}.csv"
                self.assertTrue(csv_p.exists(), f"Missing CSV {csv_p}")
                self.assertTrue(csv_p.read_bytes().startswith(b"\xef\xbb\xbf"), f"{sname}.csv missing UTF-8 BOM")

            # Check README privacy banner
            ws_readme = wb["README"]
            self.assertEqual(ws_readme.freeze_panes, "A2")
            self.assertEqual(ws_readme["C2"].value, brp.PRIVATE_BANNER)

            # Check TEST_SET counts and joined AI fields
            ws_ts = wb["TEST_SET"]
            ts_headers = [c.value for c in ws_ts[1]]
            self.assertEqual(ws_ts.max_row - 1, 2)
            for col in ("order", "post_id", "batch", "text", "label", "label_name", "evidence_url", "evidence_quote", "ai_confidence", "collection_route_factcheck_link", "source"):
                self.assertIn(col, ts_headers)
            lbl_idx = ts_headers.index("label") + 1
            labels = [ws_ts.cell(row=r, column=lbl_idx).value for r in (2, 3)]
            self.assertEqual(labels, [1, 0])
            # Leading '=' text should be stored as string, not formula error
            text_idx = ts_headers.index("text") + 1
            self.assertEqual(ws_ts.cell(row=3, column=text_idx).value, "=Leading equals post text false claim")

            # Check NOT_LABELLED covers eligible_unlabelled, excluded_from_batch, excluded_before_tab, rejected_before_merge
            ws_nl = wb["NOT_LABELLED"]
            nl_stages = {ws_nl.cell(row=r, column=1).value for r in range(2, ws_nl.max_row + 1)}
            self.assertEqual(nl_stages, {"eligible_unlabelled", "excluded_from_batch", "excluded_before_tab", "rejected_before_merge"})

            # Check PREDICTIONS P(not credible) = 1 - prob_credible
            ws_pr = wb["PREDICTIONS"]
            pr_headers = [c.value for c in ws_pr[1]]
            p_raw_idx = pr_headers.index("roberta_tagalog_p_not_credible_raw") + 1
            p_cal_idx = pr_headers.index("roberta_tagalog_p_not_credible_calibrated") + 1
            corr_idx = pr_headers.index("roberta_tagalog_correct") + 1
            self.assertAlmostEqual(float(ws_pr.cell(row=2, column=p_raw_idx).value), 0.1, places=5)
            self.assertAlmostEqual(float(ws_pr.cell(row=2, column=p_cal_idx).value), 0.15, places=5)
            self.assertEqual(ws_pr.cell(row=2, column=corr_idx).value, "yes")

            # Check VERIFY_FULL dropdowns & empty human columns
            ws_vf = wb["VERIFY_FULL"]
            vf_headers = [c.value for c in ws_vf[1]]
            for hc in ("human_label_1", "human_label_2", "agree", "notes"):
                self.assertIn(hc, vf_headers)
                c_idx = vf_headers.index(hc) + 1
                self.assertIsNone(ws_vf.cell(row=2, column=c_idx).value)
            self.assertGreaterEqual(len(ws_vf.data_validations.dataValidation), 1)
            self.assertEqual(ws_vf.data_validations.dataValidation[0].formula1, '"1,0,skip"')

            # Check VERIFY_BLIND has NO AI columns and has dropdowns
            ws_vb = wb["VERIFY_BLIND"]
            vb_headers = [str(c.value) for c in ws_vb[1]]
            for h in vb_headers:
                h_low = h.lower()
                self.assertNotIn(h_low, ("label", "label_name"))
                for forbidden in brp.VERIFY_BLIND_FORBIDDEN_SUBSTRINGS:
                    self.assertNotIn(forbidden, h_low, f"Forbidden column {h} in VERIFY_BLIND")
            self.assertGreaterEqual(len(ws_vb.data_validations.dataValidation), 1)

    def test_optional_ig_predictors_loaded_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_root = _create_fake_workspace(tmp_path / "repo", include_ig_predictors=True)
            out_dir = tmp_path / "out"
            args = brp.parse_args(["--data-root", str(fake_root), "--out-dir", str(out_dir)])
            brp.build_pack(brp.resolve_paths(args), out_dir)
            wb = openpyxl.load_workbook(out_dir / "review_pack.xlsx")
            ws_ig = wb["IG_AND_AUDITS"]
            sections = {ws_ig.cell(row=r, column=1).value for r in range(2, ws_ig.max_row + 1)}
            self.assertIn("ig_predictors_top_words", sections)
            self.assertIn("ig_faithfulness", sections)
            self.assertIn("scorecard_consensus", sections)


if __name__ == "__main__":
    unittest.main()
