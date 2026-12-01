"""Unit tests for figures_paper helpers and src/make_figures.py Taglish CM fix."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures_paper"))
sys.path.insert(0, str(ROOT / "src"))

import auc_analysis  # noqa: E402
import make_paper_figures as mpf  # noqa: E402


class TestAucHelpers(unittest.TestCase):
    def test_precision_at_k_hand_computed(self) -> None:
        # Sorted descending by score: indices 0 (1), 1 (0), 2 (1), 3 (1), 4 (0)
        y_pos = np.array([1, 0, 1, 1, 0])
        scores = np.array([0.95, 0.85, 0.75, 0.65, 0.10])
        p2 = auc_analysis.compute_precision_at_k(y_pos, scores, 2)
        self.assertEqual(p2["tp"], 1)
        self.assertAlmostEqual(p2["precision"], 0.5)
        p4 = auc_analysis.compute_precision_at_k(y_pos, scores, 4)
        self.assertEqual(p4["tp"], 3)
        self.assertAlmostEqual(p4["precision"], 0.75)
        p10 = auc_analysis.compute_precision_at_k(y_pos, scores, 10)
        self.assertIsNone(p10["precision"])

    def test_evaluate_route_subset_guard(self) -> None:
        n = 40
        y_pos = np.array([1] * 10 + [0] * 30)
        scores = {"roberta-tagalog": np.linspace(0.9, 0.1, n)}
        mask = np.ones(n, dtype=bool)
        res = auc_analysis.evaluate_route_subset("route_a", mask, y_pos, scores, resamples=50, seed=42, min_class=30)
        self.assertEqual(res["status"], "not enough data")
        self.assertEqual(res["roc_auc"], "not enough data")

        # Larger subset >= 30 per class
        y_big = np.array([1] * 35 + [0] * 35)
        scores_big = {"roberta-tagalog": np.linspace(0.9, 0.1, 70)}
        res_ok = auc_analysis.evaluate_route_subset("route_b", np.ones(70, dtype=bool), y_big, scores_big, resamples=40, seed=42, min_class=30)
        self.assertEqual(res_ok["status"], "evaluated")
        self.assertAlmostEqual(res_ok["per_model"]["roberta-tagalog"]["roc_auc"], 1.0)

    def test_analyze_predictions_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            pdir = Path(d)
            n = 24
            # 12 not credible (0), 12 credible (1)
            labels = [0 if i < 12 else 1 for i in range(n)]
            with open(pdir / "taglish_test.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "label", "factcheck_link"])
                w.writeheader()
                for i, lbl in enumerate(labels):
                    w.writerow({"id": f"p{i}", "label": lbl, "factcheck_link": "https://tsek.ph/x" if i % 2 == 0 else ""})

            for m in auc_analysis.MODELS:
                (pdir / m).mkdir()
                with open(pdir / m / "external_predictions.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["id", "y_true", "y_pred", "prob_credible"])
                    w.writeheader()
                    for i, lbl in enumerate(labels):
                        # Lower prob_credible (= higher P(not credible)) for label 0
                        p_cr = 0.15 if lbl == 0 else 0.85
                        w.writerow({"id": f"p{i}", "y_true": lbl, "y_pred": 0, "prob_credible": p_cr})

            rep = auc_analysis.analyze_predictions(pdir, resamples=50, seed=42)
            self.assertEqual(rep["n"], n)
            self.assertEqual(rep["n_not_credible"], 12)
            self.assertEqual(rep["n_credible"], 12)
            for m in auc_analysis.MODELS:
                self.assertAlmostEqual(rep["per_model"][m]["roc_auc"], 1.0)
                self.assertAlmostEqual(rep["per_model"][m]["precision_at_10"], 1.0)
            self.assertEqual(rep["within_route"]["with_factcheck_link"]["roc_auc"], "not enough data")
            md = auc_analysis.render_auc_markdown(rep)
            self.assertIn("0.5 threshold", md)


class TestPaperFigureHelpers(unittest.TestCase):
    def test_fmt_or_label(self) -> None:
        self.assertEqual(mpf._fmt_or_label({"odds_ratio": 0.818, "ci95": [0.454, 0.979]}), "OR 0.82* [0.45, 0.98]")
        self.assertEqual(mpf._fmt_or_label({"odds_ratio": 1.076, "ci95": [0.666, 1.624]}), "OR 1.08 [0.67, 1.62]")
        cat_one = {"reference": "x", "levels": {"facebook": {"odds_ratio": 2.14, "ci95": [0.56, 10.57]}}}
        self.assertEqual(mpf._fmt_or_label(cat_one), "OR 2.14 (facebook vs x)")
        cat_multi = {
            "reference": "unknown",
            "levels": {
                "news_outlet": {"odds_ratio": 0.025, "ci95": [0.002, 0.12]},
                "ordinary_user": {"odds_ratio": 0.074, "ci95": [0.005, 0.25]},
            },
        }
        self.assertEqual(mpf._fmt_or_label(cat_multi), "OR 0.03-0.07* (vs unknown)")

    def test_load_taglish_cm_orientation(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tdir = Path(d) / "taglish"
            pdir = Path(d) / "preds"
            (tdir / "mbert").mkdir(parents=True)
            # tn=5, fp=113, fn=2, tp=32
            (tdir / "mbert" / "external_metrics.json").write_text(
                json.dumps({"n": 152, "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": [[5, 113], [2, 32]]}),
                encoding="utf-8",
            )
            mat, n = mpf._load_taglish_cm("mbert", tdir, pdir)
            self.assertEqual(n, 152)
            # Row 0 (true NC): [TP=32, FN=2]; Row 1 (true Cred): [FP=113, TN=5]
            np.testing.assert_array_equal(mat, np.array([[32, 2], [113, 5]]))

    def test_optional_figures_skip_and_render(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            res = base / "results"
            tag = base / "taglish"
            out = base / "out"
            done, skipped = [], []
            mpf.fig_12_taglish_ig_top_words(tag, out, done, skipped)
            mpf.fig_13_internal_name_swap(res, out, done, skipped)
            self.assertEqual(skipped, ["fig_12_taglish_ig_top_words", "fig_13_internal_name_swap"])

            # Now populate synthetic optional files and verify rendering
            (tag / "ig_predictors").mkdir(parents=True)
            (tag / "ig_predictors" / "ig_top_tokens.json").write_text(
                json.dumps({
                    "top_tokens": {
                        m: {"n_posts": 20, "toward_not_credible": [{"word": f"w{i}", "sum_attr": 1.0 - 0.1 * i} for i in range(5)]}
                        for m in mpf.TRANSFORMERS
                    }
                }),
                encoding="utf-8",
            )
            (res / "name_audit").mkdir(parents=True)
            (res / "name_audit" / "perturbation_audit.json").write_text(
                json.dumps({
                    "models": {
                        m: {
                            "overall": {
                                "n": 50,
                                "mask": {"share_flipped": {"mean": 0.04, "ci95": [0.01, 0.08]}},
                                "swap": {"share_flipped": {"mean": 0.10, "ci95": [0.03, 0.18]}},
                                "control": {"share_flipped": {"mean": 0.01, "ci95": [0.00, 0.03]}},
                            }
                        }
                        for m in mpf.TRANSFORMERS
                    }
                }),
                encoding="utf-8",
            )
            done2, skipped2 = [], []
            mpf.fig_12_taglish_ig_top_words(tag, out, done2, skipped2)
            mpf.fig_13_internal_name_swap(res, out, done2, skipped2)
            self.assertEqual(done2, ["fig_12_taglish_ig_top_words", "fig_13_internal_name_swap"])
            self.assertTrue((out / "fig_12_taglish_ig_top_words.png").exists())
            self.assertTrue((out / "fig_13_internal_name_swap.png").exists())


class TestSrcMakeFiguresTaglishCM(unittest.TestCase):
    def test_fig_b_taglish_all_four_panels(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            # Replicate the exact trap: baseline-tfidf has a leftover internal test_predictions.csv,
            # while all 4 models have Taglish external_metrics.json.
            for m in ["roberta-tagalog", "mbert", "xlmr", "baseline-tfidf"]:
                (res / m).mkdir(parents=True)
                (res / m / "external_metrics.json").write_text(
                    json.dumps({"n": 20, "confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": [[2, 8], [1, 9]]}),
                    encoding="utf-8",
                )
            with open(res / "baseline-tfidf" / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "y_true", "y_pred", "prob_credible"])
                w.writeheader()
                w.writerow({"id": "0", "y_true": 0, "y_pred": 0, "prob_credible": 0.1})

            proc = subprocess.run(
                [sys.executable, str(ROOT / "src" / "make_figures.py"), "--results", str(res)],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            self.assertIn("fig_b_confusion_matrices", proc.stdout)
            self.assertNotIn("no predictions for", proc.stdout)
            self.assertTrue((res / "figures" / "fig_b_confusion_matrices.png").exists())


if __name__ == "__main__":
    unittest.main()
