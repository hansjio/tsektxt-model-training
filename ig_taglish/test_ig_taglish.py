"""Unit and end-to-end synthetic tests for `ig_taglish` (offline, no real posts)."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ig_taglish.predictors_analysis import (  # noqa: E402
    CATEGORIES_6,
    aggregate_group_lists,
    analyze_all,
    bootstrap_primary_stability,
    build_paper_block,
    post_filtered_weights,
)


def _make_rec(
    post_id: str,
    pred_label: int,
    word_attrs: list[tuple[str, str, float]],
    *,
    converged: bool = True,
) -> dict:
    return {
        "id": post_id,
        "label": pred_label,
        "platform": "x",
        "pred_label": pred_label,
        "pred_name": "not_credible" if pred_label == 0 else "credible",
        "prob_credible": 0.2 if pred_label == 0 else 0.8,
        "prob_not_credible": 0.8 if pred_label == 0 else 0.2,
        "truncated": False,
        "words": [{"word": raw, "norm": norm, "attr": float(attr)} for raw, norm, attr in word_attrs],
        "completeness": {
            "sum_attributions": sum(a for _, _, a in word_attrs),
            "f_input": 1.0,
            "f_baseline": 0.0,
            "logit_diff": 1.0,
            "abs_error": 0.01 if converged else 0.2,
            "rel_error": 0.01 if converged else 0.2,
            "n_steps": 100 if converged else 800,
            "n_steps_start": 100,
            "tolerance": 0.05,
            "converged": converged,
        },
    }


class TestIGTaglish(unittest.TestCase):
    def test_normalization_drops_mentions_urls_and_separates_punctuation(self):
        rec = _make_rec(
            "0",
            0,
            [
                ("@user1", "user1", 4.0),
                ("https://t.co/abc", "https://t.co/abc", 2.0),
                (",", ",", 2.0),
                ("Marcos", "marcos", 1.5),
                ("totoo", "totoo", -0.5),
            ],
        )
        # Total |attr| across all words = 4 + 2 + 2 + 1.5 + 0.5 = 10.0
        w_filt, n_drop = post_filtered_weights(rec, drop_non_alnum=True)
        self.assertEqual(n_drop, 2)
        self.assertEqual(set(w_filt), {"marcos", "totoo"})
        self.assertAlmostEqual(w_filt["marcos"], 0.15)
        self.assertAlmostEqual(w_filt["totoo"], -0.05)

        recs = [rec for _ in range(3)]
        grp = aggregate_group_lists(recs, min_df=3, top_k=20)
        self.assertEqual([r["word"] for r in grp["toward_not_credible"]], ["marcos"])
        self.assertEqual([r["word"] for r in grp["toward_not_credible_unfiltered"]], [",", "marcos"])
        self.assertEqual([r["word"] for r in grp["toward_credible"]], ["totoo"])
        self.assertEqual(grp["dropped_mention_or_url_occurrences"], 6)
        self.assertEqual(grp["dropped_non_alnum_words_ge_min_df"], 1)

    def test_min_df_and_bootstrap_stability(self):
        recs = [
            _make_rec("0", 0, [("fake", "fake", 2.0), ("marcos", "marcos", 1.0), ("rareword", "rareword", 5.0)]),
            _make_rec("1", 0, [("fake", "fake", 2.0), ("marcos", "marcos", 1.0), ("rareword", "rareword", 5.0)]),
            _make_rec("2", 0, [("fake", "fake", 2.0), ("marcos", "marcos", 1.0)]),
            _make_rec("3", 0, [("fake", "fake", 2.0), ("ang", "ang", 0.5)]),
        ]
        grp = aggregate_group_lists(recs, min_df=3, top_k=20)
        words = [r["word"] for r in grp["toward_not_credible"]]
        self.assertEqual(words, ["fake", "marcos"])  # rareword df=2 < 3; ang df=1 < 3
        boot = bootstrap_primary_stability(recs, words, n_bootstrap=50, seed=42, min_df=3, top_k=20)
        self.assertGreater(boot["fake"]["share"], 0.8)
        self.assertGreaterEqual(boot["marcos"]["share"], 0.0)
        self.assertLessEqual(boot["marcos"]["share"], 1.0)

    def test_end_to_end_outputs_no_post_text_or_ids_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_csv = tmp_path / "taglish_test.csv"
            out_dir = tmp_path / "out"
            cat_csv = tmp_path / "word_categories.csv"

            rows = []
            recs_base = []
            for i in range(6):
                txt = (
                    f"SECRET_POST_TEXT_{i} @privuser{i} https://example.com/{i} "
                    "Marcos fake news #Halalan2022 eleksyon ang"
                )
                rows.append(
                    {
                        "id": str(i),
                        "text": txt,
                        "label": 0 if i < 3 else 1,
                        "platform": "x" if i % 2 == 0 else "facebook",
                        "post_id": f"SECRET_PID_{i}",
                        "url": f"https://x.com/{i}",
                    }
                )
                recs_base.append(
                    _make_rec(
                        str(i),
                        0 if i < 5 else 1,
                        [
                            (f"SECRET_POST_TEXT_{i}", f"secret_post_text_{i}", 0.1),
                            (f"@privuser{i}", f"privuser{i}", 2.0),
                            ("Marcos", "marcos", 1.5 if i < 5 else -0.5),
                            ("fake", "fake", 1.2 if i < 5 else -0.2),
                            ("eleksyon", "eleksyon", 0.8 if i < 5 else -0.3),
                            ("ang", "ang", 0.4),
                            ("#Halalan2022", "halalan2022", 0.7 if i < 5 else -0.1),
                            (",", ",", 0.9),
                        ],
                    )
                )
            pd.DataFrame(rows).to_csv(test_csv, index=False)
            recs_by_model = {m: recs_base for m in ("roberta-tagalog", "mbert", "xlmr")}

            p1 = analyze_all(
                recs_by_model,
                csv_path=test_csv,
                import_csv_path=None,
                out_dir=out_dir,
                categories_csv_path=cat_csv,
                n_bootstrap=40,
                seed=42,
                check_external_metrics=False,
            )
            json_1 = (out_dir / "ig_predictors.json").read_text(encoding="utf-8")

            analyze_all(
                recs_by_model,
                csv_path=test_csv,
                import_csv_path=None,
                out_dir=out_dir,
                categories_csv_path=cat_csv,
                n_bootstrap=40,
                seed=42,
                check_external_metrics=False,
            )
            json_2 = (out_dir / "ig_predictors.json").read_text(encoding="utf-8")
            self.assertEqual(json_1, json_2)

            md_text = (out_dir / "ig_predictors.md").read_text(encoding="utf-8")
            paper_text = (out_dir / "PAPER_BLOCK.md").read_text(encoding="utf-8")

            for txt in (json_1, md_text, paper_text):
                self.assertNotIn("SECRET_POST_TEXT", txt)
                self.assertNotIn("SECRET_PID", txt)
                self.assertNotIn("privuser", txt)
                self.assertNotIn("SHAP", txt)

            _, prose_words = build_paper_block(p1)
            self.assertLessEqual(prose_words, 450)
            low_paper = paper_text.lower()
            self.assertIn("not what is true", low_paper)
            self.assertIn("ai-generated", low_paper)
            self.assertIn("seed 42", low_paper)
            self.assertIn("called most posts not credible", low_paper)

            with cat_csv.open(encoding="utf-8") as fh:
                cat_rows = list(csv.DictReader(fh))
            self.assertTrue(cat_rows)
            self.assertTrue(all(r["category"] in CATEGORIES_6 for r in cat_rows))
            self.assertTrue((out_dir / "fig_ig_taglish_top20.png").exists())
            self.assertTrue((out_dir / "fig_ig_taglish_top20.pdf").exists())

    def test_decision11_count_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_csv = tmp_path / "taglish_test.csv"
            metrics_root = tmp_path / "metrics"
            (metrics_root / "roberta-tagalog").mkdir(parents=True)
            (metrics_root / "roberta-tagalog" / "external_metrics.json").write_text(
                '{"confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible": [[1, 99], [0, 0]]}',
                encoding="utf-8",
            )
            pd.DataFrame([{"id": "0", "text": "hello world", "label": 1, "platform": "x"}]).to_csv(
                test_csv, index=False
            )
            recs_by_model = {
                "roberta-tagalog": [_make_rec("0", 0, [("hello", "hello", 1.0)])],
                "mbert": [_make_rec("0", 0, [("hello", "hello", 1.0)])],
                "xlmr": [_make_rec("0", 0, [("hello", "hello", 1.0)])],
            }
            with self.assertRaises(RuntimeError):
                analyze_all(
                    recs_by_model,
                    csv_path=test_csv,
                    import_csv_path=None,
                    metrics_root=metrics_root,
                    out_dir=tmp_path / "out",
                    categories_csv_path=tmp_path / "cats.csv",
                    check_external_metrics=True,
                )


if __name__ == "__main__":
    unittest.main()
