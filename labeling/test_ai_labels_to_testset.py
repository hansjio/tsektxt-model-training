"""Unit and integration tests for labeling/ai_labels_to_testset.py.

Run:
    python -m unittest labeling.test_ai_labels_to_testset -v
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "labeling", ROOT / "src", ROOT / "predictors"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ai_labels_to_testset as alt  # noqa: E402
import rank_predictors as rp  # noqa: E402


AI_COLS = [
    "post_id",
    "order",
    "ai_label",
    "ai_evidence_url",
    "ai_evidence_quote",
    "ai_claim_checked",
    "ai_reason",
    "ai_confidence",
    "post_page_opened",
    "evidence_opened",
    "skip_reason",
    "ai_model",
    "ai_date",
]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def _words(tag: str, n: int) -> str:
    return " ".join(f"salita{tag}_{i}" for i in range(n))


def _make_ai_row(
    post_id: str,
    order: int,
    ai_label: str = "1",
    evidence_opened: str = "yes",
    url: str = "https://www.tsek.ph/sample-evidence/",
    quote: str = "exact quote from opened article",
    extra: dict | None = None,
) -> dict:
    row = {
        "post_id": post_id,
        "order": str(order),
        "ai_label": ai_label,
        "ai_evidence_url": url,
        "ai_evidence_quote": quote,
        "ai_claim_checked": "claim",
        "ai_reason": "reason",
        "ai_confidence": "high",
        "post_page_opened": "yes",
        "evidence_opened": evidence_opened,
        "skip_reason": "" if ai_label in ("0", "1") else "opinion or no claim",
        "ai_model": "Gemini 4 Hydrogen (High)",
        "ai_date": "2026-12-01",
    }
    if extra:
        row.update(extra)
    return row


class TestAiLabelsToTestset(unittest.TestCase):
    def test_precedence_filtering_removal_tooshort_and_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            batch_rows = [
                {
                    "order": "1",
                    "core": "1",
                    "post_id": "p_override",
                    "url": "https://example.com/p/1",
                    "text": _words("p1", 12),
                    "platform": "facebook",
                    "post_date": "2022-04-10",
                    "factcheck_link": "",
                },
                {
                    "order": "2",
                    "core": "1",
                    "post_id": "p_removed_ok",
                    "url": "https://example.com/p/2",
                    "text": _words("p2", 12) + " (Translated by Vera Files).",
                    "platform": "facebook",
                    "post_date": "2022-04-11",
                    "factcheck_link": "https://verafiles.org/fc/2",
                },
                {
                    "order": "3",
                    "core": "1",
                    "post_id": "p_short_after_rem",
                    "url": "https://example.com/p/3",
                    "text": _words("p3", 8) + " [Added English translation with five words]",
                    "platform": "x",
                    "post_date": "2022-04-12",
                    "factcheck_link": "",
                },
                {
                    "order": "4",
                    "core": "1",
                    "post_id": "p_no_open",
                    "url": "https://example.com/p/4",
                    "text": _words("p4", 12),
                    "platform": "x",
                    "post_date": "2022-04-13",
                    "factcheck_link": "",
                },
                {
                    "order": "5",
                    "core": "1",
                    "post_id": "p_no_quote",
                    "url": "https://example.com/p/5",
                    "text": _words("p5", 12),
                    "platform": "x",
                    "post_date": "2022-04-14",
                    "factcheck_link": "",
                },
                {
                    "order": "6",
                    "core": "1",
                    "post_id": "p_no_url",
                    "url": "https://example.com/p/6",
                    "text": _words("p6", 12),
                    "platform": "x",
                    "post_date": "2022-04-15",
                    "factcheck_link": "",
                },
                {
                    "order": "27",
                    "core": "1",
                    "post_id": "p_drop27",
                    "url": "https://example.com/p/27",
                    "text": _words("p27", 12),
                    "platform": "facebook",
                    "post_date": "2022-04-16",
                    "factcheck_link": "",
                },
                {
                    "order": "111",
                    "core": "1",
                    "post_id": "p_drop111",
                    "url": "https://example.com/p/111",
                    "text": _words("p111", 12),
                    "platform": "facebook",
                    "post_date": "2022-04-17",
                    "factcheck_link": "",
                },
                {
                    "order": "221",
                    "core": "0",
                    "post_id": "p_spare_kept",
                    "url": "https://example.com/p/221",
                    "text": _words("p221", 13),
                    "platform": "x",
                    "post_date": "2022-04-18",
                    "factcheck_link": "",
                },
            ]
            batch_csv = _write_csv(
                d / "batch.csv",
                ["order", "core", "post_id", "url", "text", "platform", "post_date", "factcheck_link"],
                batch_rows,
            )
            rem_csv = _write_csv(
                d / "text_removals.csv",
                ["order", "post_id", "remove_text", "reason"],
                [
                    {
                        "order": "2",
                        "post_id": "p_removed_ok",
                        "remove_text": "(Translated by Vera Files)",
                        "reason": "added English translation",
                    },
                    {
                        "order": "3",
                        "post_id": "p_short_after_rem",
                        "remove_text": "[Added English translation with five words]",
                        "reason": "added English translation",
                    },
                ],
            )
            import_rows = [
                {
                    "post_id": r["post_id"],
                    "url": r["url"],
                    "text": r["text"],
                    "platform": r["platform"],
                    "post_date": r["post_date"],
                    "factcheck_link": r["factcheck_link"],
                    "source_type": "news_outlet",
                    "source_account": "sample_acct",
                    "reactions_count": "12",
                    "shares_reposts_count": "3",
                    "comments_count": "4",
                }
                for r in batch_rows
            ]
            import_csv = _write_csv(
                d / "annotation_tab_import.csv",
                list(import_rows[0].keys()),
                import_rows,
            )

            ai_old = _write_csv(
                d / "ai_round1.csv",
                AI_COLS,
                [
                    _make_ai_row("p_override", 1, ai_label="0", url="https://old.example/1", quote="old quote"),
                    _make_ai_row("p_removed_ok", 2, ai_label="0", url="https://tsek.ph/ev/2", quote="ev quote 2"),
                    _make_ai_row("p_short_after_rem", 3, ai_label="1"),
                    _make_ai_row("p_no_open", 4, ai_label="1", evidence_opened="no"),
                    _make_ai_row("p_no_quote", 5, ai_label="1", quote=""),
                    _make_ai_row("p_no_url", 6, ai_label="0", url=""),
                    _make_ai_row("p_drop27", 27, ai_label="0"),
                    _make_ai_row("p_drop111", 111, ai_label="1"),
                ],
            )
            ai_new = _write_csv(
                d / "ai_round2.csv",
                AI_COLS + ["round"],
                [
                    _make_ai_row(
                        "p_override",
                        1,
                        ai_label="1",
                        url="https://tsek.ph/new/1",
                        quote="new quote",
                        extra={"round": "2"},
                    ),
                    _make_ai_row(
                        "p_spare_kept",
                        221,
                        ai_label="0",
                        url="https://rappler.com/ev/221",
                        quote="spare quote",
                        extra={"round": "2"},
                    ),
                ],
            )

            out_csv = d / "out" / "taglish_test.csv"
            rc = alt.main([
                "--ai", str(ai_old), str(ai_new),
                "--batch", str(batch_csv),
                "--removals", str(rem_csv),
                "--import-csv", str(import_csv),
                "--out", str(out_csv),
                "--preliminary-rehearsal",
            ])
            self.assertEqual(rc, 0)

            with open(out_csv, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                cols = reader.fieldnames
                kept = list(reader)

            # Schema check
            for req in ("id", "text", "label", "post_id", "url", "label_origin", "label_source", "source_type", "reactions_count", "label_provenance", "run_stamps"):
                self.assertIn(req, cols)

            # Kept rows: p_override (label 1 from ai_new), p_removed_ok (0), p_spare_kept (0 from ai_new)
            self.assertEqual([r["post_id"] for r in kept], ["p_override", "p_removed_ok", "p_spare_kept"])
            self.assertEqual([r["id"] for r in kept], ["0", "1", "2"])
            self.assertEqual([r["label"] for r in kept], ["1", "0", "0"])
            self.assertEqual(kept[0]["label_source"], "https://tsek.ph/new/1")
            self.assertEqual(kept[0]["label_origin"], "ai")
            self.assertIn("AI-generated from opened evidence", kept[0]["label_provenance"])
            self.assertIn("BELOW PRE-SET MINIMUM: EXPLORATORY", kept[0]["run_stamps"])
            self.assertIn("PRELIMINARY REHEARSAL", kept[0]["run_stamps"])

            # Passage removal exact punctuation behavior (space before '.' removed)
            self.assertNotIn("Translated by Vera Files", kept[1]["text"])
            self.assertTrue(kept[1]["text"].endswith("."))
            self.assertNotIn(" .", kept[1]["text"])

            # Rejects check
            with open(out_csv.with_suffix(".rejects.csv"), newline="", encoding="utf-8-sig") as f:
                rej = {r["post_id"]: r["reason"] for r in csv.DictReader(f)}
            self.assertEqual(rej["p_short_after_rem"], "too_short")
            self.assertEqual(rej["p_no_open"], "evidence_not_opened")
            self.assertEqual(rej["p_no_quote"], "missing_evidence_quote")
            self.assertEqual(rej["p_no_url"], "missing_evidence_url")
            self.assertEqual(rej["p_drop27"], "excluded_order")
            self.assertEqual(rej["p_drop111"], "excluded_order")

            # No-human agreement.json check
            agree = json.loads((d / "out" / "agreement.json").read_text(encoding="utf-8"))
            self.assertEqual(agree["status"], "no_human_files")

            # Downstream compatibility with predictors/rank_predictors.py
            merged, score_cols, meta = rp.load_and_prepare_data(str(import_csv), str(out_csv), [])
            self.assertEqual(meta["n_matched"], 3)
            self.assertEqual(score_cols, [])

    def test_human_agreement_1_60_and_61_plus_and_guard_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            batch_rows = []
            ai_rows = []
            a1_rows = []
            a2_rows = []
            # 104 rows: 52 in orders 1..53 (excluding 27), 52 in orders 61..113 (excluding 111)
            orders = [o for o in range(1, 54) if o != 27] + [o for o in range(61, 114) if o != 111]
            for idx, ord_v in enumerate(orders):
                pid = f"post_{ord_v}"
                lbl = "0" if idx % 3 == 0 else "1"  # ~35 class 0, ~69 class 1 -> passes >=100 and >=30/class
                batch_rows.append({
                    "order": str(ord_v),
                    "core": "1",
                    "post_id": pid,
                    "url": f"https://example.com/post/{ord_v}",
                    "text": _words(f"t{ord_v}", 12),
                    "platform": "facebook",
                    "post_date": "2022-04-01",
                    "factcheck_link": "",
                })
                ai_rows.append(_make_ai_row(pid, ord_v, ai_label=lbl, url=f"https://tsek.ph/ev/{ord_v}"))

                # In 1..60: make a1 match AI everywhere except 1 row; a2 match AI everywhere
                h1 = lbl
                if ord_v == 1:
                    h1 = "1" if lbl == "0" else "0"
                # In 61+: make a1 disagree on 2 rows
                if ord_v in (61, 62):
                    h1 = "1" if lbl == "0" else "0"
                a1_rows.append({"post_id": pid, "annotator": "1", "label": h1})
                a2_rows.append({"post_id": pid, "annotator": "2", "label": lbl})

            batch_csv = _write_csv(
                d / "batch.csv",
                ["order", "core", "post_id", "url", "text", "platform", "post_date", "factcheck_link"],
                batch_rows,
            )
            ai_csv = _write_csv(d / "ai.csv", AI_COLS, ai_rows)
            a1_csv = _write_csv(d / "a1.csv", ["post_id", "annotator", "label"], a1_rows)
            a2_csv = _write_csv(d / "a2.csv", ["post_id", "annotator", "label"], a2_rows)
            out_csv = d / "taglish_test.csv"

            alt.main([
                "--ai", str(ai_csv),
                "--batch", str(batch_csv),
                "--human", str(a1_csv), str(a2_csv),
                "--out", str(out_csv),
            ])
            rep = json.loads(out_csv.with_suffix(".report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep["t03_guard"]["passed"])
            self.assertEqual(rep["run_stamps"], [])

            agree = json.loads((d / "agreement.json").read_text(encoding="utf-8"))
            self.assertEqual(agree["status"], "computed")
            s1 = agree["subsets"]["orders_1_to_60"]
            s2 = agree["subsets"]["orders_61_plus"]
            self.assertEqual(s1["per_annotator"]["ai_vs_a1"]["n"], 52)
            self.assertAlmostEqual(s1["per_annotator"]["ai_vs_a1"]["raw_agreement"], 51 / 52, places=3)
            self.assertEqual(s1["per_annotator"]["ai_vs_a2"]["raw_agreement"], 1.0)
            self.assertEqual(s1["per_annotator"]["ai_vs_a2"]["cohen_kappa"], 1.0)
            self.assertEqual(s2["per_annotator"]["ai_vs_a1"]["n"], 52)
            self.assertAlmostEqual(s2["per_annotator"]["ai_vs_a1"]["raw_agreement"], 50 / 52, places=3)
            self.assertEqual(s1["ai_vs_human_agreed"]["n"], 51)
            self.assertEqual(s2["ai_vs_human_agreed"]["n"], 50)


if __name__ == "__main__":
    unittest.main()
