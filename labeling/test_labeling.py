"""Synthetic unit and end-to-end tests for labeling/ scripts.

Run:
    python -m unittest labeling.test_labeling -v
    python -m pytest labeling/test_labeling.py -q
"""
import csv
import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labeling"))
sys.path.insert(0, str(ROOT / "src"))

import annotation_kappa as ak  # noqa: E402
import build_tool as bt  # noqa: E402
import clean_annotations as ca  # noqa: E402
import make_batch as mb  # noqa: E402
import merge_labels as ml  # noqa: E402


def make_text(idx, n_words=12):
    base = [f"salita{idx}_{w}" for w in range(n_words)]
    return " ".join(base)


def make_synthetic_input():
    rows = []
    # Excluded rows
    rows.append({
        "post_id": "drop1",
        "url": "https://example.com/drop1",
        "text": make_text("drop1", 15),
        "platform": "facebook",
        "post_date": "2022-03-01",
        "factcheck_link": "",
        "screen": "drop",
        "language_check": "taglish",
        "source_type": "ordinary_user",
        "credible_hint": "0",
        "factcheck_verdict_hint": "fake",
    })
    rows.append({
        "post_id": "eng1",
        "url": "https://example.com/eng1",
        "text": make_text("eng1", 15),
        "platform": "facebook",
        "post_date": "2022-03-02",
        "factcheck_link": "",
        "screen": "ready",
        "language_check": "english",
        "source_type": "news_outlet",
    })
    rows.append({
        "post_id": "short1",
        "url": "https://example.com/short1",
        "text": make_text("short1", 9),
        "platform": "x",
        "post_date": "2022-03-03",
        "factcheck_link": "",
        "screen": "ready",
        "language_check": "taglish",
        "source_type": "ordinary_user",
    })
    rows.append({
        "post_id": "badurl1",
        "url": "not-a-url",
        "text": make_text("badurl1", 15),
        "platform": "x",
        "post_date": "2022-03-04",
        "factcheck_link": "",
        "screen": "ready",
        "language_check": "taglish",
        "source_type": "ordinary_user",
    })

    # Eligible with factcheck_link (4 ready, 2 check)
    for i in range(6):
        rows.append({
            "post_id": f"fc_{i}",
            "url": f"https://example.com/fc/{i}",
            "text": make_text(f"fc{i}", 14),
            "platform": "facebook",
            "post_date": "2022-04-01",
            "factcheck_link": f"https://verafiles.org/articles/fc-{i}",
            "screen": "ready" if i < 4 else "check",
            "language_check": "taglish" if i % 2 == 0 else "",
            "source_type": "",
            "credible_hint": "0",
            "ai_prelabel_hint": "0",
        })

    # Eligible without factcheck_link (12 ready across 3 source_types + 3 check)
    sources = (["ordinary_user"] * 6) + (["news_outlet"] * 4) + (["politician_or_official"] * 2)
    for i, st in enumerate(sources):
        rows.append({
            "post_id": f"nf_r_{i}",
            "url": f"https://example.com/nf/r/{i}",
            "text": make_text(f"nfr{i}", 14),
            "platform": "facebook",
            "post_date": "2022-04-02",
            "factcheck_link": "",
            "screen": "ready",
            "language_check": "",
            "source_type": st,
        })
    for i in range(3):
        rows.append({
            "post_id": f"nf_c_{i}",
            "url": f"https://example.com/nf/c/{i}",
            "text": make_text(f"nfc{i}", 14),
            "platform": "x",
            "post_date": "2022-04-03",
            "factcheck_link": "",
            "screen": "check",
            "language_check": "",
            "source_type": "politician_or_official",
        })
    return rows


class TestMakeBatch(unittest.TestCase):
    def test_filters_and_flags(self):
        rows = make_synthetic_input()
        batch, rep = mb.build_batch(rows, min_words=10, keep_english=False, core=10, seed=42)
        pids = {r["post_id"] for r in batch}
        self.assertEqual(len(batch), 21)
        self.assertNotIn("drop1", pids)
        self.assertNotIn("eng1", pids)
        self.assertNotIn("short1", pids)
        self.assertNotIn("badurl1", pids)
        self.assertEqual(rep["rows_in"], 25)
        self.assertEqual(rep["rows_eligible"], 21)
        self.assertEqual(rep["rows_excluded"], 4)

        # --keep-english keeps eng1
        batch_ke, _ = mb.build_batch(rows, min_words=10, keep_english=True, core=10, seed=42)
        self.assertIn("eng1", {r["post_id"] for r in batch_ke})

        # --min-words 8 keeps short1 (9 words)
        batch_mw, _ = mb.build_batch(rows, min_words=8, keep_english=False, core=10, seed=42)
        self.assertIn("short1", {r["post_id"] for r in batch_mw})

    def test_column_whitelist_and_alternating_order(self):
        rows = make_synthetic_input()
        with tempfile.TemporaryDirectory() as d:
            out_csv = Path(d) / "batch.csv"
            batch, rep = mb.build_batch(rows, core=10, seed=42)
            mb.write_batch_csv(out_csv, batch)
            with open(out_csv, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                self.assertEqual(
                    reader.fieldnames,
                    ["order", "core", "post_id", "url", "text", "platform", "post_date", "factcheck_link"],
                )
                loaded = list(reader)
        # First 12 rows alternate has_link (odd order) / no_link (even order) while 6 fc rows last
        for idx in range(12):
            has_fc = bool(loaded[idx]["factcheck_link"])
            self.assertEqual(has_fc, idx % 2 == 0)
        # Core flags: 1..10 -> "1", 11..21 -> "0"
        self.assertEqual([r["core"] for r in loaded[:10]], ["1"] * 10)
        self.assertEqual([r["core"] for r in loaded[10:]], ["0"] * 11)
        self.assertEqual(rep["strata_overall"], {"has_factcheck_link": 6, "no_factcheck_link": 15})
        self.assertEqual(rep["strata_core"], {"has_factcheck_link": 5, "no_factcheck_link": 5})

        # ready comes before check within each stratum
        fc_ids = [r["post_id"] for r in loaded if r["factcheck_link"]]
        self.assertTrue(all(x.startswith("fc_") for x in fc_ids))
        first_check = min(i for i, pid in enumerate(fc_ids) if int(pid.split("_")[1]) >= 4)
        self.assertEqual(first_check, 4)

    def test_prefix_balance_no_link(self):
        # 100 ready no-link rows: 60 A, 30 B, 10 C
        rows = []
        for idx, st in enumerate((["A"] * 60) + (["B"] * 30) + (["C"] * 10)):
            rows.append({
                "post_id": f"p_{idx}",
                "url": f"https://example.com/{idx}",
                "text": make_text(idx, 12),
                "platform": "facebook",
                "post_date": "2022-04-01",
                "factcheck_link": "",
                "screen": "ready",
                "language_check": "",
                "source_type": st,
            })
        batch, _ = mb.build_batch(rows, core=50, seed=42)
        src_by_id = {r["post_id"]: r["source_type"] for r in rows}
        for prefix_len in (20, 40, 50):
            counts = Counter(src_by_id[r["post_id"]] for r in batch[:prefix_len])
            self.assertAlmostEqual(counts["A"] / prefix_len, 0.60, delta=0.06)
            self.assertAlmostEqual(counts["B"] / prefix_len, 0.30, delta=0.06)
            self.assertAlmostEqual(counts["C"] / prefix_len, 0.10, delta=0.06)


class TestBuildTool(unittest.TestCase):
    def test_html_escaping_and_offline_self_contained(self):
        nasty = '</script><script>alert("xss")</script><img src=x onerror=alert(1)> & Taglish post na may sapat na salita'
        batch_rows = [
            {
                "order": "1",
                "core": "1",
                "post_id": "xss_1",
                "url": "https://example.com/p/1",
                "text": nasty,
                "platform": "facebook",
                "post_date": "2022-04-10",
                "factcheck_link": "https://verafiles.org/articles/sample",
            }
        ]
        html_doc = bt.build_html(batch_rows, core_count=1)
        # Must not allow </script> to appear inside the JSON script block
        m = re.search(r'<script id="posts-data" type="application/json">(.*?)</script>', html_doc, re.S)
        self.assertIsNotNone(m)
        raw_payload = m.group(1)
        self.assertNotIn("</script>", raw_payload.lower())
        self.assertNotIn("<img", raw_payload.lower())
        decoded = json.loads(raw_payload)
        self.assertEqual(decoded[0]["text"], nasty)

        # Offline self-contained check: no external scripts, stylesheets, or font requests
        self.assertNotRegex(html_doc, r'<script[^>]+src=')
        self.assertNotRegex(html_doc, r'<link[^>]+rel=["\']stylesheet')
        self.assertNotIn("fonts.googleapis.com", html_doc)

        # UI controls and labels present
        for expected in (
            "Annotator 1",
            "Annotator 2",
            "Where to look (not the answer)",
            "1 = Credible",
            "0 = Not credible",
            "Skip",
            "opinion or no claim",
            "post gone or text differs",
            "fully English",
            "off topic",
            "outside Feb 8 - May 9 2022",
            "unsure",
            "Export CSV",
            "Import CSV",
        ):
            self.assertIn(expected, html_doc)


class TestMergeAndPipeline(unittest.TestCase):
    def test_merge_and_end_to_end_kappa_clean(self):
        # 10 synthetic batch rows (enough for non-degenerate kappa + clean)
        batch = [
            {
                "order": str(i + 1),
                "core": "1",
                "post_id": f"m_{i}",
                "url": f"https://example.com/post/{i}",
                "text": make_text(f"merge{i}", 14),
                "platform": "facebook",
                "post_date": "2022-04-15",
                "factcheck_link": f"https://verafiles.org/fc/{i}" if i % 2 == 0 else "",
            }
            for i in range(10)
        ]
        # Agreements (0..6), Disagreements (7, 8), Both skip (9), One label + one skip (10)
        batch.append({
            "order": "11",
            "core": "1",
            "post_id": "m_10",
            "url": "https://example.com/post/10",
            "text": make_text("merge10", 14),
            "platform": "facebook",
            "post_date": "2022-04-15",
            "factcheck_link": "",
        })
        a1_labels = ["1", "1", "1", "0", "0", "0", "1", "1", "0", "skip", "1"]
        a2_labels = ["1", "1", "1", "0", "0", "0", "1", "0", "1", "skip", "skip"]
        a1_rows = [
            {
                "post_id": f"m_{i}",
                "annotator": "1",
                "annotator_name": "Ana",
                "label": lbl,
                "label_source": "" if lbl == "skip" else f"https://verafiles.org/a1/{i}",
                "skip_reason": "opinion or no claim" if lbl == "skip" else "",
                "notes": f"note_a1_{i}",
                "labelled_at": "2026-12-01T10:00:00Z",
            }
            for i, lbl in enumerate(a1_labels)
        ]
        a2_rows = [
            {
                "post_id": f"m_{i}",
                "annotator": "2",
                "annotator_name": "Ben",
                "label": lbl,
                "label_source": "" if lbl == "skip" else f"https://tsek.ph/a2/{i}",
                "skip_reason": "opinion or no claim" if lbl == "skip" else "",
                "notes": f"note_a2_{i}",
                "labelled_at": "2026-12-01T11:00:00Z",
            }
            for i, lbl in enumerate(a2_labels)
        ]

        # Pass 1: without tiebreak -> final_label must stay empty even for agreements
        annotated, disagreements, stats = ml.merge_labels(batch, a1_rows, a2_rows)
        self.assertEqual(len(annotated), 11)
        self.assertTrue(all(r["final_label"] == "" for r in annotated))
        self.assertEqual(annotated[0]["label_source"], "https://verafiles.org/a1/0")
        self.assertEqual([d["post_id"] for d in disagreements], ["m_7", "m_8"])
        self.assertTrue(all(d["final_label"] == "" and d["label_source"] == "" and d["decided_by"] == "" for d in disagreements))
        self.assertEqual(stats["agree_0_or_1"], 7)
        self.assertEqual(stats["disagree_0_vs_1"], 2)
        self.assertEqual(stats["both_skip"], 1)
        self.assertEqual(stats["one_skip_one_labeled"], 1)

        # Pass 2: tiebreak resolves m_7 (to 0) and leaves m_8 unresolved
        tb_rows = [
            {
                "post_id": "m_7",
                "final_label": "0",
                "label_source": "https://rappler.com/tiebreak/7",
                "decided_by": "Cara",
            }
        ]
        annotated2, disagreements2, stats2 = ml.merge_labels(batch, a1_rows, a2_rows, tb_rows)
        by_id = {r["post_id"]: r for r in annotated2}
        self.assertEqual(by_id["m_7"]["final_label"], "0")
        self.assertEqual(by_id["m_7"]["label_source"], "https://rappler.com/tiebreak/7")
        self.assertEqual(by_id["m_0"]["final_label"], "")
        self.assertEqual([d["post_id"] for d in disagreements2], ["m_8"])
        self.assertEqual(stats2["resolved_by_tiebreak"], 1)

        # Write annotated.csv and run annotation_kappa.analyse + clean_annotations.clean
        with tempfile.TemporaryDirectory() as d:
            ann_path = Path(d) / "annotated.csv"
            ml.write_csv(ann_path, ml.ANNOTATED_COLUMNS, annotated2)
            loaded = ak.read_csv(ann_path)

            k_res, k_dis = ak.analyse(loaded)
            self.assertEqual(k_res["rows_total"], 11)
            self.assertEqual(k_res["rows_both_labelled"], 9)
            self.assertEqual(k_res["disagreements"], 2)
            self.assertEqual({x["id"] for x in k_dis}, {"m_7", "m_8"})

            keep, rej, c_rep = ca.clean(loaded, min_words=10)
            # 7 agreements + 1 tiebroken (m_7) = 8 kept
            self.assertEqual(len(keep), 8)
            rej_reasons = {r["post_id"]: r["reason"] for r in rej}
            self.assertEqual(
                rej_reasons,
                {
                    "m_8": "unresolved_disagreement",
                    "m_9": "missing_factcheck_source",
                    "m_10": "skipped_by_annotator",
                },
            )
            self.assertEqual([k["label"] for k in keep if k["post_id"] == "m_7"], [0])
            self.assertEqual(c_rep["rows_out"], 8)

    def test_merge_rejects_wrong_annotator_file(self):
        with self.assertRaises(ValueError):
            ml.merge_labels(
                [{"post_id": "p1", "url": "https://example.com/1", "text": "x"}],
                [{"post_id": "p1", "annotator": "2", "label": "1"}],
                [{"post_id": "p1", "annotator": "2", "label": "1"}],
            )


if __name__ == "__main__":
    unittest.main()
