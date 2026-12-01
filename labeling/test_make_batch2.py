"""Unit and end-to-end tests on synthetic data for labeling/make_batch2.py.

Run:
    E:/repos/tsektxt-app/.venv/Scripts/python.exe -m unittest labeling.test_make_batch2 -v
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labeling"))
sys.path.insert(0, str(ROOT / "src"))

import make_batch as mb  # noqa: E402
import make_batch2 as mb2  # noqa: E402

NEW_SCHEMA = [
    "post_id",
    "text",
    "platform",
    "url",
    "collection date",
    "reactions_count",
    "shares_reposts_count",
    "comments_count",
    "collector",
    "source_type",
    "source_account",
    "language_guess",
    "has_checkable_claim",
    "search_query",
    "text_origin",
    "stratum",
    "factcheck_url",
]


def make_row(**overrides):
    row = {c: "" for c in NEW_SCHEMA}
    row.update(
        {
            "post_id": "t19-1",
            "text": "Ang mga balota sa presinto ay binilang na ng maayos para sa halalan 2022",
            "platform": "x",
            "url": "https://x.com/user/status/1001",
            "collection date": "2022-04-10",
            "collector": "antigravity",
            "source_type": "ordinary_user",
            "source_account": "user1",
            "language_guess": "tagalog",
            "has_checkable_claim": "yes",
            "text_origin": "copied_from_post",
            "stratum": "nolink",
            "factcheck_url": "",
        }
    )
    row.update(overrides)
    return row


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


class TestNormalizationAndLanguage(unittest.TestCase):
    def test_url_normalization(self):
        u1 = mb2.normalize_url("https://twitter.com/Someone/status/998877?s=20&t=abc")
        u2 = mb2.normalize_url("https://mobile.x.com/someone/status/998877/")
        self.assertEqual(u1, "x:998877")
        self.assertEqual(u1, u2)

        fb1 = mb2.normalize_url("https://m.facebook.com/page1/posts/12345/?mibextid=xyz")
        fb2 = mb2.normalize_url("https://mbasic.facebook.com/page1/posts/12345/")
        self.assertEqual(fb1, "facebook.com/page1/posts/12345")
        self.assertEqual(fb1, fb2)

    def test_text_normalization(self):
        t1 = "Check THIS!! https://t.co/abc123 Ang halalan, sa May 2022..."
        t2 = "check this ang halalan sa may 2022"
        self.assertEqual(mb2.normalize_text(t1), t2)

    def test_language_rule(self):
        # Pure English with English function words and zero Tagalog function words
        score, dec, tl, en = mb2.assess_language(
            "The official election commission announced that the ballots were counted in the city today."
        )
        self.assertEqual(dec, "english")
        self.assertEqual(tl, 0)
        self.assertGreaterEqual(en, 2)
        self.assertEqual(score, 1.0)

        # Mostly English, but contains a Tagalog function word ("na") -> NOT english
        score2, dec2, tl2, en2 = mb2.assess_language(
            "The official election commission announced na the ballots were counted in the city today."
        )
        self.assertNotEqual(dec2, "english")
        self.assertEqual(tl2, 1)
        self.assertLess(score2, 1.0)

        # Too few function words -> unknown (not dropped as english)
        _, dec3, _, _ = mb2.assess_language("Bumoto Comelec Pilipinas halalan kandidato presidente senador balota presinto kampanya")
        self.assertEqual(dec3, "unknown")


class TestBuildBatch2(unittest.TestCase):
    def test_dedupe_screening_eligibility_ordering_and_review(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            ex_dir = tmp / "existing"
            ex_dir.mkdir()
            out_dir = tmp / "out"

            # Existing dir CSV + batch1 CSV
            write_csv(
                ex_dir / "prior.csv",
                ["post_id", "url", "text"],
                [
                    {
                        "post_id": "ex-1",
                        "url": "https://x.com/acct/status/5555",
                        "text": "Ito ay isang lumang post tungkol sa halalan at balota sa Maynila.",
                    },
                    {
                        "post_id": "ex-2",
                        "url": "https://facebook.com/page/posts/7777",
                        "text": (
                            "one two three four five six seven eight nine ten eleven twelve "
                            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
                        ),
                    },
                ],
            )
            batch1_path = tmp / "batch.csv"
            write_csv(
                batch1_path,
                mb.BATCH_COLUMNS,
                [
                    {
                        "order": "1",
                        "core": "1",
                        "post_id": "b1-1",
                        "url": "https://facebook.com/other/posts/8888",
                        "text": "Ang opisyal na ulat ng Comelec ay nilabas na kahapon sa publiko.",
                        "platform": "facebook",
                        "post_date": "2022-03-10",
                        "factcheck_link": "",
                    }
                ],
            )

            # New rows covering all drop reasons + eligible rows
            new_rows = [
                # 1. Duplicate URL vs existing (twitter.com + query string)
                make_row(
                    post_id="dup-url-ex",
                    url="https://twitter.com/acct/status/5555?s=20",
                    text="Ibang teksto ito pero pareho ang status id ng post sa halalan ngayon.",
                ),
                # 2. Duplicate normalized text vs batch1 (punctuation + URL added)
                make_row(
                    post_id="dup-txt-b1",
                    url="https://x.com/newuser/status/9001",
                    text="Ang opisyal na ulat ng Comelec ay nilabas na kahapon sa publiko! https://t.co/xyz",
                ),
                # 3. Near duplicate (19/20 words match ex-2 -> Jaccard = 19/21 = 0.9048 >= 0.9)
                make_row(
                    post_id="near-dup-ex",
                    url="https://x.com/newuser/status/9002",
                    text=(
                        "one two three four five six seven eight nine ten eleven twelve "
                        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen extra"
                    ),
                ),
                # 4. Eligible link row 1 (also contains bracketed translation -> text_review.csv)
                make_row(
                    post_id="elig-fc-1",
                    url="https://x.com/u/status/2001",
                    text="Sabi sa balita ang mga balota sa presinto ay binilang na [Translation: Ballots were counted].",
                    stratum="factcheck",
                    factcheck_url="https://verafiles.org/articles/check-1",
                ),
                # 5. Duplicate of elig-fc-1 within new rows (should drop second occurrence)
                make_row(
                    post_id="dup-in-new",
                    url="https://mobile.twitter.com/u/status/2001/",
                    text="Duplicate URL of elig-fc-1 inside the same new input file.",
                ),
                # 6. Post by factchecker (account match)
                make_row(
                    post_id="drop-fc-acct",
                    url="https://x.com/verafiles/status/2002",
                    source_account="verafiles",
                    text="Ang fakt check na ito ay nagpapakita na mali ang kumalat na balita tungkol sa eleksyon.",
                ),
                # 7. Outside window
                make_row(
                    post_id="drop-window",
                    url="https://x.com/u/status/2003",
                    **{"collection date": "2022-06-01"},
                    text="Ang mga botante sa probinsya ay nagtipon para sa kampanya ng kandidato ngayon.",
                ),
                # 8. English-only post
                make_row(
                    post_id="drop-eng",
                    url="https://x.com/u/status/2004",
                    text="The election commission confirmed that all voting machines in the province were tested properly.",
                ),
                # 9. Below 10 words (8 words)
                make_row(
                    post_id="drop-short",
                    url="https://x.com/u/status/2005",
                    text="Ang mga balota sa halalan ay binilang na.",
                ),
                # 10. Non-http URL
                make_row(
                    post_id="drop-badurl",
                    url="not-a-valid-url",
                    text="Ang mga balota sa presinto ay binilang na ng maayos para sa halalan ngayon.",
                ),
                # 11. Eligible no-link row 1 (also contains Rating: line -> text_review.csv)
                make_row(
                    post_id="elig-nl-1",
                    url="https://reddit.com/r/Philippines/comments/abc123/post",
                    platform="reddit",
                    text="Kumalat sa barangay na sarado na ang presinto kahapon sa boto.\nRating: False",
                    stratum="nolink",
                    source_type="ordinary_user",
                    factcheck_url="",
                ),
                # 12. Eligible link row 2 (check because no election terms, still eligible!)
                make_row(
                    post_id="elig-fc-2",
                    url="https://facebook.com/user2/posts/3001",
                    platform="facebook",
                    text="Sinabi niya na lahat ng tao sa bayan ay pumunta doon nang maaga kahapon ng umaga.",
                    stratum="factcheck",
                    factcheck_url="https://tsek.ph/check-2",
                ),
                # 13. Eligible no-link row 2 (Taglish with 1 TL word + EN words -> kept!)
                make_row(
                    post_id="elig-nl-2",
                    url="https://x.com/u/status/3002",
                    platform="x",
                    text="The poll watchers confirmed na the counting machine worked during the 2022 election day.",
                    stratum="nolink",
                    source_type="news_outlet",
                    factcheck_url="",
                ),
            ]
            new_csv = tmp / "new.csv"
            write_csv(new_csv, NEW_SCHEMA, new_rows)

            mb2.main(
                [
                    "--new",
                    str(new_csv),
                    "--existing-dir",
                    str(ex_dir),
                    "--batch1",
                    str(batch1_path),
                    "--first-order",
                    "449",
                    "--out-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                ]
            )

            # Check batch2.csv schema, orders, core=1, unedited text, alternating strata
            with open(out_dir / "batch2.csv", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, mb.BATCH_COLUMNS)
                b2_rows = list(reader)

            self.assertEqual(len(b2_rows), 4)
            self.assertEqual([r["order"] for r in b2_rows], ["449", "450", "451", "452"])
            self.assertEqual([r["core"] for r in b2_rows], ["1", "1", "1", "1"])
            # Alternates link / no_link; ready comes before check inside link stratum (elig-fc-1 before elig-fc-2)
            self.assertTrue(bool(b2_rows[0]["factcheck_link"]))
            self.assertFalse(bool(b2_rows[1]["factcheck_link"]))
            self.assertTrue(bool(b2_rows[2]["factcheck_link"]))
            self.assertFalse(bool(b2_rows[3]["factcheck_link"]))
            self.assertEqual(b2_rows[0]["post_id"], "elig-fc-1")
            self.assertEqual(b2_rows[2]["post_id"], "elig-fc-2")
            # Original unedited text preserved
            self.assertIn("[Translation: Ballots were counted]", b2_rows[0]["text"])

            # Check candidate_status.csv
            with open(out_dir / "candidate_status.csv", newline="", encoding="utf-8-sig") as f:
                status_rows = list(csv.DictReader(f))
            by_id = {r["post_id"]: r for r in status_rows}
            self.assertEqual(len(status_rows), len(new_rows))
            self.assertEqual(by_id["dup-url-ex"]["drop_reasons"], "duplicate_url")
            self.assertEqual(by_id["dup-txt-b1"]["drop_reasons"], "duplicate_text")
            self.assertEqual(by_id["near-dup-ex"]["drop_reasons"], "near_duplicate_text")
            self.assertEqual(by_id["dup-in-new"]["drop_reasons"], "duplicate_url")
            self.assertEqual(by_id["drop-fc-acct"]["drop_reasons"], "post_by_factchecker")
            self.assertEqual(by_id["drop-window"]["drop_reasons"], "outside_window")
            self.assertEqual(by_id["drop-eng"]["language_decision"], "english")
            self.assertEqual(by_id["drop-eng"]["drop_reasons"], "language_english")
            self.assertEqual(by_id["drop-short"]["drop_reasons"], "below_10_words")
            self.assertEqual(by_id["drop-badurl"]["drop_reasons"], "missing_or_non_http_url")
            self.assertEqual(by_id["elig-nl-2"]["eligible"], "yes")
            self.assertNotEqual(by_id["elig-nl-2"]["language_decision"], "english")

            # Check text_review.csv
            with open(out_dir / "text_review.csv", newline="", encoding="utf-8-sig") as f:
                rev_rows = list(csv.DictReader(f))
            rev_by_id = {r["post_id"]: r for r in rev_rows}
            self.assertEqual(set(rev_by_id), {"elig-fc-1", "elig-nl-1"})
            self.assertEqual(rev_by_id["elig-fc-1"]["order"], "449")
            self.assertIn("bracketed_translation_or_note", rev_by_id["elig-fc-1"]["reason"])
            self.assertIn("factcheck_or_rating_line", rev_by_id["elig-nl-1"]["reason"])

            # Check batch2_report.json
            rep = json.loads((out_dir / "batch2_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["rows_new_in"], len(new_rows))
            self.assertEqual(rep["rows_after_dedupe"], len(new_rows) - 4)
            self.assertEqual(rep["rows_eligible"], 4)
            self.assertEqual(rep["first_order"], 449)
            self.assertEqual(rep["last_order"], 452)
            self.assertEqual(rep["text_review_count"], 2)
            self.assertTrue(rep["labeler_html_built"])

            # Check labeler_batch2.html was generated and contains the batch2 post IDs
            html_doc = (out_dir / "labeler_batch2.html").read_text(encoding="utf-8")
            self.assertIn("elig-fc-1", html_doc)
            self.assertIn("elig-nl-1", html_doc)
            self.assertNotRegex(html_doc, r"<script[^>]+src=")


if __name__ == "__main__":
    unittest.main()
