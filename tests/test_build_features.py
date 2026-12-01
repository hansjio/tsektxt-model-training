"""Unit tests for src/build_features.py on synthetic in-memory DataFrames only."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_features as bf


def make_frame(rows):
    base = {
        "post_id": "p0",
        "platform": "x",
        "final_label": "",
        "reactions_count": "",
        "shares_reposts_count": "",
        "comments_count": "",
        "source_type": "",
        "text": "hello world",
        "post_date": "2022-05-01",
    }
    full = [{**base, **r} for r in rows]
    return pd.DataFrame(full)


class TestBuildFeatures(unittest.TestCase):
    def test_parse_count(self):
        self.assertEqual(bf.parse_count("12K"), 12000)
        self.assertEqual(bf.parse_count("1.1K"), 1100)
        self.assertEqual(bf.parse_count("2M"), 2000000)
        self.assertEqual(bf.parse_count("1,234"), 1234)
        self.assertTrue(np.isnan(bf.parse_count("")))
        self.assertTrue(np.isnan(bf.parse_count("abc")))

    def test_fixed_engagement_bins_and_missing(self):
        df = make_frame([
            {"post_id": "a", "reactions_count": "0", "shares_reposts_count": "5", "comments_count": "10"},
            {"post_id": "b", "reactions_count": "999", "shares_reposts_count": "12K", "comments_count": ""},
            {"post_id": "c", "reactions_count": "abc", "shares_reposts_count": "1,234", "comments_count": "1.1K"},
            {"post_id": "d", "reactions_count": "2M", "shares_reposts_count": "9", "comments_count": "100"},
        ])
        out = bf.build_features(df)
        self.assertEqual(list(out["reactions_bin"]), ["0", "100-999", "missing", "1000+"])
        self.assertEqual(list(out["shares_bin"]), ["1-9", "1000+", "1000+", "1-9"])
        self.assertEqual(list(out["comments_bin"]), ["10-99", "missing", "1000+", "100-999"])
        self.assertEqual(list(out["reactions_missing"]), [0, 0, 1, 0])
        self.assertAlmostEqual(out["reactions_log1p"].iloc[0], 0.0)
        self.assertTrue(pd.isna(out["reactions"].iloc[2]))
        self.assertTrue(pd.isna(out["reactions_log1p"].iloc[2]))

    def test_links(self):
        df = make_frame([
            {"post_id": "l0", "text": "walang link dito"},
            {"post_id": "l1", "text": "basahin sa http://www.example.com/news"},
            {"post_id": "l2", "text": "see https://t.co/abc and www.rappler.com/story"},
        ])
        out = bf.build_features(df)
        self.assertEqual(list(out["has_url"]), [0, 1, 1])
        self.assertEqual(list(out["n_urls"]), [0, 1, 2])

    def test_hearsay_whole_word(self):
        df = make_frame([
            {"post_id": "h0", "text": "At dawn we saw rawr energy"},
            {"post_id": "h1", "text": "Totoo DAW ang balita"},
            {"post_id": "h2", "text": "Ayon sa ulat, diumano ay mali"},
            {"post_id": "h3", "text": "Sabi nila totoo ito"},
            {"post_id": "h4", "text": "Balita ko bukas na"},
        ])
        out = bf.build_features(df)
        self.assertEqual(list(out["has_hearsay"]), [0, 1, 1, 1, 1])

    def test_politician_groups(self):
        df = make_frame([
            {"post_id": "p0", "text": "Nag-shopping kami at masarap ang kape"},
            {"post_id": "p1", "text": "Si BBM at Bongbong Marcos"},
            {"post_id": "p2", "text": "Leni Robredo at Kiko Pangilinan"},
            {"post_id": "p3", "text": "Sara Duterte, Isko Moreno, Manny Pacquiao, Ping Lacson, Tito Sotto"},
        ])
        out = bf.build_features(df)
        self.assertEqual(list(out["mentions_politician"]), [0, 1, 1, 1])
        self.assertEqual(list(out["mentions_marcos"]), [0, 1, 0, 0])
        self.assertEqual(list(out["mentions_robredo"]), [0, 0, 1, 0])
        self.assertEqual(list(out["mentions_pangilinan"]), [0, 0, 1, 0])
        for grp in ("duterte", "moreno", "pacquiao", "lacson", "sotto"):
            self.assertEqual(list(out[f"mentions_{grp}"]), [0, 0, 0, 1])

    def test_content_length_caps_emoji_tl_ratio_and_time(self):
        df = make_frame([
            {
                "post_id": "c0",
                "text": "LOOK! PH 123 🎉🌸 ang ng the",
                "source_type": "",
                "platform": "facebook",
                "post_date": "2022-05-09",
            },
            {
                "post_id": "c1",
                "text": " ".join(["salita"] * 25),
                "source_type": "news_outlet",
                "platform": "x",
                "post_date": "bad-date",
            },
            {
                "post_id": "c2",
                "text": " ".join(["word"] * 45),
                "post_date": "2022-05-01",
            },
            {
                "post_id": "c3",
                "text": " ".join(["word"] * 105),
                "post_date": "",
            },
        ])
        out = bf.build_features(df)
        self.assertEqual(list(out["length_bin"]), ["under_20", "20_39", "40_99", "100_plus"])
        self.assertEqual(out["n_exclaim"].iloc[0], 1)
        self.assertAlmostEqual(out["caps_word_ratio"].iloc[0], 1 / 7)
        self.assertEqual(out["n_emoji"].iloc[0], 2)
        self.assertAlmostEqual(out["tl_ratio"].iloc[0], 2 / 3)
        self.assertTrue(pd.isna(out["tl_ratio"].iloc[1]))
        self.assertEqual(out["source_type"].iloc[0], "unknown")
        self.assertEqual(out["source_type"].iloc[1], "news_outlet")
        self.assertEqual(out["days_before_election"].iloc[0], 0)
        self.assertTrue(pd.isna(out["days_before_election"].iloc[1]))
        self.assertEqual(out["days_before_election"].iloc[2], 8)
        self.assertTrue(pd.isna(out["days_before_election"].iloc[3]))

    def test_leakage_guard_never_features_excluded(self):
        row = {col: "secret_hint" for col in bf.NEVER_FEATURES}
        row["post_id"] = "leak1"
        df = make_frame([row])
        out = bf.build_features(df)
        for col in bf.NEVER_FEATURES:
            self.assertNotIn(col, out.columns)
        rep = bf.build_report(df, out, "in_memory.csv")
        self.assertEqual(rep["rows_in"], 1)
        self.assertEqual(rep["rows_out"], 1)
        for col in bf.NEVER_FEATURES:
            self.assertNotIn(col, rep["features"])


if __name__ == "__main__":
    unittest.main()
