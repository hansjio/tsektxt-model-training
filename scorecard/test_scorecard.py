"""Unit and integration tests for the predictor scorecard (uses stub scorer only; no torch required)."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import build_features as bf  # noqa: E402
from scorecard import build_scorecard, categories, line_c, scorecard_eval  # noqa: E402


def test_categories_md_equals_code():
    """Acceptance 3: CATEGORIES.md word lists equal the lists in scorecard/categories.py."""
    md_text = (ROOT / "scorecard" / "CATEGORIES.md").read_text(encoding="utf-8")

    def extract_section(header_prefix: str) -> str:
        m = re.search(
            rf"^##\s+{re.escape(header_prefix)}.*?\n(.*?)(?=\n##\s+|\Z)",
            md_text,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert m, f"Missing section {header_prefix} in CATEGORIES.md"
        return m.group(1)

    def extract_backtick_items(section: str) -> list[str]:
        return re.findall(r"`([^`]+)`", section)

    # 1. candidate_names
    sec1 = extract_section("1. `candidate_names`")
    parsed_cand = {}
    for line in sec1.splitlines():
        if line.strip().startswith("- `"):
            parts = extract_backtick_items(line)
            parsed_cand[parts[0]] = tuple(parts[1:])
    assert parsed_cand == categories.CANDIDATE_ALIASES

    # 2. election_terms
    sec2 = extract_section("2. `election_terms`")
    assert set(extract_backtick_items(sec2)) == set(categories.ELECTION_TERMS)
    assert len(extract_backtick_items(sec2)) == len(categories.ELECTION_TERMS)

    # 3. news_outlets
    sec3 = extract_section("3. `news_outlets`")
    # Extract bullet lines only (skip prose header referencing `comelec`, etc.)
    bullets3 = "\n".join(ln for ln in sec3.splitlines() if ln.strip().startswith("- "))
    assert set(extract_backtick_items(bullets3)) == set(categories.NEWS_OUTLETS)
    assert len(extract_backtick_items(bullets3)) == len(categories.NEWS_OUTLETS)

    # 4. hearsay_attribution
    sec4 = extract_section("4. `hearsay_attribution`")
    bullets4 = "\n".join(ln for ln in sec4.splitlines() if ln.strip().startswith("- "))
    assert set(extract_backtick_items(bullets4)) == set(categories.HEARSAY_ATTRIBUTION)
    assert set(bf.HEARSAY_TERMS) < set(categories.HEARSAY_ATTRIBUTION)

    # 5. accusation_verdict
    sec5 = extract_section("5. `accusation_verdict`")
    assert set(extract_backtick_items(sec5)) == set(categories.ACCUSATION_VERDICT)

    # 6. numbers_dates month lists
    sec6 = extract_section("6. `numbers_dates`")
    month_line = next(ln for ln in sec6.splitlines() if "Unambiguous month names" in ln)
    assert set(extract_backtick_items(month_line)) == set(categories.MONTH_WORDS_UNAMBIGUOUS)

    # 9. english_function
    sec9 = extract_section("9. `english_function`")
    bullets9 = "\n".join(ln for ln in sec9.splitlines() if ln.strip().startswith("- "))
    assert set(extract_backtick_items(bullets9)) == set(bf.EN_FUNCTION_WORDS)
    assert set(categories.ENGLISH_FUNCTION) == set(bf.EN_FUNCTION_WORDS)

    # 10. tagalog_function
    sec10 = extract_section("10. `tagalog_function`")
    bullets10 = "\n".join(ln for ln in sec10.splitlines() if ln.strip().startswith("- "))
    assert set(extract_backtick_items(bullets10)) == set(bf.TL_FUNCTION_WORDS)
    assert set(categories.TAGALOG_FUNCTION) == set(bf.TL_FUNCTION_WORDS)


def test_matching_and_boundary_rules():
    # Candidate names: capitalised or all-caps only; Sara only before Duterte; skip inside hashtags.
    t = "Marcos and BBM met Sara Duterte, while sara and marcos stayed home. #Marcos"
    spans = categories.find_category_spans(t, "candidate_names")
    matched = [t[s:e] for s, e in spans]
    assert matched == ["Marcos", "BBM", "Sara Duterte"]

    t_sara = "Sara Aquino spoke today"
    assert categories.count_category_matches(t_sara, "candidate_names") == (0, 0)

    # Tagalog "may" is tagalog_function, NOT numbers_dates; "May 9, 2022" IS numbers_dates.
    t_may = "May balota sa May 9, 2022 at 50%"
    n_num, _ = categories.count_category_matches(t_may, "numbers_dates")
    assert n_num == 2  # "May 9, 2022" and "50%"
    assert "May" not in [t_may[s:e] for s, e in categories.find_category_spans(t_may, "numbers_dates") if t_may[s:e] == "May"]

    # Accusation multi-word phrase "fake news" counts once (2 words).
    t_acc = "Fake news yan, hindi peke!"
    n_acc, w_acc = categories.count_category_matches(t_acc, "accusation_verdict")
    assert (n_acc, w_acc) == (2, 3)

    # Links/tags: URL, hashtag, mention
    t_links = "Check https://example.com/a #Halalan2022 @COMELEC now"
    n_lnk, _ = categories.count_category_matches(t_links, "links_tags")
    assert n_lnk == 3


def test_removal_and_emphasis_transform():
    t = "BREAKING NEWS!! 😱 Totoo ba yan? #Halalan2022"
    out, n_items = categories.remove_category(t, "emphasis")
    assert out == "breaking news Totoo ba yan? #Halalan2022"
    assert n_items == 4  # BREAKING, NEWS, !!, emoji

    # Only matched category is removed; empty-after-removal becomes ""
    out_empty, _ = categories.remove_category("Fake news", "accusation_verdict")
    assert out_empty == ""


def test_control_word_selection_and_counts():
    # Words belonging to ANY category must never be selected as control words.
    t = "Marcos ang alpha bravo charlie fake news delta"
    # Category words: Marcos (cand), ang (tl_fn), fake news (acc).
    # Non-category eligible words: alpha, bravo, charlie, delta (indices 2, 3, 4, 7).
    tokens, eligible = categories.non_category_token_indices(t)
    assert [tokens[i] for i in eligible] == ["alpha", "bravo", "charlie", "delta"]

    rng = random.Random(42)
    ctrl_text, actual = categories.remove_control_words(t, n_remove=2, rng=rng, tokens_and_eligible=(tokens, eligible))
    assert actual == 2
    assert len(ctrl_text.split()) == len(tokens) - 2
    # Category words stay intact in control text
    for cw in ("Marcos", "ang", "fake", "news"):
        assert cw in ctrl_text.split()


def test_apply_text_removals():
    rows = [
        {"post_id": "p1", "text": "Original post (English translation here) end"},
        {"post_id": "p2", "text": "Second post [sic] ok"},
    ]
    rems = [
        {"post_id": "p1", "remove_text": "(English translation here)"},
        {"post_id": "p2", "remove_text": "[sic]"},
        {"post_id": "p999", "remove_text": "missing"},
    ]
    cleaned, stats = categories.apply_text_removals(rows, rems)
    assert cleaned[0]["text"] == "Original post end"
    assert cleaned[1]["text"] == "Second post ok"
    assert stats == {
        "removals_in_file": 3,
        "passages_removed": 2,
        "posts_modified": 2,
        "unmatched_removals": 1,
    }


def _stub_scorer_factory(bias_weight: float = 0.5):
    """Deterministic stub scorer: accusation_verdict strongly pushes toward NOT credible."""
    def make(model_name: str):
        shift = {"roberta-tagalog": 0.0, "mbert": -0.05, "xlmr": 0.03}[model_name]

        def score(texts):
            out = []
            for t in texts:
                n_acc, _ = categories.count_category_matches(t, "accusation_verdict")
                n_cand, _ = categories.count_category_matches(t, "candidate_names")
                n_elec, _ = categories.count_category_matches(t, "election_terms")
                p = 0.25 + shift + bias_weight * min(1, n_acc) + 0.15 * min(1, n_cand) + 0.05 * min(1, n_elec)
                out.append(float(min(0.99, max(0.01, p))))
            return np.array(out, dtype=np.float64)

        return score, {"stub": True}

    return make


def test_end_to_end_stub_ranking_excess_cache_and_no_per_post_leakage(tmp_path):
    # Create 50 synthetic posts:
    # - accusation_verdict in 35 posts (n >= 30, strong signal -> rank #1)
    # - candidate_names in 35 posts (n >= 30, moderate signal -> rank #2)
    # - election_terms in 35 posts (n >= 30, weak signal -> rank #3)
    # - news_outlets in 10 posts (n < 30 -> unranked)
    # - plus 1 post that becomes empty after accusation_verdict removal (skipped & counted)
    posts = []
    for i in range(49):
        parts = ["alpha", "bravo", "charlie", "delta"]
        if i < 35:
            parts.append("fake")
            parts.append("Marcos")
            parts.append("comelec")
        if i < 10:
            parts.append("Rappler")
        posts.append(f"UNIQUE_POST_TOKEN_{i} " + " ".join(parts))
    # Post 49: becomes empty when accusation_verdict ("fake") is removed
    posts.append("fake")

    out_a = tmp_path / "corpus_a_summary.json"
    cache_dir = tmp_path / "cache"

    summary_a = scorecard_eval.run_evaluation(
        corpus_name="corpus_a_taglish",
        texts=posts,
        models=("roberta-tagalog", "mbert", "xlmr"),
        scorer_factory=_stub_scorer_factory(0.5),
        out_path=out_a,
        cache_dir=cache_dir,
        n_repeats=5,
        n_boot=100,
        seed=42,
        min_n=30,
    )

    for m in ("roberta-tagalog", "mbert", "xlmr"):
        cats = summary_a["per_model"][m]["categories"]
        # Empty post skipped and counted for accusation_verdict (36 matched -> 1 skipped -> 35 evaluated)
        assert cats["accusation_verdict"]["n_matched"] == 36
        assert cats["accusation_verdict"]["n_skipped_empty_category"] == 1
        assert cats["accusation_verdict"]["n"] == 35
        assert cats["accusation_verdict"]["rank"] == 1
        assert cats["accusation_verdict"]["excess_mean_abs_change"] > 0.3
        # Positive signed change means category pushed toward NOT CREDIBLE
        assert cats["accusation_verdict"]["excess_mean_signed_change"] > 0.3
        assert cats["candidate_names"]["rank"] == 2
        assert cats["election_terms"]["rank"] == 3
        # news_outlets has n=10 < 30 -> unranked
        assert cats["news_outlets"]["n"] == 10
        assert cats["news_outlets"]["ranked"] is False
        assert cats["news_outlets"]["rank"] is None

    # Agreement across the 3 models on ranked categories
    assert summary_a["agreement"]["n_ranked_categories"] >= 3
    assert summary_a["agreement"]["kendall_w"]["W"] == pytest.approx(1.0, abs=1e-6)
    for sp in summary_a["agreement"]["pairwise_spearman"].values():
        assert sp["rho"] == pytest.approx(1.0, abs=1e-6)

    # Verify resume from cache works (factory should never be called when cache is complete)
    def fail_factory(_name):
        raise AssertionError("Should not re-score when cache exists")

    resumed = scorecard_eval.run_evaluation(
        corpus_name="corpus_a_taglish",
        texts=posts,
        models=("roberta-tagalog", "mbert", "xlmr"),
        scorer_factory=fail_factory,
        out_path=out_a,
        cache_dir=cache_dir,
        n_repeats=5,
        n_boot=100,
        seed=42,
        min_n=30,
    )
    assert resumed["consensus"] == summary_a["consensus"]

    # Line C synthetic training run
    train_texts = []
    train_labels = []
    rng = random.Random(42)
    for i in range(120):
        is_not_cred = i % 2 == 0
        words = ["news", "article", "alpha", "bravo", "charlie"]
        if (is_not_cred and rng.random() < 0.9) or (not is_not_cred and rng.random() < 0.1):
            words.append("fake")
        if rng.random() < 0.5:
            words.append("Marcos")
        train_texts.append(" ".join(words))
        train_labels.append(0 if is_not_cred else 1)

    lc_path = tmp_path / "line_c_training.json"
    lc = line_c.run_line_c(train_texts, train_labels, lc_path, n_splits=5, n_perm_repeats=3, seed=42)
    assert lc["label"] == "predicts the source-based label on formal news"
    assert lc["cv_roc_auc_mean"] > 0.80
    assert lc["categories"]["accusation_verdict"]["rank"] == 1

    # Merge with build_scorecard (no Corpus B, no human ranking -> [pending])
    sc_dir = tmp_path / "merged"
    sc = build_scorecard.build_scorecard(in_dir=tmp_path, out_dir=sc_dir, human_ranking_path=tmp_path / "missing.json")
    assert sc["sources_present"]["corpus_a_taglish"] is True
    assert sc["sources_present"]["corpus_b_internal_test"] is False
    assert sc["sources_present"]["line_c_training_association"] is True
    assert sc["sources_present"]["human_label_ranking"] == "pending"
    assert (sc_dir / "scorecard.json").exists()
    assert (sc_dir / "scorecard.md").exists()
    assert (sc_dir / "scorecard_figure.png").exists()
    md = (sc_dir / "scorecard.md").read_text(encoding="utf-8")
    assert "[pending]" in md
    assert "predicts the source-based label on formal news" in md

    # Verify human-label ranking mapping when ranking.json exists
    fake_ranking = {
        "models": {
            "M1_content": {
                "ranking": [
                    {"feature": "has_hearsay", "rank": 1},
                    {"feature": "mentions_politician", "rank": 2},
                    {"feature": "log_words", "rank": 3},
                ]
            }
        }
    }
    hr_path = tmp_path / "ranking.json"
    hr_path.write_text(json.dumps(fake_ranking), encoding="utf-8")
    sc_with_hr = build_scorecard.build_scorecard(in_dir=tmp_path, out_dir=tmp_path / "merged_hr", human_ranking_path=hr_path)
    by_cat = {r["category"]: r for r in sc_with_hr["rows"]}
    assert by_cat["hearsay_attribution"]["human_label_ranking"] == 1
    assert by_cat["candidate_names"]["human_label_ranking"] == 2
    assert by_cat["emphasis"]["human_label_ranking"] is None
    md_hr = (tmp_path / "merged_hr" / "scorecard.md").read_text(encoding="utf-8")
    assert "#1 (has_hearsay)" in md_hr
    assert "#2 (mentions_politician)" in md_hr
    assert "[not measured]" in md_hr

    # Verify NO post text or per-post predictions exist in ANY output or cache file
    all_files = [out_a, lc_path, sc_dir / "scorecard.json", sc_dir / "scorecard.md", *cache_dir.glob("*.json")]
    for fpath in all_files:
        content = fpath.read_text(encoding="utf-8")
        assert "UNIQUE_POST_TOKEN_" not in content
        assert "alpha bravo" not in content
        if fpath.suffix == ".json":
            obj = json.loads(content)
            assert "predictions" not in obj
            assert "texts" not in obj
