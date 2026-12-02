"""Corpus frequency, bigram, candidate-mention, platform, and tag-coverage profile
for the 152-post Taglish test set (Decision 10, Chapter III Section G.4).

Descriptive only. Never outputs post text, post IDs, usernames, or private names.
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import interpret  # noqa: E402
from build_features import (  # noqa: E402
    EN_FUNCTION_WORDS,
    POLITICIANS,
    TL_FUNCTION_WORDS,
    _POLITICIAN_RES,
)
from faithfulness.categories import is_mention_or_url  # noqa: E402
from profile_corpus import STOP as PROFILE_STOP  # noqa: E402

DEFAULT_TEST_CSV = Path(r"E:\repos\tsektxt-model-training\data\external\taglish_final\taglish_test.csv")
DEFAULT_IMPORT_CSV = Path(r"E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv")

# Additional English and Tagalog function words / contractions / particles beyond the minimal
# sets in build_features.py and profile_corpus.py, so "content words" and "bigrams" reflect
# substantive lexical items rather than pronouns/prepositions/conjunctions.
EXTRA_FUNCTION_STOPWORDS: Set[str] = {
    # Tagalog pronouns, demonstratives, particles, prepositions, conjunctions, auxiliaries
    "aming", "amin", "ano", "anong", "ating", "atin", "ayon", "bago", "bawat", "dahil",
    "daw", "di", "din", "dito", "diyan", "doon", "eh", "gaya", "habang",
    "hanggang", "hindi", "iba", "ibang", "ikaw", "inyo", "inyong", "isa", "isang",
    "ito", "itong", "iyan", "iyon", "iyong", "ka", "kami", "kanila", "kanilang", "kanya", "kanyang",
    "kapag", "kasi", "kaya", "kayo", "kayong", "kaysa", "ko", "kundi", "kung", "lahat",
    "lang", "maging", "mas", "may", "mayroon", "meron", "merong", "mismo", "mo", "mula", "na",
    "naging", "naman", "namin", "naming", "nang", "nasa", "natin", "nating", "nga",
    "ngayon", "ngayong", "ni", "nila", "nilang", "niya", "niyang", "niyo",
    "niyong", "noong", "nung", "o", "pa", "pag", "pala", "para", "pati", "pero",
    "pinaka", "po", "pong", "raw", "rin", "sa", "saan", "si", "sila", "silang",
    "sino", "siya", "siyang", "sya", "syang", "talaga", "tayo", "tayong",
    "tsaka", "tulad", "tungkol", "ung", "wala", "walang", "yan", "yang",
    "yon", "yong", "yun", "yung",
    # English pronouns, determiners, prepositions, auxiliaries, conjunctions, contractions
    "a", "about", "after", "all", "also", "an", "and", "another", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "being", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't",
    "do", "does", "doesn't", "don't", "down", "during", "each", "even", "every",
    "few", "for", "from", "had", "has", "hasn't", "have", "haven't", "he",
    "he's", "her", "here", "hers", "him", "his", "how", "i", "i'm", "if", "in",
    "into", "is", "isn't", "it", "it's", "its", "just", "many", "may", "me",
    "might", "more", "most", "much", "must", "my", "no", "not", "now", "of",
    "off", "on", "one", "only", "or", "other", "our", "ours", "out", "over",
    "said", "says", "shall", "she", "she's", "should", "so", "some", "still",
    "than", "that", "that's", "the", "their", "theirs", "them", "then", "there",
    "there's", "these", "they", "they're", "this", "those", "through", "to",
    "too", "two", "under", "up", "us", "very", "via", "was", "wasn't", "we",
    "we're", "were", "weren't", "what", "when", "where", "which", "while", "who",
    "whom", "whose", "why", "will", "with", "won't", "would", "wouldn't", "yes",
    "you", "you're", "your", "yours",
}

CORPUS_STOPWORDS: Set[str] = (
    set(EN_FUNCTION_WORDS) | set(TL_FUNCTION_WORDS) | set(PROFILE_STOP) | EXTRA_FUNCTION_STOPWORDS
)


def tokenize_corpus_text(text: str, mask_map: Optional[Dict[str, str]] = None) -> List[str]:
    """Normalize whitespace words matching `interpret._norm`, dropping @mentions, URLs, and non-alnum."""
    out: List[str] = []
    for m in re.finditer(r"\S+", str(text)):
        raw = m.group(0)
        if is_mention_or_url(raw):
            continue
        w = interpret._norm(raw)
        if not any(ch.isalnum() for ch in w):
            continue
        if mask_map and w in mask_map:
            w = mask_map[w]
        out.append(w)
    return out


def extract_hashtag_words(texts: Iterable[str], mask_map: Optional[Dict[str, str]] = None) -> Set[str]:
    """Return normalized words that appear with a leading '#' in the corpus."""
    tags: Set[str] = set()
    for text in texts:
        for m in re.finditer(r"\S+", str(text)):
            raw = m.group(0)
            if raw.startswith("#"):
                w = interpret._norm(raw)
                if any(ch.isalnum() for ch in w):
                    if mask_map and w in mask_map:
                        w = mask_map[w]
                    tags.add(w)
    return tags


def _top_content_words(
    token_lists: List[List[str]],
    top_n: int = 30,
    stopwords: Set[str] = CORPUS_STOPWORDS,
) -> List[dict]:
    tf: Counter = Counter()
    df: Counter = Counter()
    for toks in token_lists:
        seen = set()
        for w in toks:
            if w in stopwords or len(w) <= 1:
                continue
            tf[w] += 1
            seen.add(w)
        for w in seen:
            df[w] += 1
    ranked = sorted(tf.items(), key=lambda kv: (-kv[1], -df[kv[0]], kv[0]))[:top_n]
    return [
        {"rank": i, "word": w, "count": int(cnt), "doc_freq": int(df[w])}
        for i, (w, cnt) in enumerate(ranked, start=1)
    ]


def _top_bigrams(
    token_lists: List[List[str]],
    top_n: int = 20,
    stopwords: Set[str] = CORPUS_STOPWORDS,
) -> List[dict]:
    tf: Counter = Counter()
    df: Counter = Counter()
    for toks in token_lists:
        seen = set()
        for a, b in zip(toks, toks[1:]):
            if a in stopwords or b in stopwords or len(a) <= 1 or len(b) <= 1:
                continue
            bg = f"{a} {b}"
            tf[bg] += 1
            seen.add(bg)
        for bg in seen:
            df[bg] += 1
    ranked = sorted(tf.items(), key=lambda kv: (-kv[1], -df[kv[0]], kv[0]))[:top_n]
    return [
        {"rank": i, "bigram": bg, "count": int(cnt), "doc_freq": int(df[bg])}
        for i, (bg, cnt) in enumerate(ranked, start=1)
    ]


def _candidate_mentions(texts: List[str]) -> dict:
    n = len(texts)
    per_cand: Dict[str, dict] = {}
    any_hit = [False] * n
    for cand in POLITICIANS:
        rx = _POLITICIAN_RES[cand]
        post_cnt = 0
        total_matches = 0
        for idx, t in enumerate(texts):
            hits = rx.findall(t)
            if hits:
                post_cnt += 1
                total_matches += len(hits)
                any_hit[idx] = True
        per_cand[cand] = {
            "posts": int(post_cnt),
            "share": round(post_cnt / n, 4) if n else 0.0,
            "total_mentions": int(total_matches),
        }
    any_posts = sum(1 for x in any_hit if x)
    return {
        "n_posts": n,
        "any_candidate_posts": int(any_posts),
        "any_candidate_share": round(any_posts / n, 4) if n else 0.0,
        "by_candidate": per_cand,
    }


def compute_tag_coverage(
    test_df: pd.DataFrame,
    import_csv_path: Optional[Path] = DEFAULT_IMPORT_CSV,
) -> dict:
    """Compute coverage of politician and issue tags in `test_df` and `annotation_tab_import.csv`."""
    tag_cols = (
        "candidate_political_actor",
        "institution mentioned",
        "issue_category",
        "claim_type",
        "language_pattern",
    )
    n = len(test_df)
    in_test_csv = {
        c: int((test_df[c].astype(str).str.strip() != "").sum()) if c in test_df.columns else 0
        for c in tag_cols
    }

    joined_import: Dict[str, int] = {c: 0 for c in tag_cols}
    matched_rows = 0
    import_available = bool(import_csv_path and import_csv_path.exists())
    if import_available and "post_id" in test_df.columns:
        with import_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            imp_rows = list(csv.DictReader(fh))
        by_pair: Dict[Tuple[str, str], dict] = {}
        by_pid: Dict[str, dict] = {}
        for r in imp_rows:
            pid = (r.get("post_id") or "").strip()
            url = (r.get("url") or "").strip()
            if pid:
                by_pair[(pid, url)] = r
                if pid not in by_pid:
                    by_pid[pid] = r
        urls = test_df["url"].astype(str).tolist() if "url" in test_df.columns else [""] * n
        for pid, url in zip(test_df["post_id"].astype(str).tolist(), urls):
            m = by_pair.get((pid.strip(), url.strip())) or by_pid.get(pid.strip())
            if m:
                matched_rows += 1
                for c in tag_cols:
                    if (m.get(c) or "").strip():
                        joined_import[c] += 1

    return {
        "n_posts": n,
        "in_taglish_test_csv": {
            c: {"count": in_test_csv[c], "share": round(in_test_csv[c] / n, 4) if n else 0.0}
            for c in tag_cols
        },
        "joined_from_annotation_tab_import": {
            "available": import_available,
            "matched_posts": int(matched_rows),
            "by_field": {
                c: {"count": joined_import[c], "share": round(joined_import[c] / n, 4) if n else 0.0}
                for c in tag_cols
            },
        },
    }


def analyze_corpus(
    csv_path: Path = DEFAULT_TEST_CSV,
    import_csv_path: Optional[Path] = DEFAULT_IMPORT_CSV,
    mask_map: Optional[Dict[str, str]] = None,
) -> dict:
    """Compute corpus-level frequencies, bigrams, candidate counts, platforms, and tag coverage."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    labels = [int(float(y)) for y in df["label"].tolist()]
    texts = df["text"].astype(str).tolist()
    platforms = (
        df["platform"].astype(str).str.strip().str.lower().tolist()
        if "platform" in df.columns
        else ["unknown"] * len(df)
    )
    toks_all = [tokenize_corpus_text(t, mask_map=mask_map) for t in texts]

    subsets = {
        "all_posts": list(range(len(df))),
        "not_credible_label_0": [i for i, y in enumerate(labels) if y == 0],
        "credible_label_1": [i for i, y in enumerate(labels) if y == 1],
    }

    top_words = {
        k: _top_content_words([toks_all[i] for i in idxs], top_n=30)
        for k, idxs in subsets.items()
    }
    top_bigrams = {
        k: _top_bigrams([toks_all[i] for i in idxs], top_n=20)
        for k, idxs in subsets.items()
    }
    cand_mentions = {
        k: _candidate_mentions([texts[i] for i in idxs])
        for k, idxs in subsets.items()
    }
    platform_counts = {
        k: dict(sorted(Counter(platforms[i] for i in idxs).items()))
        for k, idxs in subsets.items()
    }
    tag_cov = compute_tag_coverage(df, import_csv_path=import_csv_path)

    return {
        "n_posts": len(df),
        "label_counts": {"0_not_credible": labels.count(0), "1_credible": labels.count(1)},
        "top_30_content_words": top_words,
        "top_20_bigrams": top_bigrams,
        "candidate_mentions": cand_mentions,
        "platform_counts": platform_counts,
        "tag_coverage": tag_cov,
        "hashtag_words_in_corpus": sorted(extract_hashtag_words(texts, mask_map=mask_map)),
    }


def compare_model_list_with_corpus(primary_words: List[str], corpus: dict) -> dict:
    """Compare one model's primary top-20 list against corpus top-30 words and top-20 bigrams."""
    corpus_w_all = {r["word"] for r in corpus["top_30_content_words"]["all_posts"]}
    corpus_w_nc = {r["word"] for r in corpus["top_30_content_words"]["not_credible_label_0"]}
    corpus_w_cr = {r["word"] for r in corpus["top_30_content_words"]["credible_label_1"]}
    corpus_w_any = corpus_w_all | corpus_w_nc | corpus_w_cr

    bigram_tokens_all = {w for r in corpus["top_20_bigrams"]["all_posts"] for w in r["bigram"].split()}
    bigram_tokens_nc = {w for r in corpus["top_20_bigrams"]["not_credible_label_0"] for w in r["bigram"].split()}
    bigram_tokens_cr = {w for r in corpus["top_20_bigrams"]["credible_label_1"] for w in r["bigram"].split()}
    bigram_tokens_any = bigram_tokens_all | bigram_tokens_nc | bigram_tokens_cr

    in_all_words = [w for w in primary_words if w in corpus_w_all]
    in_any_words = [w for w in primary_words if w in corpus_w_any]
    in_any_bigrams = [w for w in primary_words if w in bigram_tokens_any]
    in_any_corpus_list = [w for w in primary_words if w in (corpus_w_any | bigram_tokens_any)]
    not_in_any_corpus_list = [w for w in primary_words if w not in (corpus_w_any | bigram_tokens_any)]

    return {
        "in_corpus_top30_all_posts": in_all_words,
        "in_corpus_top30_any_slice": in_any_words,
        "in_corpus_top20_bigrams_any_slice": in_any_bigrams,
        "in_any_corpus_list": in_any_corpus_list,
        "not_in_any_corpus_list": not_in_any_corpus_list,
        "n_in_corpus_top30_all_posts": len(in_all_words),
        "n_in_any_corpus_list": len(in_any_corpus_list),
        "n_not_in_any_corpus_list": len(not_in_any_corpus_list),
    }
