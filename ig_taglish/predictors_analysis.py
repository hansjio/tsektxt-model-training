"""Analyze cached Integrated Gradients attributions on the 152 Taglish test posts.

Implements Decisions 1-12 (excluding raw IG execution, which lives in `run_ig_taglish.py`):
- Per-post L1 normalization, @mention/URL dropping, df >= 3, filtered (alnum) + unfiltered lists
- Primary (predicted not credible) and contrast (predicted credible) groups, both directions
- 1,000-resample bootstrap stability (seed 42)
- 6-category word classification -> `ig_taglish/word_categories.csv`
- Cross-model overlap, candidate ranks, Tagalog/Taglish counts, issue-tag coverage check
- Corpus comparison (Decision 10)
- Outputs in `results/taglish/ig_predictors/`: `ig_predictors.json`, `ig_predictors.md`,
  `fig_ig_taglish_top20.png`/`.pdf`, and `PAPER_BLOCK.md`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interpret  # noqa: E402
from build_features import EN_FUNCTION_WORDS, POLITICIANS, TL_FUNCTION_WORDS  # noqa: E402
from faithfulness.categories import (  # noqa: E402
    ACCUSATION_VERDICT,
    CANDIDATE_ALIASES,
    ELECTION_TERMS,
    HEARSAY_ATTRIBUTION,
    NEWS_OUTLETS,
    is_mention_or_url,
)
from ig_taglish.corpus_analysis import (  # noqa: E402
    CORPUS_STOPWORDS,
    DEFAULT_IMPORT_CSV,
    DEFAULT_TEST_CSV,
    analyze_corpus,
    compare_model_list_with_corpus,
)
from ig_taglish.make_figures import plot_top20_primary  # noqa: E402
from ig_taglish.run_ig_taglish import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_METRICS_ROOT,
    MODELS,
    expected_pred_not_credible,
    run_ig_for_all_models,
)

DEFAULT_OUT_DIR = ROOT / "results" / "taglish" / "ig_predictors"
DEFAULT_CATEGORIES_CSV = ROOT / "ig_taglish" / "word_categories.csv"

CATEGORIES_6: Tuple[str, ...] = (
    "political names and entities",
    "election-related terms",
    "Taglish expressions and slang",
    "hashtags and meme phrases",
    "issue-related keywords",
    "function words and other",
)

# If any username or private person's name ever surfaces in IG lists, map it to a masked label here.
PRIVACY_MASK_MAP: Dict[str, str] = {}

MODEL_DISPLAY = {
    "roberta-tagalog": "RoBERTa-Tagalog",
    "mbert": "mBERT",
    "xlmr": "XLM-RoBERTa",
}

# Candidate tokens (lowercase) mapped to canonical candidate surname for cross-model reporting.
CANDIDATE_TOKEN_TO_CANON: Dict[str, str] = {}
for _canon, _aliases in CANDIDATE_ALIASES.items():
    for _a in _aliases:
        for _part in _a.lower().split():
            CANDIDATE_TOKEN_TO_CANON[_part] = _canon
for _canon, _aliases in POLITICIANS.items():
    for _a in _aliases:
        for _part in _a.lower().split():
            CANDIDATE_TOKEN_TO_CANON[_part] = _canon
CANDIDATE_TOKEN_TO_CANON["ferdinand"] = "marcos"

POLITICAL_ENTITY_WORDS: Set[str] = set(CANDIDATE_TOKEN_TO_CANON) | {
    "aquino", "noynoy", "arroyo", "estrada", "trillanes", "delima", "de", "lima",
    "panelo", "roque", "gadiel", "tulfo", "padilla", "cayetano", "villar", "zubiri",
    "pilipinas", "philippines", "philippine", "filipino", "filipinos", "pinoy",
    "senate", "senator", "senado", "senador", "sen", "congress", "congressman", "malacanang", "malacañang",
    "president", "presidential", "vice", "vp", "pres", "gov", "government", "gobyerno",
    "partylist", "party", "liberal", "uniteam", "kakampink", "dds", "dilawan", "loyalists",
    "rappler", "inquirer", "abs-cbn", "abscbn", "gma", "philstar", "cnn", "smni", "net25",
    "verafiles", "tsek", "tsekph", "news5", "tv5", "dzrh", "dzmm", "dzbb", "ptv", "pna",
    "norte", "ilocos", "davao", "manila", "mindanao", "visayas", "luzon",
}

ELECTION_TERM_WORDS: Set[str] = {w.lower() for w in ELECTION_TERMS} | {
    "elections", "voters", "voting", "voted", "votes", "ballots", "campaigns", "campaigning",
    "debates", "debate", "surveys", "poll", "polls", "precinct", "precincts", "vcm", "smartmatic",
    "kandidato", "candidates", "candidate", "aspirant", "aspirants", "presidency", "tandem",
    "endorse", "endorsed", "endorsement", "endorsements", "sortie", "sorties", "miting",
    "avance", "katuwaan", "proclamation", "canvassing", "nominee", "slate", "senatorial",
    "botante", "botohan", "pulso", "pulse", "asia",
}

TAGLISH_EXPR_SLANG_WORDS: Set[str] = {
    "daw", "raw", "umano", "diumano", "sabi", "grabe", "totoo", "totoong", "charot", "char",
    "budol", "lods", "lodz", "lodi", "sana", "naku", "hay", "hoy", "ayaw", "gusto", "alam",
    "talaga", "parang", "baka", "kasi", "naman", "nga", "pala", "lang", "din", "rin", "po",
    "eh", "di", "yung", "ung", "tapos", "ganun", "ganyan", "ganito", "bongga", "kaloka",
    "waley", "havey", "chika", "tsismis", "marites", "basher", "bashers", "trolls", "troll",
    "bayaran", "hakot", "utak", "sabog", "kapal", "galing", "lupet", "lakas", "sobra", "sobrang",
    "hindi", "wala", "walang", "meron", "mayroon", "oo", "sige", "bawal", "pwede", "dapat",
    "kailangan", "buong", "araw", "tao", "pera", "laban", "tulong", "bayan", "pangulo",
}

HASHTAG_MEME_WORDS: Set[str] = {
    "halalan2022", "eleksyon2022", "desisyon2022", "factsfirstph", "abscbnfactcheck",
    "lenikiko2022", "lenikikoalltheway", "letlenilead", "bbmsara2022", "bbmsara",
    "uniteam2022", "phelections2022", "voteph2022", "pilipinas2022", "kulayrosasangbukas",
    "kakampink", "pinklawan", "bangonbayanmuli", "solidbbm", "solidnorth",
}

ISSUE_KEYWORD_WORDS: Set[str] = {w.lower() for w in ACCUSATION_VERDICT} | {
    "news", "media", "fact", "facts", "factcheck", "rating", "false", "misleading", "hoax",
    "fabricated", "doctored", "propaganda", "disinformation", "misinformation", "lies", "lie",
    "mali", "kasinungalingan", "sinungaling", "kalokohan", "corruption", "corrupt", "kurakot",
    "plunder", "ill-gotten", "tallano", "gold", "martial", "law", "taxes", "tax", "bir",
    "estate", "debt", "utang", "inflation", "presyo", "jobs", "trabaho", "education",
    "edukasyon", "health", "vaccine", "vaccination", "card", "covid", "pandemic", "china",
    "west", "sea", "human", "rights", "ejk", "drugs", "droga", "poverty", "mahirap",
    "oligarch", "oligarchs", "dictator", "diktador", "diploma", "oxford", "degree",
    "disqualification", "disqualify", "nuisance", "million", "billion", "trillion",
    "breaking", "confirmed", "official", "opisyal", "report", "statement", "claim",
}

# Language classification for Decision 9 ("count of Tagalog or Taglish words per model")
TAGALOG_TAGLISH_WORDS: Set[str] = (
    set(TL_FUNCTION_WORDS)
    | TAGLISH_EXPR_SLANG_WORDS
    | {
        "eleksyon", "halalan", "boto", "bumoto", "botante", "botohan", "balota", "kampanya",
        "kandidato", "pilipinas", "pangulo", "gobyerno", "senado", "bayan", "tao", "pera",
        "peke", "daya", "dayaan", "mali", "kasinungalingan", "sinungaling", "kurakot",
        "utang", "trabaho", "edukasyon", "droga", "mahirap", "diktador", "opisyal",
        "nating", "natin", "ating", "niyo", "isang", "yan", "noong", "nung", "kayo",
        "kanilang", "kaya", "pong", "nila", "inyong", "hanggang", "silang", "pag", "mula",
        "dito", "diyan", "doon", "niya", "namin", "aming", "inyo", "sya", "ung", "ayon",
        "ngayon", "ngayong", "itong", "iyan", "iyon", "iyong", "anong", "isa", "kapag",
        "naging", "maging", "merong", "aming", "tayo", "tayong", "kami", "sila", "nila",
        "namin", "siya", "siyang", "kanya", "kanyang", "lahat", "bawat", "iba", "ibang",
        "habang", "bago", "dahil", "kundi", "tsaka", "pati", "tulad", "gaya", "mas",
        "pinaka", "tungkol", "nasa", "halalan2022", "eleksyon2022", "desisyon2022",
        "pilipinasdebates2022", "lenikikoalltheway", "kulayrosasangbukas", "bangonbayanmuli",
        "kakampink", "dilawan",
        "pinklawan", "bayaran", "hakot", "marites", "chika", "tsismis", "budol", "charot",
        "naku", "grabe", "totoo", "totoong", "peke", "kalokohan", "buong", "araw", "laban",
        "tulong", "sabihin", "sabi", "daw", "raw", "umano", "diumano",
    }
)

# Curated overrides with clear reasons (verified after inspecting actual IG words; fallback handles any unseen word).
CURATED_WORD_CATEGORIES: Dict[str, Tuple[str, str]] = {
    "2022": ("election-related terms", "Election year reference (2022 Philippine election)"),
    "jr": ("political names and entities", "Name suffix used with Ferdinand Marcos Jr."),
    "uniteam": ("political names and entities", "Marcos-Duterte 2022 electoral coalition name"),
    "kakampink": ("hashtags and meme phrases", "Viral campaign/supporter moniker and hashtag for Robredo"),
    "lenikikoalltheway": ("hashtags and meme phrases", "Campaign slogan hashtag for the Robredo-Pangilinan ticket"),
    "halalan2022": ("hashtags and meme phrases", "Election coverage hashtag (#Halalan2022)"),
    "eleksyon2022": ("hashtags and meme phrases", "Election coverage hashtag (#Eleksyon2022)"),
    "desisyon2022": ("hashtags and meme phrases", "Election coverage hashtag (#Desisyon2022)"),
    "factsfirstph": ("hashtags and meme phrases", "Fact-checking coalition hashtag (#FactsFirstPH)"),
    "abscbnfactcheck": ("hashtags and meme phrases", "Fact-checking unit hashtag (#ABSCBNFactCheck)"),
    "comelec": ("political names and entities", "Commission on Elections, central Philippine election institution"),
    "pilipinas": ("political names and entities", "Country name (Philippines in Filipino/Tagalog)"),
    "philippines": ("political names and entities", "Country name"),
    "philippine": ("political names and entities", "Country/national entity reference"),
    "norte": ("political names and entities", "Province reference (Ilocos Norte) tied to political figures"),
    "asia": ("election-related terms", "Part of polling firm reference (Pulse Asia)"),
    "pulse": ("election-related terms", "Part of polling firm reference (Pulse Asia)"),
    "fake": ("issue-related keywords", "Verdict/misinformation claim keyword"),
    "peke": ("issue-related keywords", "Tagalog verdict/misinformation claim keyword ('fake')"),
    "news": ("issue-related keywords", "Information/media credibility keyword (e.g., 'fake news')"),
    "media": ("issue-related keywords", "Information/media credibility keyword"),
    "breaking": ("issue-related keywords", "Sensationalist news-alert framing word"),
    "vaccination": ("issue-related keywords", "COVID-19 vaccine policy/claim topic"),
    "card": ("issue-related keywords", "Part of 'vaccination card' claim topic"),
    "people": ("function words and other", "General English noun"),
    "own": ("function words and other", "General English modifier/pronoun"),
    "work": ("function words and other", "General English verb/noun"),
    "city": ("function words and other", "General English noun"),
    "via": ("function words and other", "English preposition / attribution marker"),
    "says": ("function words and other", "English reporting verb"),
    "what": ("function words and other", "English interrogative/relative pronoun"),
    "you": ("function words and other", "English second-person pronoun"),
    "who": ("function words and other", "English interrogative/relative pronoun"),
    "it's": ("function words and other", "English contraction (it + is)"),
}


def has_alnum(word: str) -> bool:
    return any(ch.isalnum() for ch in word)


def mask_word(word: str, mask_map: Optional[Dict[str, str]] = None) -> str:
    if mask_map and word in mask_map:
        return mask_map[word]
    return word


def post_filtered_weights(
    rec: dict,
    *,
    drop_non_alnum: bool = True,
    mask_map: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, float], int]:
    """Compute per-post L1-normalized word weights after dropping @mentions and URLs.

    Denominator `z` matches `interpret.post_word_weights` / `faithfulness.metrics.top_words_not_credible`
    (sum of |summed attribution per normalized word| across the post's words).
    Returns (word -> normalized_attr, n_dropped_mention_or_url_occurrences).
    """
    words = rec["words"]
    all_norms: Dict[str, float] = defaultdict(float)
    for x in words:
        all_norms[x["norm"]] += float(x["attr"])
    z = sum(abs(v) for v in all_norms.values()) or 1.0

    raw_by_norm: Dict[str, float] = defaultdict(float)
    dropped_mentions_urls = 0
    for x in words:
        if is_mention_or_url(x["word"]):
            dropped_mentions_urls += 1
            continue
        w = mask_word(x["norm"], mask_map)
        if drop_non_alnum and not has_alnum(w):
            continue
        raw_by_norm[w] += float(x["attr"])

    return {w: val / z for w, val in raw_by_norm.items()}, dropped_mentions_urls


def aggregate_group_lists(
    recs: List[dict],
    *,
    min_df: int = 3,
    top_k: int = 20,
    mask_map: Optional[Dict[str, str]] = None,
) -> dict:
    """Aggregate normalized attributions over `recs`, returning filtered and unfiltered top-20 lists."""
    s_unfilt: Dict[str, float] = defaultdict(float)
    df_unfilt: Dict[str, int] = defaultdict(int)
    dropped_mentions_urls = 0

    for r in recs:
        weights, n_drop = post_filtered_weights(r, drop_non_alnum=False, mask_map=mask_map)
        dropped_mentions_urls += n_drop
        for w, v in weights.items():
            s_unfilt[w] += v
            df_unfilt[w] += 1

    def _build_ranked(alnum_only: bool) -> Tuple[List[dict], List[dict], int, int]:
        rows_pos = []
        rows_neg = []
        for w, tot in s_unfilt.items():
            d = df_unfilt[w]
            if d < min_df:
                continue
            if alnum_only and not has_alnum(w):
                continue
            entry = {
                "word": w,
                "sum_attr": float(tot),
                "mean_attr": float(tot / d),
                "doc_freq": int(d),
            }
            if tot > 0.0:
                rows_pos.append(entry)
            elif tot < 0.0:
                rows_neg.append(entry)
        rows_pos.sort(key=lambda r: (-r["sum_attr"], r["word"]))
        rows_neg.sort(key=lambda r: (r["sum_attr"], r["word"]))
        return rows_pos[:top_k], rows_neg[:top_k], len(rows_pos), len(rows_neg)

    pos_filt, neg_filt, n_q_pos_filt, n_q_neg_filt = _build_ranked(alnum_only=True)
    pos_unfilt, neg_unfilt, n_q_pos_unfilt, n_q_neg_unfilt = _build_ranked(alnum_only=False)

    dropped_non_alnum = sum(1 for w, d in df_unfilt.items() if d >= min_df and not has_alnum(w))

    for rank_i, row in enumerate(pos_filt, start=1):
        row["rank"] = rank_i
    for rank_i, row in enumerate(neg_filt, start=1):
        row["rank"] = rank_i
    for rank_i, row in enumerate(pos_unfilt, start=1):
        row["rank"] = rank_i
    for rank_i, row in enumerate(neg_unfilt, start=1):
        row["rank"] = rank_i

    return {
        "n_posts": len(recs),
        "min_df": min_df,
        "top_k": top_k,
        "dropped_mention_or_url_occurrences": int(dropped_mentions_urls),
        "dropped_non_alnum_words_ge_min_df": int(dropped_non_alnum),
        "n_qualifying_toward_not_credible": int(n_q_pos_filt),
        "n_qualifying_toward_credible": int(n_q_neg_filt),
        "n_qualifying_toward_not_credible_unfiltered": int(n_q_pos_unfilt),
        "n_qualifying_toward_credible_unfiltered": int(n_q_neg_unfilt),
        "toward_not_credible": pos_filt,
        "toward_credible": neg_filt,
        "toward_not_credible_unfiltered": pos_unfilt,
        "toward_credible_unfiltered": neg_unfilt,
    }


def bootstrap_primary_stability(
    recs: List[dict],
    primary_words: List[str],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    min_df: int = 3,
    top_k: int = 20,
    mask_map: Optional[Dict[str, str]] = None,
) -> Dict[str, dict]:
    """Bootstrap post resamples (`n_bootstrap`, `seed`) and compute top-20 share for each primary word."""
    n = len(recs)
    if n == 0 or not primary_words:
        return {w: {"count": 0, "share": 0.0} for w in primary_words}

    post_weights = [
        post_filtered_weights(r, drop_non_alnum=True, mask_map=mask_map)[0]
        for r in recs
    ]
    rng = np.random.default_rng(seed)
    counts = Counter()

    for _ in range(n_bootstrap):
        idxs = rng.integers(0, n, size=n)
        s: Dict[str, float] = defaultdict(float)
        df: Dict[str, int] = defaultdict(int)
        for i in idxs:
            for w, v in post_weights[int(i)].items():
                s[w] += v
                df[w] += 1
        cands = [
            (s[w], w)
            for w in s
            if df[w] >= min_df and s[w] > 0.0
        ]
        cands.sort(key=lambda kv: (-kv[0], kv[1]))
        top_set = {w for _, w in cands[:top_k]}
        for w in primary_words:
            if w in top_set:
                counts[w] += 1

    return {
        w: {"count": int(counts[w]), "share": round(counts[w] / n_bootstrap, 4)}
        for w in primary_words
    }


def classify_word(word: str, hashtag_words: Optional[Set[str]] = None) -> Tuple[str, str]:
    """Assign a listed word to one of the 6 Decision-8 categories plus a short reason."""
    w = word.lower().strip()
    if w in CURATED_WORD_CATEGORIES:
        return CURATED_WORD_CATEGORIES[w]

    if w in CANDIDATE_TOKEN_TO_CANON:
        canon = CANDIDATE_TOKEN_TO_CANON[w].title()
        return ("political names and entities", f"2022 presidential/VP candidate name or alias ({canon})")

    if w in POLITICAL_ENTITY_WORDS or w in {x.lower() for x in NEWS_OUTLETS}:
        return ("political names and entities", "Named political actor, party, institution, place, or outlet")

    if hashtag_words and w in hashtag_words and w not in ELECTION_TERM_WORDS and w not in CORPUS_STOPWORDS:
        return ("hashtags and meme phrases", f"Hashtag or campaign phrase (#{w}) in the corpus")

    if w in HASHTAG_MEME_WORDS:
        return ("hashtags and meme phrases", "Campaign hashtag or viral slogan phrase")

    if w in ELECTION_TERM_WORDS:
        return ("election-related terms", "Election process, voting, polling, or campaign term")

    if w in ISSUE_KEYWORD_WORDS:
        return ("issue-related keywords", "Misinformation claim, verdict, media, or policy issue term")

    if w in TAGLISH_EXPR_SLANG_WORDS and w not in TL_FUNCTION_WORDS:
        return ("Taglish expressions and slang", "Informal Tagalog/Taglish expression, particle, or content word")

    if w in EN_FUNCTION_WORDS or w in TL_FUNCTION_WORDS or w in CORPUS_STOPWORDS:
        return ("function words and other", "English or Tagalog function word / stopword")

    if hashtag_words and w in hashtag_words:
        return ("hashtags and meme phrases", f"Used as hashtag (#{w}) in the corpus")

    return ("function words and other", "General non-category lexical token")


def is_tagalog_or_taglish(word: str) -> bool:
    """Return True if word is Tagalog or Taglish (excluding neutral proper names/English words)."""
    w = word.lower().strip()
    if w in TAGALOG_TAGLISH_WORDS:
        return True
    if w in CANDIDATE_TOKEN_TO_CANON or w in EN_FUNCTION_WORDS:
        return False
    return False


def compute_completeness_metrics(recs: List[dict], tol: float = 0.05) -> dict:
    """Summarize completeness errors, adaptive step counts, and truncation for one model."""
    summary = interpret.completeness_summary(recs, tol=tol)
    steps = [int(r["completeness"]["n_steps"]) for r in recs]
    converged = sum(1 for r in recs if r["completeness"]["converged"])
    truncated = sum(1 for r in recs if r.get("truncated"))
    step_counts = {str(k): int(v) for k, v in sorted(Counter(steps).items())}
    summary["converged_count"] = int(converged)
    summary["unconverged_count"] = int(len(recs) - converged)
    summary["truncated_count"] = int(truncated)
    summary["n_steps_mean"] = round(sum(steps) / len(steps), 2) if steps else 0.0
    summary["n_steps_max"] = int(max(steps)) if steps else 0
    summary["n_steps_counts"] = step_counts
    return summary


def compute_cross_model_comparison(
    primary_rows_by_model: Dict[str, List[dict]],
    corpus: dict,
    models: Sequence[str] = MODELS,
) -> dict:
    """Compute Decision 9 cross-model overlap, candidate ranks, Tagalog/Taglish counts, and issue check."""
    sets = {m: [r["word"] for r in primary_rows_by_model[m]] for m in models}
    pairwise = {}
    for a, b in combinations(models, 2):
        sa, sb = set(sets[a]), set(sets[b])
        inter = sorted(sa & sb)
        union = sa | sb
        pairwise[f"{a}|{b}"] = {
            "jaccard": round(len(inter) / len(union), 4) if union else None,
            "n_shared": len(inter),
            "n_union": len(union),
            "shared_words": inter,
        }

    all_words = sorted(set().union(*(set(v) for v in sets.values())))
    in_all_three = []
    in_exactly_two: Dict[str, List[str]] = {}
    in_only_one: Dict[str, List[str]] = {m: [] for m in models}

    for w in all_words:
        present = [m for m in models if w in set(sets[m])]
        if len(present) == len(models):
            in_all_three.append(w)
        elif len(present) == 2:
            key = "|".join(present)
            in_exactly_two.setdefault(key, []).append(w)
        elif len(present) == 1:
            in_only_one[present[0]].append(w)

    candidate_ranks = {}
    tagalog_taglish_counts = {}
    for m in models:
        c_list = []
        for r in primary_rows_by_model[m]:
            w = r["word"]
            if w in CANDIDATE_TOKEN_TO_CANON:
                c_list.append({
                    "word": w,
                    "candidate": CANDIDATE_TOKEN_TO_CANON[w],
                    "rank": int(r["rank"]),
                    "sum_attr": float(r["sum_attr"]),
                    "doc_freq": int(r["doc_freq"]),
                })
        candidate_ranks[m] = c_list

        tl_words = [r["word"] for r in primary_rows_by_model[m] if is_tagalog_or_taglish(r["word"])]
        tagalog_taglish_counts[m] = {
            "count": len(tl_words),
            "total_listed": len(primary_rows_by_model[m]),
            "words": tl_words,
        }

    # Issue concentration check (Decision 9): only assess if issue tags exist for >= half of 152 posts
    n_posts = int(corpus["n_posts"])
    in_test_issue = corpus["tag_coverage"]["in_taglish_test_csv"]["issue_category"]["count"]
    in_import_issue = corpus["tag_coverage"]["joined_from_annotation_tab_import"]["by_field"]["issue_category"]["count"]
    threshold = n_posts / 2.0
    if in_test_issue >= threshold:
        issue_concentration = {"status": "assessed", "coverage_count": in_test_issue, "n_posts": n_posts}
    else:
        issue_concentration = {
            "status": "not assessed",
            "reason": (
                f"issue_category tags exist for {in_test_issue}/{n_posts} posts in taglish_test.csv "
                f"and {in_import_issue}/{n_posts} ({in_import_issue / n_posts:.1%}) when joined to "
                f"annotation_tab_import.csv, below the 50% ({int(threshold)}/{n_posts}) threshold."
            ),
            "coverage_in_taglish_test_csv": f"{in_test_issue}/{n_posts}",
            "coverage_in_annotation_tab_import": f"{in_import_issue}/{n_posts} ({in_import_issue / n_posts:.1%})",
        }

    return {
        "primary_word_lists": sets,
        "pairwise_jaccard": pairwise,
        "in_all_three": in_all_three,
        "in_exactly_two": in_exactly_two,
        "in_only_one": in_only_one,
        "candidate_names_with_rank": candidate_ranks,
        "tagalog_or_taglish_counts": tagalog_taglish_counts,
        "candidate_concentration_in_issue_categories": issue_concentration,
    }


def _deviations_from_g1_g4(corpus: dict) -> List[str]:
    n_posts = corpus["n_posts"]
    imp_cov = corpus["tag_coverage"]["joined_from_annotation_tab_import"]["by_field"]
    return [
        f"Supplementary test set size is n={n_posts} rather than the 300-500 posts stated in Chapter III, and labels are AI-generated from opened evidence URLs and exact quotes rather than two human annotators.",
        "Platform coverage in taglish_test.csv is X (113) and Facebook (39) only; zero Reddit posts are present.",
        "Because all three models predicted most posts as not credible (137, 145, and 144 of 152), the predicted-credible contrast groups are small (15, 7, and 8 posts), so few or zero words meet the df >= 3 threshold in the contrast groups.",
        "Category taxonomy adds a sixth category ('function words and other') beyond the five categories named in G.1/G.2 because English and Tagalog function words and general lexical items frequently appear among top IG words.",
        "Main tables filter out punctuation-only tokens (tokens with no letter or digit); unfiltered lists including punctuation are retained in ig_predictors.json.",
        "G.1 also specifies applying IG to a stratified sample of 300 internal test articles as a method check; those internal results are already stored separately in results/ig_internal/ and are not re-run in this Taglish-only analysis.",
        (
            f"G.3/G.4 entity, issue, and claim-type tag comparisons are limited: taglish_test.csv omits C.3 tag columns (0/{n_posts}), "
            f"and annotation_tab_import.csv has partial coverage (issue_category {imp_cov['issue_category']['count']}/{n_posts}, "
            f"claim_type {imp_cov['claim_type']['count']}/{n_posts}, candidate_political_actor {imp_cov['candidate_political_actor']['count']}/{n_posts}), "
            "so candidate concentration in issue categories is not assessed."
        ),
    ]


def build_paper_block(payload: dict) -> Tuple[str, int]:
    """Build `PAPER_BLOCK.md` for Section IV.G (<= 450 words prose + 2 tables).

    Returns (markdown_text, prose_word_count).
    """
    n_posts = payload["dataset"]["n_posts"]
    models = payload["models"]
    cross = payload["cross_model"]

    rt = models["roberta-tagalog"]
    mb = models["mbert"]
    xr = models["xlmr"]

    rt_c = rt["completeness"]
    mb_c = mb["completeness"]
    xr_c = xr["completeness"]

    rt_nc = rt["groups"]["pred_not_credible"]["n_posts"]
    mb_nc = mb["groups"]["pred_not_credible"]["n_posts"]
    xr_nc = xr["groups"]["pred_not_credible"]["n_posts"]
    rt_cr = rt["groups"]["pred_credible"]["n_posts"]
    mb_cr = mb["groups"]["pred_credible"]["n_posts"]
    xr_cr = xr["groups"]["pred_credible"]["n_posts"]
    imp_issue = payload["corpus_comparison"]["tag_coverage"]["joined_from_annotation_tab_import"]["by_field"]["issue_category"]

    pw = cross["pairwise_jaccard"]
    shared_all = cross["in_all_three"]
    shared_all_str = ", ".join(shared_all) if shared_all else "none"

    rt_top5 = ", ".join(r["word"] for r in rt["groups"]["pred_not_credible"]["toward_not_credible"][:5])
    mb_top5 = ", ".join(r["word"] for r in mb["groups"]["pred_not_credible"]["toward_not_credible"][:5])
    xr_top5 = ", ".join(r["word"] for r in xr["groups"]["pred_not_credible"]["toward_not_credible"][:5])

    rt_tl = cross["tagalog_or_taglish_counts"]["roberta-tagalog"]["count"]
    mb_tl = cross["tagalog_or_taglish_counts"]["mbert"]["count"]
    xr_tl = cross["tagalog_or_taglish_counts"]["xlmr"]["count"]

    def _cand_summary(m_key: str) -> str:
        items = cross["candidate_names_with_rank"][m_key]
        if not items:
            return "none"
        return ", ".join(f"{it['word']} (#{it['rank']})" for it in items)

    rt_in_corp = payload["corpus_comparison"]["per_model"]["roberta-tagalog"]["n_in_any_corpus_list"]
    mb_in_corp = payload["corpus_comparison"]["per_model"]["mbert"]["n_in_any_corpus_list"]
    xr_in_corp = payload["corpus_comparison"]["per_model"]["xlmr"]["n_in_any_corpus_list"]

    prose_paragraphs = [
        (
            f"Integrated Gradients (padding baseline, 100 to 800 adaptive steps, 5% tolerance, 128-token limit) "
            f"was run on all {n_posts} posts in the supplementary Taglish test set (labels are AI-generated from "
            f"opened evidence URLs and exact quotes; each model was trained with a single seed, seed 42). "
            f"All {rt_c['converged_count']}/{n_posts} posts for RoBERTa-Tagalog (mean relative error {rt_c['rel_error_mean']:.4f}, "
            f"max {rt_c['rel_error_max']:.4f}) and {mb_c['converged_count']}/{n_posts} for mBERT (mean {mb_c['rel_error_mean']:.4f}, "
            f"max {mb_c['rel_error_max']:.4f}) met the 5% completeness tolerance; for XLM-RoBERTa, "
            f"{xr_c['converged_count']}/{n_posts} ({xr_c['share_within_0.05']:.1%}) met tolerance "
            f"(mean {xr_c['rel_error_mean']:.4f}, max {xr_c['rel_error_max']:.4f}, {xr_c['unconverged_count']} unconverged at 800 steps)."
        ),
        (
            f"The models called most posts not credible ({rt_nc}/{n_posts} for RoBERTa-Tagalog, {mb_nc}/{n_posts} for mBERT, "
            f"and {xr_nc}/{n_posts} for XLM-RoBERTa), leaving only {rt_cr}, {mb_cr}, and {xr_cr} posts in the predicted-credible contrast groups. "
            f"After dividing each word's attribution by the post's sum of absolute word attributions, dropping @mentions, URLs, "
            f"and punctuation-only tokens, and requiring document frequency >= 3, the primary top-20 lists pushing toward not credible "
            f"were led by {rt_top5} for RoBERTa-Tagalog, {mb_top5} for mBERT, and {xr_top5} for XLM-RoBERTa (Table A). "
            f"In the small contrast groups, few or no words met df >= 3."
        ),
        (
            f"Cross-model agreement on the primary top-20 lists was modest (Table B): pairwise Jaccard overlaps were "
            f"{pw['roberta-tagalog|mbert']['jaccard']:.2f} (RoBERTa-Tagalog vs mBERT), "
            f"{pw['roberta-tagalog|xlmr']['jaccard']:.2f} (RoBERTa-Tagalog vs XLM-RoBERTa), and "
            f"{pw['mbert|xlmr']['jaccard']:.2f} (mBERT vs XLM-RoBERTa), with {len(shared_all)} words shared by all three models "
            f"({shared_all_str}). Candidate names in the primary lists were {_cand_summary('roberta-tagalog')} for RoBERTa-Tagalog, "
            f"{_cand_summary('mbert')} for mBERT, and {_cand_summary('xlmr')} for XLM-RoBERTa. "
            f"Tagalog or Taglish words accounted for {rt_tl}/{len(rt['groups']['pred_not_credible']['toward_not_credible'])}, "
            f"{mb_tl}/{len(mb['groups']['pred_not_credible']['toward_not_credible'])}, and "
            f"{xr_tl}/{len(xr['groups']['pred_not_credible']['toward_not_credible'])} primary predictors respectively. "
            f"Concentration of candidate names across issue categories was not assessed because issue tags covered only "
            f"{imp_issue['count']}/{n_posts} posts ({imp_issue['share']:.1%}) in annotation records and were absent from the test CSV. "
            f"Comparing against corpus frequencies on the same {n_posts} posts, {rt_in_corp}/20 (RoBERTa-Tagalog), "
            f"{mb_in_corp}/20 (mBERT), and {xr_in_corp}/20 (XLM-RoBERTa) primary predictors also appeared in the corpus top-30 "
            f"content-word or top-20 bigram lists, while the remainder were primarily function words."
        ),
        (
            "These words show what each single-seed model relies on under the collected data, not what is true or false."
        ),
    ]

    prose_text = "\n\n".join(prose_paragraphs)
    prose_word_count = len(prose_text.split())

    # Table 1: Three primary lists (ranks 1..20)
    t1_lines = [
        "**Table A.** Primary top-20 Integrated Gradients predictors toward not credible (within posts predicted not credible; df >= 3; @mentions, URLs, and punctuation removed; `sum` = summed L1-normalized attribution, `boot` = 1,000-resample top-20 share).",
        "",
        "| Rank | RoBERTa-Tagalog (sum, df, boot) | mBERT (sum, df, boot) | XLM-RoBERTa (sum, df, boot) |",
        "| ---: | --- | --- | --- |",
    ]
    for idx in range(20):
        cells = []
        for m in MODELS:
            rows = models[m]["groups"]["pred_not_credible"]["toward_not_credible"]
            if idx < len(rows):
                r = rows[idx]
                cells.append(f"`{r['word']}` ({r['sum_attr']:.2f}, {r['doc_freq']}, {r['bootstrap_top20_share']:.2f})")
            else:
                cells.append("—")
        t1_lines.append(f"| {idx + 1} | " + " | ".join(cells) + " |")

    # Table 2: Overlap table
    t2_lines = [
        "**Table B.** Cross-model overlap of primary top-20 predictor lists.",
        "",
        "| Comparison / Set | Count / Jaccard | Words |",
        "| --- | ---: | --- |",
        f"| RoBERTa-Tagalog \\| mBERT | Jaccard {pw['roberta-tagalog|mbert']['jaccard']:.3f} ({pw['roberta-tagalog|mbert']['n_shared']}/{pw['roberta-tagalog|mbert']['n_union']}) | {', '.join(pw['roberta-tagalog|mbert']['shared_words']) or '—'} |",
        f"| RoBERTa-Tagalog \\| XLM-RoBERTa | Jaccard {pw['roberta-tagalog|xlmr']['jaccard']:.3f} ({pw['roberta-tagalog|xlmr']['n_shared']}/{pw['roberta-tagalog|xlmr']['n_union']}) | {', '.join(pw['roberta-tagalog|xlmr']['shared_words']) or '—'} |",
        f"| mBERT \\| XLM-RoBERTa | Jaccard {pw['mbert|xlmr']['jaccard']:.3f} ({pw['mbert|xlmr']['n_shared']}/{pw['mbert|xlmr']['n_union']}) | {', '.join(pw['mbert|xlmr']['shared_words']) or '—'} |",
        f"| Shared by all three models | {len(shared_all)} | {', '.join(shared_all) or '—'} |",
    ]
    for pair_key, ws in cross["in_exactly_two"].items():
        a, b = pair_key.split("|")
        t2_lines.append(f"| In two only ({MODEL_DISPLAY[a]} & {MODEL_DISPLAY[b]}) | {len(ws)} | {', '.join(ws)} |")
    for m in MODELS:
        ws = cross["in_only_one"][m]
        t2_lines.append(f"| Unique to {MODEL_DISPLAY[m]} | {len(ws)} | {', '.join(ws) or '—'} |")

    doc = "\n".join(
        [
            "### G. Top Predictor and Interpretability Analysis",
            "",
            prose_text,
            "",
            *t1_lines,
            "",
            *t2_lines,
            "",
        ]
    )
    return doc, prose_word_count


def build_markdown_report(payload: dict) -> str:
    """Build complete `ig_predictors.md` containing all required tables and notes."""
    n_posts = payload["dataset"]["n_posts"]
    lines: List[str] = [
        "# Taglish Integrated Gradients Top Predictors (Chapter III, G.1–G.4)",
        "",
        f"- **Dataset**: `taglish_final/taglish_test.csv` (`n={n_posts}`: `{payload['dataset']['label_counts']['0_not_credible']}` not credible, `{payload['dataset']['label_counts']['1_credible']}` credible; labels are AI-generated from opened evidence URLs and exact quotes).",
        "- **Settings**: `max_length=128`, padding-token baseline, target `logit(not_credible) - logit(credible)`, adaptive steps `100..800`, 5% completeness tolerance, single seed (`42`), bootstrap `1,000` resamples (`seed=42`), `min_df=3`.",
        "- **Caveats**: Attributions show what each single-seed frozen model relies on, not ground truth. Main tables drop `@mentions`, URLs, and punctuation-only tokens (no letter or digit); unfiltered lists including punctuation are kept in `ig_predictors.json`.",
        "",
        "## 1. Deviations / Points Not Followed Exactly from G.1–G.4",
        "",
    ]
    for item in payload["deviations_from_g1_g4"]:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "## 2. Prediction Counts (Decision 11 Check) & Completeness",
        "",
        "| Model | n | Pred NC (FP+TP) | Expected FP+TP | Match | Pred Cr | Converged (<=5%) | Unconverged | Mean Rel Err | Median Rel Err | Max Rel Err | Mean Steps | Max Steps | Truncated |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in MODELS:
        md = payload["models"][m]
        c = md["completeness"]
        share_key = f"share_within_{c['tolerance']}"
        lines.append(
            f"| {MODEL_DISPLAY[m]} | {md['n_posts']} | {md['n_pred_not_credible']} | {md['expected_fp_plus_tp']} | "
            f"{md['matches_external_metrics']} | {md['n_pred_credible']} | {c['converged_count']}/{c['n']} ({c[share_key]:.1%}) | "
            f"{c['unconverged_count']} | {c['rel_error_mean']:.4f} | {c['rel_error_median']:.4f} | {c['rel_error_max']:.4f} | "
            f"{c['n_steps_mean']:.1f} | {c['n_steps_max']} | {c['truncated_count']} |"
        )

    lines.extend(["", "## 3. Primary Top-20 Lists (Predicted Not Credible, Toward Not Credible, df >= 3)", ""])
    for m in MODELS:
        grp = payload["models"][m]["groups"]["pred_not_credible"]
        rows = grp["toward_not_credible"]
        lines.append(
            f"### {MODEL_DISPLAY[m]} (n_posts={grp['n_posts']}, qualifying={grp['n_qualifying_toward_not_credible']}, "
            f"dropped @mention/URL={grp['dropped_mention_or_url_occurrences']}, dropped non-alnum df>=3={grp['dropped_non_alnum_words_ge_min_df']})"
        )
        lines.append("")
        if len(rows) < 20:
            lines.append(f"*Note: Only {len(rows)} words qualified at df >= 3.*")
            lines.append("")
        if rows:
            lines.append("| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Bootstrap Top-20 Share | Category |")
            lines.append("| ---: | --- | ---: | ---: | ---: | ---: | --- |")
            for r in rows:
                lines.append(
                    f"| {r['rank']} | `{r['word']}` | {r['sum_attr']:.4f} | {r['mean_attr']:.4f} | {r['doc_freq']} | "
                    f"{r['bootstrap_top20_share']:.3f} ({r['bootstrap_top20_count']}/1000) | {r['category']} |"
                )
        lines.append("")

    lines.extend(["## 4. Opposite Direction on Predicted Not Credible (Toward Credible, df >= 3)", ""])
    for m in MODELS:
        grp = payload["models"][m]["groups"]["pred_not_credible"]
        rows = grp["toward_credible"]
        lines.append(f"### {MODEL_DISPLAY[m]} (n_posts={grp['n_posts']}, qualifying={grp['n_qualifying_toward_credible']})")
        lines.append("")
        if len(rows) < 20:
            lines.append(f"*Note: Only {len(rows)} words qualified with negative summed attribution at df >= 3.*")
            lines.append("")
        if rows:
            lines.append("| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |")
            lines.append("| ---: | --- | ---: | ---: | ---: | --- |")
            for r in rows:
                lines.append(f"| {r['rank']} | `{r['word']}` | {r['sum_attr']:.4f} | {r['mean_attr']:.4f} | {r['doc_freq']} | {r['category']} |")
            lines.append("")

    lines.extend(["## 5. Contrast Group (Predicted Credible, Both Directions, df >= 3)", ""])
    for m in MODELS:
        grp = payload["models"][m]["groups"]["pred_credible"]
        lines.append(
            f"### {MODEL_DISPLAY[m]} (n_posts={grp['n_posts']}, qualifying toward NC={grp['n_qualifying_toward_not_credible']}, "
            f"toward Cr={grp['n_qualifying_toward_credible']}, dropped @mention/URL={grp['dropped_mention_or_url_occurrences']})"
        )
        lines.append("")
        for dir_key, dir_label in (("toward_not_credible", "Toward Not Credible (+)"), ("toward_credible", "Toward Credible (-)")):
            rows = grp[dir_key]
            lines.append(f"**{dir_label}**: " + (f"showing {len(rows)} qualifying words (< 20 due to small group size n={grp['n_posts']} at df >= 3)." if len(rows) < 20 else "top 20."))
            lines.append("")
            if rows:
                lines.append("| Rank | Word | Summed Attr | Mean Attr | Doc Freq | Category |")
                lines.append("| ---: | --- | ---: | ---: | ---: | --- |")
                for r in rows:
                    lines.append(f"| {r['rank']} | `{r['word']}` | {r['sum_attr']:.4f} | {r['mean_attr']:.4f} | {r['doc_freq']} | {r['category']} |")
                lines.append("")

    lines.extend(["## 6. Category Counts per Model (Primary Top-20 Lists)", ""])
    lines.append("| Category | " + " | ".join(MODEL_DISPLAY[m] for m in MODELS) + " |")
    lines.append("| --- | ---: | ---: | ---: |")
    for cat in CATEGORIES_6:
        vals = [str(payload["models"][m]["primary_category_counts"].get(cat, 0)) for m in MODELS]
        lines.append(f"| {cat} | " + " | ".join(vals) + " |")

    cross = payload["cross_model"]
    lines.extend([
        "",
        "## 7. Cross-Model Comparison (G.3)",
        "",
        "### Pairwise Jaccard Overlap & Shared / Unique Words",
        "",
        "| Pair / Subset | Metric / Count | Words |",
        "| --- | --- | --- |",
    ])
    for pair_key, pv in cross["pairwise_jaccard"].items():
        a, b = pair_key.split("|")
        lines.append(f"| {MODEL_DISPLAY[a]} \\| {MODEL_DISPLAY[b]} | Jaccard {pv['jaccard']:.4f} ({pv['n_shared']}/{pv['n_union']}) | {', '.join(pv['shared_words']) or '—'} |")
    lines.append(f"| In all three | {len(cross['in_all_three'])} | {', '.join(cross['in_all_three']) or '—'} |")
    for pair_key, ws in cross["in_exactly_two"].items():
        a, b = pair_key.split("|")
        lines.append(f"| In two only ({MODEL_DISPLAY[a]} & {MODEL_DISPLAY[b]}) | {len(ws)} | {', '.join(ws)} |")
    for m in MODELS:
        lines.append(f"| Only in {MODEL_DISPLAY[m]} | {len(cross['in_only_one'][m])} | {', '.join(cross['in_only_one'][m]) or '—'} |")

    lines.extend(["", "### Candidate Names (with Rank) & Tagalog/Taglish Counts (Primary Lists)", ""])
    lines.append("| Model | Candidate Names (Rank) | Tagalog / Taglish Count | Tagalog / Taglish Words |")
    lines.append("| --- | --- | ---: | --- |")
    for m in MODELS:
        cands = ", ".join(f"{c['word']} (#{c['rank']})" for c in cross["candidate_names_with_rank"][m]) or "none"
        tl = cross["tagalog_or_taglish_counts"][m]
        lines.append(f"| {MODEL_DISPLAY[m]} | {cands} | {tl['count']}/{tl['total_listed']} | {', '.join(tl['words']) or '—'} |")

    ic = cross["candidate_concentration_in_issue_categories"]
    lines.extend([
        "",
        f"- **Candidate concentration in issue categories**: **{ic['status']}** — {ic.get('reason', '')}",
        "",
        "## 8. Corpus Comparison on the 152 Posts (G.4, Descriptive Only)",
        "",
    ])
    corp = payload["corpus_comparison"]
    lines.append("### Platform & Label Counts")
    lines.append("")
    lines.append("| Slice | n | X | Facebook |")
    lines.append("| --- | ---: | ---: | ---: |")
    for sl_key, sl_lbl in (("all_posts", "All posts"), ("not_credible_label_0", "Not credible (label=0)"), ("credible_label_1", "Credible (label=1)")):
        pc = corp["platform_counts"][sl_key]
        n_sl = sum(pc.values())
        lines.append(f"| {sl_lbl} | {n_sl} | {pc.get('x', 0)} | {pc.get('facebook', 0)} |")

    lines.extend(["", "### Tag Coverage (152 Posts)", ""])
    lines.append("| Field | In `taglish_test.csv` | Joined from `annotation_tab_import.csv` |")
    lines.append("| --- | ---: | ---: |")
    for field, vals in corp["tag_coverage"]["in_taglish_test_csv"].items():
        imp_v = corp["tag_coverage"]["joined_from_annotation_tab_import"]["by_field"][field]
        lines.append(f"| `{field}` | {vals['count']}/{n_posts} ({vals['share']:.1%}) | {imp_v['count']}/{n_posts} ({imp_v['share']:.1%}) |")

    lines.extend(["", "### Candidate Mentions by Label", ""])
    lines.append("| Candidate | All Posts (n=152) | Not Credible (n=34) | Credible (n=118) |")
    lines.append("| --- | ---: | ---: | ---: |")
    for cand in POLITICIANS:
        a_c = corp["candidate_mentions"]["all_posts"]["by_candidate"][cand]
        nc_c = corp["candidate_mentions"]["not_credible_label_0"]["by_candidate"][cand]
        cr_c = corp["candidate_mentions"]["credible_label_1"]["by_candidate"][cand]
        lines.append(
            f"| {cand.title()} | {a_c['posts']} ({a_c['share']:.1%}, {a_c['total_mentions']} mentions) | "
            f"{nc_c['posts']} ({nc_c['share']:.1%}) | {cr_c['posts']} ({cr_c['share']:.1%}) |"
        )
    lines.append(
        f"| *Any candidate* | {corp['candidate_mentions']['all_posts']['any_candidate_posts']} ({corp['candidate_mentions']['all_posts']['any_candidate_share']:.1%}) | "
        f"{corp['candidate_mentions']['not_credible_label_0']['any_candidate_posts']} ({corp['candidate_mentions']['not_credible_label_0']['any_candidate_share']:.1%}) | "
        f"{corp['candidate_mentions']['credible_label_1']['any_candidate_posts']} ({corp['candidate_mentions']['credible_label_1']['any_candidate_share']:.1%}) |"
    )

    lines.extend(["", "### Top 30 Content Words (All Posts, Not Credible, Credible)", ""])
    lines.append("| Rank | All Posts (tf, df) | Not Credible (tf, df) | Credible (tf, df) |")
    lines.append("| ---: | --- | --- | --- |")
    for i in range(30):
        c_cells = []
        for sl in ("all_posts", "not_credible_label_0", "credible_label_1"):
            arr = corp["top_30_content_words"][sl]
            c_cells.append(f"`{arr[i]['word']}` ({arr[i]['count']}, {arr[i]['doc_freq']})" if i < len(arr) else "—")
        lines.append(f"| {i + 1} | " + " | ".join(c_cells) + " |")

    lines.extend(["", "### Top 20 Bigrams (All Posts, Not Credible, Credible)", ""])
    lines.append("| Rank | All Posts (tf, df) | Not Credible (tf, df) | Credible (tf, df) |")
    lines.append("| ---: | --- | --- | --- |")
    for i in range(20):
        b_cells = []
        for sl in ("all_posts", "not_credible_label_0", "credible_label_1"):
            arr = corp["top_20_bigrams"][sl]
            b_cells.append(f"`{arr[i]['bigram']}` ({arr[i]['count']}, {arr[i]['doc_freq']})" if i < len(arr) else "—")
        lines.append(f"| {i + 1} | " + " | ".join(b_cells) + " |")

    lines.extend(["", "### Primary-List Predictors vs Corpus Lists (Per Model)", ""])
    lines.append("| Model | In Corpus Top-30 / Top-20 Bigram Lists | Not in Corpus Lists |")
    lines.append("| --- | --- | --- |")
    for m in MODELS:
        pm = corp["per_model"][m]
        lines.append(
            f"| {MODEL_DISPLAY[m]} | ({pm['n_in_any_corpus_list']}/20) {', '.join(pm['in_any_corpus_list']) or '—'} | "
            f"({pm['n_not_in_any_corpus_list']}/20) {', '.join(pm['not_in_any_corpus_list']) or '—'} |"
        )

    lines.append("")
    return "\n".join(lines)


def analyze_all(
    recs_by_model: Dict[str, List[dict]],
    *,
    csv_path: Path = DEFAULT_TEST_CSV,
    import_csv_path: Optional[Path] = DEFAULT_IMPORT_CSV,
    metrics_root: Path = DEFAULT_METRICS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    categories_csv_path: Path = DEFAULT_CATEGORIES_CSV,
    min_df: int = 3,
    top_k: int = 20,
    n_bootstrap: int = 1000,
    seed: int = 42,
    tol: float = 0.05,
    check_external_metrics: bool = True,
    mask_map: Optional[Dict[str, str]] = None,
) -> dict:
    """Run all downstream analyses on IG records and write JSON, MD, CSV, figures, and PAPER_BLOCK."""
    corpus = analyze_corpus(csv_path=csv_path, import_csv_path=import_csv_path, mask_map=mask_map)
    hashtag_words = set(corpus.get("hashtag_words_in_corpus", []))

    models_out: Dict[str, dict] = {}
    primary_rows_by_model: Dict[str, List[dict]] = {}
    listed_words_ordered: List[str] = []
    seen_listed: Set[str] = set()

    for m in MODELS:
        recs = recs_by_model[m]
        pred_nc = [r for r in recs if int(r["pred_label"]) == 0]
        pred_cr = [r for r in recs if int(r["pred_label"]) == 1]

        expected_fp_tp = expected_pred_not_credible(m, metrics_root) if check_external_metrics else len(pred_nc)
        if check_external_metrics and len(pred_nc) != expected_fp_tp:
            raise RuntimeError(
                f"[{m}] Predicted not_credible={len(pred_nc)} != expected FP+TP={expected_fp_tp}"
            )

        grp_nc = aggregate_group_lists(pred_nc, min_df=min_df, top_k=top_k, mask_map=mask_map)
        grp_cr = aggregate_group_lists(pred_cr, min_df=min_df, top_k=top_k, mask_map=mask_map)

        primary_words = [r["word"] for r in grp_nc["toward_not_credible"]]
        boot = bootstrap_primary_stability(
            pred_nc,
            primary_words,
            n_bootstrap=n_bootstrap,
            seed=seed,
            min_df=min_df,
            top_k=top_k,
            mask_map=mask_map,
        )
        for r in grp_nc["toward_not_credible"]:
            w = r["word"]
            r["bootstrap_top20_count"] = boot[w]["count"]
            r["bootstrap_top20_share"] = boot[w]["share"]

        # Categorize every word appearing in any main table for this model
        cat_counts_primary: Counter = Counter()
        for grp, dir_key in (
            (grp_nc, "toward_not_credible"),
            (grp_nc, "toward_credible"),
            (grp_cr, "toward_not_credible"),
            (grp_cr, "toward_credible"),
        ):
            for r in grp[dir_key]:
                cat, _reason = classify_word(r["word"], hashtag_words=hashtag_words)
                r["category"] = cat
                if grp is grp_nc and dir_key == "toward_not_credible":
                    cat_counts_primary[cat] += 1
                if r["word"] not in seen_listed:
                    seen_listed.add(r["word"])
                    listed_words_ordered.append(r["word"])

        primary_rows_by_model[m] = grp_nc["toward_not_credible"]
        models_out[m] = {
            "n_posts": len(recs),
            "n_pred_not_credible": len(pred_nc),
            "n_pred_credible": len(pred_cr),
            "expected_fp_plus_tp": int(expected_fp_tp),
            "matches_external_metrics": bool(len(pred_nc) == expected_fp_tp),
            "completeness": compute_completeness_metrics(recs, tol=tol),
            "groups": {
                "pred_not_credible": grp_nc,
                "pred_credible": grp_cr,
            },
            "primary_category_counts": {cat: int(cat_counts_primary[cat]) for cat in CATEGORIES_6},
        }

    # Write `ig_taglish/word_categories.csv`
    categories_csv_path.parent.mkdir(parents=True, exist_ok=True)
    word_cat_rows = []
    for w in sorted(listed_words_ordered):
        cat, reason = classify_word(w, hashtag_words=hashtag_words)
        word_cat_rows.append({"word": w, "category": cat, "short_reason": reason})
    with categories_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["word", "category", "short_reason"])
        writer.writeheader()
        writer.writerows(word_cat_rows)

    cross_model = compute_cross_model_comparison(primary_rows_by_model, corpus, models=MODELS)
    per_model_corpus = {
        m: compare_model_list_with_corpus([r["word"] for r in primary_rows_by_model[m]], corpus)
        for m in MODELS
    }
    corpus["per_model"] = per_model_corpus

    payload = {
        "schema_version": "1.0",
        "dataset": {
            "n_posts": corpus["n_posts"],
            "label_counts": corpus["label_counts"],
            "label_provenance": "Labels are AI-generated from opened evidence URLs and exact quotes.",
        },
        "settings": {
            "max_length": int(interpret.MAXLEN),
            "n_steps_start": int(interpret.DEFAULT_STEPS),
            "max_steps": int(interpret.MAX_STEPS),
            "completeness_tolerance": float(tol),
            "min_df": int(min_df),
            "top_k": int(top_k),
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
            "target": "logit(not_credible) - logit(credible)",
            "baseline": "pad_token_embeddings",
            "categories": list(CATEGORIES_6),
            "notes": [
                "Attributions show what each single-seed model relies on, not what is true.",
                "Main tables exclude @mentions, URLs, and punctuation-only tokens (no letter or digit); unfiltered lists are kept under *_unfiltered.",
                "Single training seed (42) per model.",
            ],
        },
        "deviations_from_g1_g4": _deviations_from_g1_g4(corpus),
        "models": models_out,
        "cross_model": cross_model,
        "corpus_comparison": corpus,
        "word_categories": word_cat_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ig_predictors.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "ig_predictors.md").write_text(build_markdown_report(payload), encoding="utf-8")
    paper_text, prose_words = build_paper_block(payload)
    (out_dir / "PAPER_BLOCK.md").write_text(paper_text, encoding="utf-8")
    plot_top20_primary(payload, out_dir)
    print(
        f"wrote outputs to {out_dir} and {categories_csv_path} (PAPER_BLOCK prose words={prose_words})",
        file=sys.stderr,
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=DEFAULT_TEST_CSV)
    ap.add_argument("--import-csv", type=Path, default=DEFAULT_IMPORT_CSV)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--metrics-root", type=Path, default=DEFAULT_METRICS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--categories-csv", type=Path, default=DEFAULT_CATEGORIES_CSV)
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-threads", type=int, default=6)
    args = ap.parse_args(argv)

    recs = run_ig_for_all_models(
        csv_path=args.csv,
        cache_dir=args.cache_dir,
        metrics_root=args.metrics_root,
        num_threads=args.num_threads,
    )
    analyze_all(
        recs,
        csv_path=args.csv,
        import_csv_path=args.import_csv,
        metrics_root=args.metrics_root,
        out_dir=args.out_dir,
        categories_csv_path=args.categories_csv,
        min_df=args.min_df,
        top_k=args.top_k,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        mask_map=PRIVACY_MASK_MAP or None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
