"""Frozen predictor categories (2026-12-01) for the category-removal scorecard.

Imports shared word lists from src/build_features.py without editing it.
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_features import EN_FUNCTION_WORDS, HEARSAY_TERMS as _BF_HEARSAY_TERMS, TL_FUNCTION_WORDS  # noqa: E402

FROZEN_DATE = "2026-12-01"

CATEGORY_ORDER: Tuple[str, ...] = (
    "candidate_names",
    "election_terms",
    "news_outlets",
    "hearsay_attribution",
    "accusation_verdict",
    "numbers_dates",
    "emphasis",
    "links_tags",
    "english_function",
    "tagalog_function",
)

# Candidate aliases from .agy/tasks/T02_name_audit.md decision 4 (whole word, capitalised or all-caps only).
# "sara" matches only when directly followed by "Duterte".
CANDIDATE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "marcos": ("marcos", "bongbong", "BBM"),
    "robredo": ("robredo", "leni"),
    "duterte": ("duterte", "digong", "rodrigo", "sara duterte"),
    "pacquiao": ("pacquiao",),
    "moreno": ("moreno", "isko"),
    "lacson": ("lacson",),
    "sotto": ("sotto",),
    "pangilinan": ("pangilinan", "kiko"),
}

ELECTION_TERMS: Tuple[str, ...] = (
    "comelec",
    "boto",
    "bumoto",
    "halalan",
    "eleksyon",
    "election",
    "vote",
    "voter",
    "balota",
    "ballot",
    "kampanya",
    "campaign",
    "rally",
    "survey",
)

NEWS_OUTLETS: Tuple[str, ...] = (
    "abs-cbn news",
    "abs-cbn",
    "abs cbn",
    "abscbn",
    "gma news",
    "gma network",
    "gmanews",
    "gmanetwork",
    "gma",
    "philippine daily inquirer",
    "inquirer",
    "rappler",
    "philstar",
    "philippine star",
    "pilipino star ngayon",
    "cnn philippines",
    "cnnphilippines",
    "manila bulletin",
    "manilabulletin",
    "news5",
    "tv5",
    "untv",
    "ptv",
    "philippine news agency",
    "pna",
    "vera files",
    "verafiles",
    "tsek.ph",
    "bombo radyo",
    "dzrh",
    "dzmm",
    "dzbb",
    "teleradyo",
    "mindanews",
    "interaksyon",
    "sunstar",
    "pcij",
    "manila times",
    "daily tribune",
    "businessworld",
    "bbc",
    "reuters",
    "associated press",
    "bloomberg",
    "smni",
    "net25",
)

HEARSAY_ATTRIBUTION: Tuple[str, ...] = tuple(_BF_HEARSAY_TERMS) + ("sabi", "according")

ACCUSATION_VERDICT: Tuple[str, ...] = (
    "fake",
    "fake news",
    "peke",
    "totoo",
    "scam",
    "daya",
    "dayaan",
    "cheat",
    "cheating",
)

MONTH_WORDS_UNAMBIGUOUS: Tuple[str, ...] = (
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "enero", "pebrero", "marso", "abril", "mayo", "hunyo", "hulyo",
    "agosto", "setyembre", "oktubre", "nobyembre", "disyembre",
)

MONTH_ABBR_WITH_DAY: Tuple[str, ...] = (
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
)

ENGLISH_FUNCTION: Tuple[str, ...] = tuple(sorted(EN_FUNCTION_WORDS))
TAGALOG_FUNCTION: Tuple[str, ...] = tuple(sorted(TL_FUNCTION_WORDS))


def _compile_word_list(terms: Tuple[str, ...], ignore_case: bool = True) -> re.Pattern:
    ordered = sorted(terms, key=len, reverse=True)
    body = "|".join(re.escape(t) for t in ordered)
    flags = re.IGNORECASE if ignore_case else 0
    return re.compile(rf"(?<![#@/\w])(?:{body})(?!\w)", flags)


def _compile_candidate_pattern() -> re.Pattern:
    forms: List[str] = []
    # Longest first so "Sara Duterte" matches as one span before "Duterte".
    for aliases in CANDIDATE_ALIASES.values():
        for alias in aliases:
            if alias == "sara duterte":
                forms.append(r"(?:Sara|SARA)\s+(?:Duterte|DUTERTE)")
            elif alias == "BBM":
                forms.append(r"(?:BBM|Bbm)")
            else:
                forms.append(rf"(?:{re.escape(alias.capitalize())}|{re.escape(alias.upper())})")
    forms.sort(key=len, reverse=True)
    return re.compile(r"(?<![#@/\w])(?:" + "|".join(forms) + r")(?!\w)")


_MONTH_FULL_BODY = "|".join(re.escape(m) for m in MONTH_WORDS_UNAMBIGUOUS)
_MONTH_ABBR_BODY = "|".join(re.escape(m) for m in MONTH_ABBR_WITH_DAY)

CATEGORY_PATTERNS: Dict[str, re.Pattern] = {
    "candidate_names": _compile_candidate_pattern(),
    "election_terms": _compile_word_list(ELECTION_TERMS),
    "news_outlets": _compile_word_list(NEWS_OUTLETS),
    "hearsay_attribution": _compile_word_list(HEARSAY_ATTRIBUTION),
    "accusation_verdict": _compile_word_list(ACCUSATION_VERDICT),
    "numbers_dates": re.compile(
        rf"(?<![#@/\w])(?:"
        rf"\d+(?:[.,:/-]\d+)*(?:%|st|nd|rd|th)?"
        rf"|(?:{_MONTH_ABBR_BODY})\.?\s+\d{{1,2}}(?:,?\s+\d{{2,4}})?"
        rf"|\d{{1,2}}\s+(?:{_MONTH_ABBR_BODY})\.?(?:,?\s+\d{{2,4}})?"
        rf"|(?:{_MONTH_FULL_BODY})"
        rf")(?!\w)",
        re.IGNORECASE,
    ),
    "links_tags": re.compile(
        r"https?://\S+|www\.\S+|(?<![\w/])#[A-Za-z0-9_]+|(?<![\w.])@[A-Za-z0-9_.]+",
        re.IGNORECASE,
    ),
    "english_function": _compile_word_list(ENGLISH_FUNCTION),
    "tagalog_function": _compile_word_list(TAGALOG_FUNCTION),
}

_PUNCT_RUN_RE = re.compile(r"[!?]{2,}")
_EMOJI_RE = re.compile(
    r"[\U0001F1E6-\U0001F1FF]{2}|[\U0001F300-\U0001FAFF\u2600-\u27BF\u231A-\u23FF]"
)
_WHITESPACE_TOKEN_RE = re.compile(r"\S+")
_MULTI_WS_RE = re.compile(r"\s+")


def _is_link_or_tag_token(tok: str) -> bool:
    low = tok.lower()
    return low.startswith(("http://", "https://", "www.", "#", "@"))


def _is_all_caps_word(tok: str) -> bool:
    if _is_link_or_tag_token(tok):
        return False
    letters = [ch for ch in tok if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


def normalize_spaces(text: str) -> str:
    return _MULTI_WS_RE.sub(" ", text).strip()


def find_category_spans(text: str, category: str) -> List[Tuple[int, int]]:
    """Return sorted character spans (start, end) matched by `category` in `text`."""
    if category == "emphasis":
        spans: List[Tuple[int, int]] = []
        for m in _WHITESPACE_TOKEN_RE.finditer(text):
            if _is_all_caps_word(m.group()):
                spans.append((m.start(), m.end()))
        for m in _PUNCT_RUN_RE.finditer(text):
            spans.append((m.start(), m.end()))
        for m in _EMOJI_RE.finditer(text):
            spans.append((m.start(), m.end()))
        spans.sort()
        return spans
    rx = CATEGORY_PATTERNS[category]
    return [(m.start(), m.end()) for m in rx.finditer(text)]


def count_category_matches(text: str, category: str) -> Tuple[int, int]:
    """Return (n_matches, n_words_or_items) for `category` in `text`."""
    if category == "emphasis":
        n_caps = sum(1 for m in _WHITESPACE_TOKEN_RE.finditer(text) if _is_all_caps_word(m.group()))
        n_punct = len(_PUNCT_RUN_RE.findall(text))
        n_emoji = len(_EMOJI_RE.findall(text))
        total = n_caps + n_punct + n_emoji
        return total, total
    rx = CATEGORY_PATTERNS[category]
    matches = list(rx.finditer(text))
    if not matches:
        return 0, 0
    n_words = sum(max(1, len(m.group().split())) for m in matches)
    return len(matches), n_words


def remove_category(text: str, category: str) -> Tuple[str, int]:
    """Remove/neutralise every match of `category` in `text`.

    For `emphasis`: lowercase 3+ letter all-caps words and drop repeated !/? runs and emojis.
    For all other categories: delete every matched span.
    Returns (perturbed_text, n_words_or_items_removed).
    """
    if category == "emphasis":
        n_items = 0
        parts: List[str] = []
        last = 0
        for m in _WHITESPACE_TOKEN_RE.finditer(text):
            parts.append(text[last:m.start()])
            tok = m.group()
            if _is_all_caps_word(tok):
                tok = tok.lower()
                n_items += 1
            n_p = len(_PUNCT_RUN_RE.findall(tok))
            if n_p:
                tok = _PUNCT_RUN_RE.sub("", tok)
                n_items += n_p
            n_e = len(_EMOJI_RE.findall(tok))
            if n_e:
                tok = _EMOJI_RE.sub("", tok)
                n_items += n_e
            parts.append(tok)
            last = m.end()
        parts.append(text[last:])
        return normalize_spaces("".join(parts)), n_items

    rx = CATEGORY_PATTERNS[category]
    matches = list(rx.finditer(text))
    if not matches:
        return normalize_spaces(text), 0
    n_words = sum(max(1, len(m.group().split())) for m in matches)
    out = rx.sub(" ", text)
    return normalize_spaces(out), n_words


def non_category_token_indices(text: str) -> Tuple[List[str], List[int]]:
    """Return (whitespace_tokens, indices_belonging_to_no_category)."""
    tokens = [(m.start(), m.end(), m.group()) for m in _WHITESPACE_TOKEN_RE.finditer(text)]
    all_spans: List[Tuple[int, int]] = []
    for cat in CATEGORY_ORDER:
        all_spans.extend(find_category_spans(text, cat))

    eligible: List[int] = []
    for idx, (ws, we, tok) in enumerate(tokens):
        if not any(ch.isalnum() for ch in tok):
            continue
        overlaps = any(s < we and ws < e for s, e in all_spans)
        if not overlaps:
            eligible.append(idx)
    return [t[2] for t in tokens], eligible


def remove_control_words(
    text: str,
    n_remove: int,
    rng: random.Random,
    tokens_and_eligible: Optional[Tuple[List[str], List[int]]] = None,
) -> Tuple[str, int]:
    """Remove `n_remove` random words belonging to NO category from `text`.

    Returns (perturbed_text, actual_n_removed).
    """
    if n_remove <= 0:
        return normalize_spaces(text), 0
    tokens, eligible = tokens_and_eligible if tokens_and_eligible is not None else non_category_token_indices(text)
    k = min(n_remove, len(eligible))
    if k == 0:
        return normalize_spaces(text), 0
    drop = set(rng.sample(eligible, k))
    kept = [tok for i, tok in enumerate(tokens) if i not in drop]
    return normalize_spaces(" ".join(kept)), k


def extract_category_features(text: str) -> Dict[str, float]:
    """Compute presence (0/1) and rate (matches / n_words) for all 10 categories."""
    n_words = max(1, len(text.split()))
    feats: Dict[str, float] = {}
    for cat in CATEGORY_ORDER:
        n_matches, _ = count_category_matches(text, cat)
        feats[f"presence_{cat}"] = 1.0 if n_matches > 0 else 0.0
        feats[f"rate_{cat}"] = float(n_matches) / float(n_words)
    return feats


def apply_text_removals(
    rows: List[dict],
    removals: List[dict],
    id_col: str = "post_id",
    text_col: str = "text",
) -> Tuple[List[dict], dict]:
    """Delete passages listed in `removals` (post_id, remove_text) from `rows` without modifying input dicts."""
    out_rows = [{id_col: r[id_col], text_col: str(r[text_col])} for r in rows]
    by_pid: Dict[str, List[int]] = {}
    for idx, r in enumerate(out_rows):
        by_pid.setdefault(str(r[id_col]), []).append(idx)

    passages_removed = 0
    unmatched = 0
    modified_indices = set()
    for rem in removals:
        pid = str(rem["post_id"])
        passage = str(rem["remove_text"])
        matched = False
        for idx in by_pid.get(pid, []):
            if passage and passage in out_rows[idx][text_col]:
                out_rows[idx][text_col] = out_rows[idx][text_col].replace(passage, " ")
                modified_indices.add(idx)
                passages_removed += 1
                matched = True
                break
        if not matched:
            unmatched += 1

    for r in out_rows:
        r[text_col] = normalize_spaces(r[text_col])

    stats = {
        "removals_in_file": len(removals),
        "passages_removed": passages_removed,
        "posts_modified": len(modified_indices),
        "unmatched_removals": unmatched,
    }
    return out_rows, stats
