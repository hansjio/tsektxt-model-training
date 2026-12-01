"""Frozen T07 content categories and IG word-level categorisation.

Matches `.agy/tasks/T07_predictor_scorecard.md` Decision 2 (word lists imported from
`src/build_features.py`, candidate aliases aligned with `name_audit/text_ops.py`).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_features import (  # noqa: E402
    EN_FUNCTION_WORDS,
    HEARSAY_TERMS as _BF_HEARSAY_TERMS,
    TL_FUNCTION_WORDS,
)

# Precedence order when assigning each word occurrence in `interpret.explain` to one
# mutually exclusive category so shares of words and attribution sum to 1.0.
CATEGORY_PRECEDENCE: Tuple[str, ...] = (
    "links_tags",
    "candidate_names",
    "news_outlets",
    "election_terms",
    "hearsay_attribution",
    "accusation_verdict",
    "numbers_dates",
    "emphasis",
    "tagalog_function",
    "english_function",
)

T07_CATEGORIES: Tuple[str, ...] = (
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

ALL_CATEGORIES: Tuple[str, ...] = T07_CATEGORIES + ("other",)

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


def _compile_word_list(terms: Tuple[str, ...]) -> re.Pattern:
    ordered = sorted(terms, key=len, reverse=True)
    body = "|".join(re.escape(t) for t in ordered)
    return re.compile(rf"(?<![#@/\w])(?:{body})(?!\w)", re.IGNORECASE)


def _compile_candidate_pattern() -> re.Pattern:
    forms: List[str] = []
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
_MENTION_OR_URL_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|@[A-Za-z0-9_.]+)$",
    re.IGNORECASE,
)


def is_mention_or_url(raw_word: str) -> bool:
    """Return True if raw whitespace word is an @mention or URL (Decision 6)."""
    stripped = raw_word.strip("()[]{}\"'“‘”’.,;:!?")
    low = stripped.lower()
    if low.startswith(("http://", "https://", "www.", "@")):
        return True
    return bool(_MENTION_OR_URL_RE.match(stripped))


def _is_link_or_tag_token(tok: str) -> bool:
    low = tok.lower()
    return low.startswith(("http://", "https://", "www.", "#", "@"))


def _is_all_caps_word(tok: str) -> bool:
    if _is_link_or_tag_token(tok):
        return False
    letters = [ch for ch in tok if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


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


def _align_word_spans(text: str, words: List[dict]) -> List[Tuple[int, int]]:
    """Align `interpret.word_scores` entries to character spans in `text`."""
    all_spans = [(m.start(), m.end(), m.group(0)) for m in _WHITESPACE_TOKEN_RE.finditer(text)]
    aligned: List[Tuple[int, int]] = []
    idx = 0
    for w in words:
        target = w["word"]
        while idx < len(all_spans) and all_spans[idx][2] != target:
            idx += 1
        if idx < len(all_spans):
            aligned.append((all_spans[idx][0], all_spans[idx][1]))
            idx += 1
        else:
            aligned.append((-1, -1))
    return aligned


def categorize_ig_words(text: str, words: List[dict]) -> List[str]:
    """Assign each word in `interpret.explain` output to one T07 category or 'other'."""
    if not words:
        return []
    word_spans = _align_word_spans(text, words)
    cat_spans = {cat: find_category_spans(text, cat) for cat in CATEGORY_PRECEDENCE}
    cats: List[str] = []
    for ws, we in word_spans:
        assigned = "other"
        if ws >= 0:
            for cat in CATEGORY_PRECEDENCE:
                if any(ws < se and we > ss for ss, se in cat_spans[cat]):
                    assigned = cat
                    break
        cats.append(assigned)
    return cats
