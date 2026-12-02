"""Name matching, mask/swap/control perturbations, and IG word categories."""
from dataclasses import dataclass
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_features import EN_FUNCTION_WORDS, HEARSAY_TERMS, TL_FUNCTION_WORDS

CANDIDATE_ORDER = [
    "marcos",
    "robredo",
    "duterte",
    "pacquiao",
    "moreno",
    "lacson",
    "sotto",
    "pangilinan",
]

CANDIDATE_SURNAMES = {
    "marcos": "Marcos",
    "robredo": "Robredo",
    "duterte": "Duterte",
    "pacquiao": "Pacquiao",
    "moreno": "Moreno",
    "lacson": "Lacson",
    "sotto": "Sotto",
    "pangilinan": "Pangilinan",
}

CANDIDATE_ALIASES = {
    "marcos": ("marcos", "bongbong", "BBM"),
    "robredo": ("robredo", "leni"),
    "duterte": ("duterte", "digong", "rodrigo"),  # "sara" handled contextually below
    "pacquiao": ("pacquiao",),
    "moreno": ("moreno", "isko"),
    "lacson": ("lacson",),
    "sotto": ("sotto",),
    "pangilinan": ("pangilinan", "kiko"),
}

SWAP_TARGET = {
    CANDIDATE_ORDER[i]: CANDIDATE_SURNAMES[CANDIDATE_ORDER[(i + 1) % len(CANDIDATE_ORDER)]]
    for i in range(len(CANDIDATE_ORDER))
}

CONTROL_TARGETS = {
    "juan_dela_cruz": ("Juan Dela Cruz", "Dela Cruz"),
    "maria_santos": ("Maria Santos", "Santos"),
}

MASK_TOKEN = "kandidato"

# Genuine Philippine and international news outlets and wire services (lowercase normalised forms).
NEWS_OUTLET_OR_WIRE_TERMS = (
    "abante",
    "abs-cbn",
    "abscbn",
    "aljazeera",
    "anc",
    "ap",
    "bandera",
    "bbc",
    "bloomberg",
    "bombo",
    "businessmirror",
    "businessworld",
    "bworld",
    "cbs",
    "cnbc",
    "cnn",
    "dzbb",
    "dzmm",
    "dzrh",
    "forbes",
    "gma",
    "gma-7",
    "gmanews",
    "inquirer",
    "interaksyon",
    "kyodo",
    "malaya",
    "manilabulletin",
    "manilatimes",
    "mindanews",
    "nbc",
    "news5",
    "nikkei",
    "nyt",
    "philstar",
    "pna",
    "ptv",
    "rappler",
    "reuters",
    "sunstar",
    "tv5",
    "untv",
    "verafiles",
    "washpost",
    "wsj",
    "xinhua",
)
_NEWS_OUTLET_SET = frozenset(NEWS_OUTLET_OR_WIRE_TERMS)

_HEARSAY_SINGLE = frozenset(t for t in HEARSAY_TERMS if " " not in t)
_HEARSAY_PHRASES = frozenset(tuple(t.split()) for t in HEARSAY_TERMS if " " in t)
_FUNCTION_WORDS = TL_FUNCTION_WORDS | EN_FUNCTION_WORDS

CATEGORIES = (
    "politician_name",
    "news_outlet_or_wire",
    "hearsay",
    "function_word",
    "number",
    "other",
)

_NUMBER_RE = re.compile(r"^[$₱€£#]?\d+(?:[.,:/-]\d+)*(?:%|st|nd|rd|th|[kmb])?$", re.I)
_WORD_SPAN_RE = re.compile(r"\S+")
_ALPHA_WORD_RE = re.compile(r"\b[^\W\d_](?:[^\W\d_]|['’-])*[^\W\d_]\b|\b[^\W\d_]\b")


def _alias_forms(alias: str) -> tuple[str, ...]:
    """Return allowed capitalised and all-caps surface forms for an alias."""
    cap = alias[0].upper() + alias[1:].lower()
    up = alias.upper()
    return (cap,) if cap == up else (cap, up)


def _build_candidate_regex() -> re.Pattern:
    parts = []
    for cand in CANDIDATE_ORDER:
        forms = []
        for alias in CANDIDATE_ALIASES[cand]:
            forms.extend(re.escape(f) for f in _alias_forms(alias))
        if cand == "duterte":
            dut_forms = "|".join(re.escape(f) for f in _alias_forms("duterte"))
            sara_forms = "|".join(re.escape(f) for f in _alias_forms("sara"))
            forms.append(rf"(?:{sara_forms})(?=\s+(?:{dut_forms})\b)")
        parts.append(rf"(?P<{cand}>\b(?:{'|'.join(forms)})\b)")
    return re.compile("|".join(parts))


_CANDIDATE_RE = _build_candidate_regex()


@dataclass(frozen=True)
class NameMatch:
    """Single matched candidate alias occurrence inside a text."""

    start: int
    end: int
    text: str
    candidate: str


def find_candidate_matches(text: str, max_char_end: int | None = None) -> list[NameMatch]:
    """Find whole-word capitalised/all-caps candidate alias matches in text."""
    matches = []
    for m in _CANDIDATE_RE.finditer(text):
        if max_char_end is not None and m.start() >= max_char_end:
            continue
        cand = m.lastgroup
        matches.append(NameMatch(start=m.start(), end=m.end(), text=m.group(0), candidate=cand))
    return matches


def truncated_char_end(tok, text: str, max_length: int) -> int:
    """Character end offset of the model's truncated input."""
    enc = tok(text, truncation=True, max_length=max_length, return_offsets_mapping=True)
    return max((e for s, e in enc["offset_mapping"] if e > s), default=0)


def _replace_spans(text: str, replacements: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping (start, end, replacement) edits to text."""
    parts = []
    pos = 0
    for start, end, repl in sorted(replacements, key=lambda x: x[0]):
        if start < pos:
            raise ValueError(f"Overlapping span {start} < {pos}")
        parts.append(text[pos:start])
        parts.append(repl)
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _match_case_style(source_text: str, replacement: str) -> str:
    """Preserve all-caps case style when source_text is all-uppercase; otherwise capitalised."""
    return replacement.upper() if source_text.isupper() else replacement


def apply_mask(text: str, matches: list[NameMatch]) -> str:
    """Replace every candidate match with MASK_TOKEN ('kandidato')."""
    return _replace_spans(text, [(m.start, m.end, MASK_TOKEN) for m in matches])


def apply_swap(text: str, matches: list[NameMatch]) -> str:
    """Replace each candidate match with the next candidate's surname, preserving case style."""
    return _replace_spans(
        text,
        [(m.start, m.end, _match_case_style(m.text, SWAP_TARGET[m.candidate])) for m in matches],
    )


def group_candidate_spans(text: str, matches: list[NameMatch]) -> list[tuple[int, int, str, bool]]:
    """Merge consecutive whitespace-separated matches of the same candidate into full-name spans.

    Returns list of (start, end, candidate, is_full_name).
    """
    if not matches:
        return []
    ordered = sorted(matches, key=lambda m: m.start)
    groups: list[tuple[int, int, str, bool]] = []
    cur_start = ordered[0].start
    cur_end = ordered[0].end
    cur_cand = ordered[0].candidate
    cur_count = 1
    for m in ordered[1:]:
        between = text[cur_end : m.start]
        if m.candidate == cur_cand and (between == "" or between.isspace()):
            cur_end = m.end
            cur_count += 1
        else:
            groups.append((cur_start, cur_end, cur_cand, cur_count >= 2))
            cur_start = m.start
            cur_end = m.end
            cur_cand = m.candidate
            cur_count = 1
    groups.append((cur_start, cur_end, cur_cand, cur_count >= 2))
    return groups


def apply_control_swap(
    text: str,
    matches: list[NameMatch],
    full_name: str = "Juan Dela Cruz",
    surname: str = "Dela Cruz",
) -> str:
    """Replace matched candidate names with a neutral control (full_name for multi-word, surname otherwise)."""
    repls = []
    for start, end, _cand, is_full in group_candidate_spans(text, matches):
        target = full_name if is_full else surname
        repls.append((start, end, _match_case_style(text[start:end], target)))
    return _replace_spans(text, repls)


def _is_sentence_initial(text: str, start: int) -> bool:
    """Return True if a word at char offset `start` starts a sentence or text."""
    i = start - 1
    while i >= 0 and text[i] in " \t\"'“‘([":
        if text[i] == "\n":
            return True
        i -= 1
    if i < 0:
        return True
    return text[i] in ".!?\n"


def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < se and end > ss for ss, se in spans)


def find_capitalised_non_name_words(
    text: str,
    matches: list[NameMatch],
    max_char_end: int | None = None,
) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Return (non_sentence_initial, sentence_initial) capitalised non-name word spans."""
    name_spans = [(m.start, m.end) for m in matches]
    non_init, init = [], []
    limit = len(text) if max_char_end is None else min(len(text), max_char_end)
    for m in _ALPHA_WORD_RE.finditer(text[:limit]):
        w = m.group(0)
        if not w[0].isupper():
            continue
        if sum(ch.isalpha() for ch in w) < 2:
            continue
        if _overlaps_any(m.start(), m.end(), name_spans):
            continue
        item = (m.start(), m.end(), w)
        if _is_sentence_initial(text, m.start()):
            init.append(item)
        else:
            non_init.append(item)
    return non_init, init


def apply_control(
    text: str,
    matches_in_trunc: list[NameMatch],
    all_matches: list[NameMatch],
    rng: np.random.Generator,
    max_char_end: int | None = None,
) -> tuple[str, int, int]:
    """Replace `k = len(matches_in_trunc)` capitalised non-name words inside truncated text.

    Prefers non-sentence-initial words, falling back to sentence-initial words if needed.
    Returns (perturbed_text, n_requested, n_replaced).
    """
    k = len(matches_in_trunc)
    if k == 0:
        return text, 0, 0
    non_init, init = find_capitalised_non_name_words(text, all_matches, max_char_end=max_char_end)
    if len(non_init) >= k:
        chosen_idx = rng.choice(len(non_init), size=k, replace=False)
        chosen = [non_init[int(i)] for i in chosen_idx]
    else:
        chosen = list(non_init)
        rem = k - len(chosen)
        if rem > 0 and init:
            take = min(rem, len(init))
            extra_idx = rng.choice(len(init), size=take, replace=False)
            chosen.extend(init[int(i)] for i in extra_idx)
    repls = [(s, e, MASK_TOKEN) for s, e, _ in chosen]
    return _replace_spans(text, repls), k, len(repls)


def _align_word_spans(text: str, words: list[dict]) -> list[tuple[int, int]]:
    """Align `interpret.word_scores` output entries to character spans in `text`."""
    all_spans = [(m.start(), m.end(), m.group(0)) for m in _WORD_SPAN_RE.finditer(text)]
    aligned = []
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


def categorize_words(text: str, words: list[dict]) -> list[str]:
    """Assign each word in `interpret.explain` output to one of the 6 fixed categories."""
    if not words:
        return []
    name_spans = [(m.start, m.end) for m in find_candidate_matches(text)]
    word_spans = _align_word_spans(text, words)

    cats = [None] * len(words)
    # 1. politician_name (highest precedence, matches Decision 4 rules)
    for i, (ws, we) in enumerate(word_spans):
        if ws >= 0 and _overlaps_any(ws, we, name_spans):
            cats[i] = "politician_name"

    # 2. news_outlet_or_wire
    for i, w in enumerate(words):
        if cats[i] is None and w["norm"] in _NEWS_OUTLET_SET:
            cats[i] = "news_outlet_or_wire"

    # 3. hearsay (single-word terms and adjacent 2-word phrases from HEARSAY_TERMS)
    for i, w in enumerate(words):
        if cats[i] is None and w["norm"] in _HEARSAY_SINGLE:
            cats[i] = "hearsay"
    for i in range(len(words) - 1):
        if (words[i]["norm"], words[i + 1]["norm"]) in _HEARSAY_PHRASES:
            if cats[i] is None:
                cats[i] = "hearsay"
            if cats[i + 1] is None:
                cats[i + 1] = "hearsay"

    # 4. function_word, 5. number, 6. other
    for i, w in enumerate(words):
        if cats[i] is not None:
            continue
        norm = w["norm"]
        if norm in _FUNCTION_WORDS:
            cats[i] = "function_word"
        elif _NUMBER_RE.fullmatch(norm):
            cats[i] = "number"
        else:
            cats[i] = "other"
    return cats
