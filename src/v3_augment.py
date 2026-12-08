"""Revision v3 training-only data transformations (never touches val, test, or Taglish test).

Provides three deterministic transforms built strictly from train.csv:
1. Counterfactual negation pairs (mined clean label=1 epistemic sentences + disjoint Filipino/Taglish/English claim pairs).
2. Political-entity-swap twin generation for logit-invariance training.
3. Dateline stripping and sentence-aligned short-window (30-90 word) cropping.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

import pandas as pd

# Held-out phrases from diagnostics_v2.py that must NEVER appear in training counterfactuals
HELD_OUT_DIAGNOSTIC_SUBSTRINGS = (
    "ahensya na totoo ang impormasyon",
    "kumakalat na balita tungkol sa ayuda",
    "disbursement report today",
)

# Leading news datelines / wire tags (stripped only when short-window cropping is active)
DATELINE_PATTERNS = [
    re.compile(r"^[A-Z][A-Za-z0-9.,\s]{1,45}\([A-Z]{2,12}\)\s*[-–—:]+\s*"),
    re.compile(r"^[A-Z]{3,}[A-Z0-9.,\s]{0,35}\s*[-–—:]+\s*"),
    re.compile(r"^\((?:UPDATED|WATCH|LOOK|READ|Eagle News|PNA)\)\s*[-–—:]?\s*", re.I),
]

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Curated Philippine political-entity swap pools (grouped by syntactic slot)
FULL_NAME_POOL = [
    "Rodrigo Duterte",
    "Leni Robredo",
    "Bongbong Marcos",
    "Ferdinand Marcos Jr.",
    "Sara Duterte",
    "Noynoy Aquino",
    "Cory Aquino",
    "Antonio Trillanes",
    "Leila De Lima",
    "Manny Pacquiao",
    "Isko Moreno",
    "Ping Lacson",
    "Risa Hontiveros",
    "Grace Poe",
    "Jejomar Binay",
    "Gloria Macapagal Arroyo",
    "Joseph Estrada",
    "Mar Roxas",
    "Bong Go",
    "Bato Dela Rosa",
    "Alan Peter Cayetano",
    "Juan Dela Cruz",
    "Maria Santos",
]

SURNAME_POOL = [
    "Duterte",
    "Robredo",
    "Marcos",
    "Aquino",
    "Trillanes",
    "De Lima",
    "Pacquiao",
    "Binay",
    "Estrada",
    "Roxas",
    "Cayetano",
    "Hontiveros",
    "Lacson",
    "Poe",
    "Arroyo",
    "Dela Cruz",
    "Santos",
]

ALIAS_POOL = ["BBM", "Digong", "PNoy", "VP Leni", "Juan Dela Cruz", "Maria Santos"]

# Entity families so full name + surname can be swapped consistently within one document
ENTITY_FAMILIES = [
    {"full": ["Rodrigo Duterte"], "surname": ["Duterte"], "alias": ["Digong"]},
    {"full": ["Sara Duterte"], "surname": ["Duterte"], "alias": []},
    {"full": ["Leni Robredo"], "surname": ["Robredo"], "alias": ["VP Leni"]},
    {"full": ["Bongbong Marcos", "Ferdinand Marcos Jr."], "surname": ["Marcos"], "alias": ["BBM"]},
    {"full": ["Noynoy Aquino", "Cory Aquino"], "surname": ["Aquino"], "alias": ["PNoy"]},
    {"full": ["Antonio Trillanes"], "surname": ["Trillanes"], "alias": []},
    {"full": ["Leila De Lima"], "surname": ["De Lima"], "alias": []},
    {"full": ["Manny Pacquiao"], "surname": ["Pacquiao"], "alias": []},
    {"full": ["Isko Moreno"], "surname": ["Moreno"], "alias": []},
    {"full": ["Ping Lacson"], "surname": ["Lacson"], "alias": []},
    {"full": ["Risa Hontiveros"], "surname": ["Hontiveros"], "alias": []},
    {"full": ["Grace Poe"], "surname": ["Poe"], "alias": []},
    {"full": ["Jejomar Binay"], "surname": ["Binay"], "alias": []},
    {"full": ["Gloria Macapagal Arroyo"], "surname": ["Arroyo"], "alias": []},
    {"full": ["Joseph Estrada"], "surname": ["Estrada"], "alias": []},
    {"full": ["Mar Roxas"], "surname": ["Roxas"], "alias": []},
    {"full": ["Bong Go"], "surname": ["Go"], "alias": []},
    {"full": ["Bato Dela Rosa"], "surname": ["Dela Rosa"], "alias": []},
    {"full": ["Alan Peter Cayetano"], "surname": ["Cayetano"], "alias": []},
    {"full": ["Juan Dela Cruz"], "surname": ["Dela Cruz"], "alias": ["Juan Dela Cruz"]},
    {"full": ["Maria Santos"], "surname": ["Santos"], "alias": ["Maria Santos"]},
]

# Precompiled regexes sorted longest-first to avoid partial matches
_ALL_ENTITY_TERMS = sorted(
    {t for fam in ENTITY_FAMILIES for grp in ("full", "alias", "surname") for t in fam[grp]},
    key=len,
    reverse=True,
)
_ENTITY_TERM_TO_FAM = {
    t.lower(): (idx, grp)
    for idx, fam in enumerate(ENTITY_FAMILIES)
    for grp in ("full", "alias", "surname")
    for t in fam[grp]
}
ANY_ENTITY_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(t) for t in _ALL_ENTITY_TERMS) + r")(?!\w)"
)

# Epistemic negation mining rules strictly on train.csv label=1 sentences
_NEG_GUARD_RE = re.compile(
    r"\b(?:hindi|di|hinde|wala|walang|huwag|wag|not|never|no|neither|nor|none|nothing|"
    r"cant|cannot|dont|didnt|isnt|wasnt|arent|wont|wouldnt)\b",
    re.I,
)
_EPISTEMIC_CONTEXT_RE = re.compile(
    r"\b(?:report|statement|news|claim|document|record|story|memo|memorandum|order|"
    r"advisory|announcement|data|ulat|balita|pahayag|dokumento|impormasyon|kasunduan|"
    r"anunsyo|datos|rehistro|proyekto|programa|official|opisyal|agency|ahensya|"
    r"department|kagawaran|doh|deped|comelec|nbi|pnp|coa|bsp|dswd|dilg|malacanang|palace)\b",
    re.I,
)
_MINE_EVENT_EXCLUSIONS = re.compile(
    r"\bconfirmed\s+(?:dead|killed|cases?|positive|infected|death|fatalit(?:y|ies)|injured)\b",
    re.I,
)


def _negate_match(prefix_neg: str):
    def _fn(m: re.Match[str]) -> str:
        w = m.group(0)
        neg_w = prefix_neg.capitalize() if w[0].isupper() else prefix_neg
        return f"{neg_w} {w[0].lower()}{w[1:]}"
    return _fn


_MINE_TRANSFORMS: list[tuple[re.Pattern[str], object]] = [
    (re.compile(r"\bkinumpirma\b", re.I), _negate_match("hindi")),
    (re.compile(r"\bnakumpirma\b", re.I), _negate_match("hindi")),
    (re.compile(r"\bkumpirmado\b", re.I), _negate_match("hindi")),
    (re.compile(r"\bpinatotohanan\b", re.I), _negate_match("hindi")),
    (re.compile(r"\b(has|have|was|were)\s+confirmed\b", re.I), r"\1 not confirmed"),
    (re.compile(r"\b(has|have|was|were|is|are)\s+(verified|accurate|authentic|factual)\b", re.I), r"\1 not \2"),
    (re.compile(r"\b(is|are|was|were)\s+true\b", re.I), r"\1 not true"),
]

# Domain-coherent (source, topic) pairs for Filipino/Taglish and English counterfactuals
# (strictly disjoint from diagnostics_v2.py test sentences)
_TL_SOURCE_TOPICS = [
    ("DOH", "iskedyul ng pagbabakuna sa barangay"),
    ("DOH", "panuntunan sa libreng check-up sa health center"),
    ("DepEd", "bagong memorandum tungkol sa pasukan"),
    ("DepEd", "bagong guidelines para sa scholarship"),
    ("PAGASA", "pinalabas na advisory sa bagyo"),
    ("PAGASA", "babala ukol sa malakas na pag-ulan"),
    ("BSP", "abiso tungkol sa bagong disenyo ng barya"),
    ("DSWD", "talaan ng pensyon ng mga senior"),
    ("DSWD", "listahan ng benepisyaryo ng programang pangkabuhayan"),
    ("DILG", "direktiba ukol sa curfew sa komunidad"),
    ("NBI", "ulat ukol sa operasyon laban sa scam"),
    ("COA", "resulta ng opisyal na audit sa munisipyo"),
    ("DTI", "abiso sa presyo ng mga pangunahing bilihin"),
    ("DOTr", "panuntunan sa pasahe ng pampublikong sasakyan"),
    ("COMELEC", "ulat ukol sa rehistro ng botante"),
    ("PNP", "ulat ukol sa seguridad sa paliparan"),
    ("Malacañang", "anunsyo sa suspensyon ng pasok"),
    ("kagawaran", "dokumentong may pirma ng kalihim"),
    ("komisyon", "resulta ng opisyal na inspeksyon"),
    ("tanggapan", "ulat tungkol sa programang pabahay"),
]
_EN_SOURCE_TOPICS = [
    ("health department", "updated vaccination schedule"),
    ("health department", "hospital capacity bulletin"),
    ("education ministry", "revised tuition subsidy guidelines"),
    ("education ministry", "school calendar memorandum"),
    ("weather bureau", "storm warning bulletin"),
    ("central bank", "banknote circulation notice"),
    ("audit commission", "municipal procurement audit summary"),
    ("transport agency", "public transit fare matrix"),
    ("electoral commission", "voter registration tally"),
    ("labor office", "minimum wage resolution"),
    ("trade department", "price freeze advisory"),
    ("coast guard", "maritime travel advisory"),
]


@dataclass(frozen=True)
class CounterfactualPair:
    affirmative: str
    negated: str
    origin: str


@dataclass(frozen=True)
class NeutralNegationDistractor:
    text: str
    label: int  # always 1 (credible) despite incidental negation clause
    origin: str


def strip_dateline(text: str) -> str:
    cur = str(text).strip()
    for rx in DATELINE_PATTERNS:
        nxt = rx.sub("", cur, count=1).strip()
        if nxt and len(nxt.split()) >= 10:
            cur = nxt
    return cur


def crop_short_window(
    text: str,
    rng: random.Random,
    min_words: int = 30,
    max_words: int = 90,
) -> str:
    """Strip news datelines and sample a sentence-aligned 30-90 word window."""
    cur = strip_dateline(text)
    words = cur.split()
    if len(words) <= max_words:
        return cur
    sents = [s.strip() for s in SENT_SPLIT_RE.split(cur) if s.strip()]
    if len(sents) <= 1:
        return " ".join(words[:max_words])

    # 50% start from sentence 0 (preserves core claim without dateline), 50% from first half
    if rng.random() < 0.5:
        start = 0
    else:
        max_start = max(0, (len(sents) // 2) - 1)
        start = rng.randint(0, max_start)

    acc: list[str] = []
    wc = 0
    for s in sents[start:]:
        sw = len(s.split())
        if acc and wc + sw > max_words:
            break
        acc.append(s)
        wc += sw
        if wc >= min_words and rng.random() < 0.45:
            break

    out = " ".join(acc).strip()
    out_words = out.split()
    if len(out_words) > max_words:
        out = " ".join(out_words[:max_words])
    elif len(out_words) < 10:
        out = " ".join(words[:max_words])
    return out


def extract_entity_window(text: str, rng: random.Random, max_words: int = 85) -> str:
    """Extract a <=max_words sentence window guaranteed to include a political entity mention."""
    cur = strip_dateline(text)
    words = cur.split()
    if len(words) <= max_words:
        return cur
    sents = [s.strip() for s in SENT_SPLIT_RE.split(cur) if s.strip()]
    ent_idxs = [i for i, s in enumerate(sents) if ANY_ENTITY_RE.search(s)]
    if ent_idxs:
        anchor = rng.choice(ent_idxs)
        acc = [sents[anchor]]
        wc = len(acc[0].split())
        left, right = anchor - 1, anchor + 1
        while (left >= 0 or right < len(sents)) and wc < max_words:
            if right < len(sents) and wc + len(sents[right].split()) <= max_words:
                acc.append(sents[right])
                wc += len(sents[right].split())
                right += 1
            elif left >= 0 and wc + len(sents[left].split()) <= max_words:
                acc.insert(0, sents[left])
                wc += len(sents[left].split())
                left -= 1
            else:
                break
        out = " ".join(acc).strip()
        if len(out.split()) <= max_words and ANY_ENTITY_RE.search(out):
            return out
    # Word-level window centered on first entity match
    m = ANY_ENTITY_RE.search(cur)
    if m:
        prefix_wc = len(cur[:m.start()].split())
        lo = max(0, prefix_wc - max_words // 3)
        return " ".join(words[lo : lo + max_words])
    return " ".join(words[:max_words])


def swap_political_entity(text: str, rng: random.Random) -> str | None:
    """Replace political-figure mentions in text with a different entity of matched slot."""
    matches = list(ANY_ENTITY_RE.finditer(text))
    if not matches:
        return None

    # Pick one source entity family present in the text (prefer full-name mentions first)
    present_fams: list[tuple[int, str]] = []
    for m in matches:
        info = _ENTITY_TERM_TO_FAM.get(m.group(0).lower())
        if info is not None:
            present_fams.append(info)
    if not present_fams:
        return None

    # Prefer full or alias if present so swaps stay natural
    preferred = [x for x in present_fams if x[1] in ("full", "alias")]
    src_fam_idx, _ = rng.choice(preferred if preferred else present_fams)
    src_fam = ENTITY_FAMILIES[src_fam_idx]

    # Exclude any family already mentioned OR sharing the exact same surname
    mentioned_indices = {idx for idx, _ in present_fams}
    src_surnames = {s.lower() for s in src_fam["surname"]}
    cand_indices = [
        i for i in range(len(ENTITY_FAMILIES))
        if i != src_fam_idx
        and i not in mentioned_indices
        and not ({s.lower() for s in ENTITY_FAMILIES[i]["surname"]} & src_surnames)
    ]
    if not cand_indices:
        cand_indices = [
            i for i in range(len(ENTITY_FAMILIES))
            if i != src_fam_idx
            and not ({s.lower() for s in ENTITY_FAMILIES[i]["surname"]} & src_surnames)
        ]
    tgt_fam = ENTITY_FAMILIES[rng.choice(cand_indices)]

    # Build a single-pass replacement over all terms belonging to src_fam
    src_terms: list[str] = []
    term_to_slot: dict[str, str] = {}
    for slot in ("full", "alias", "surname"):
        for t in src_fam[slot]:
            src_terms.append(t)
            term_to_slot[t.lower()] = slot
    src_terms.sort(key=len, reverse=True)
    if not src_terms:
        return None

    src_rx = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in src_terms) + r")(?!\w)", re.I)

    tgt_full = tgt_fam["full"][0]
    tgt_surname = tgt_fam["surname"][0] if tgt_fam["surname"] else tgt_full
    tgt_alias = tgt_fam["alias"][0] if tgt_fam["alias"] else tgt_full

    def _repl(m: re.Match[str]) -> str:
        slot = term_to_slot[m.group(0).lower()]
        if slot == "full":
            return tgt_full
        if slot == "alias":
            return tgt_alias
        return tgt_surname

    swapped = src_rx.sub(_repl, text)
    if swapped == text:
        return None
    return swapped


def build_entity_swap_records(train_df: pd.DataFrame, max_records: int = 8000, seed: int = 42) -> list[str]:
    """Return train.csv texts that contain at least one swappable political entity."""
    rng = random.Random(seed)
    eligible = [
        str(t)
        for t in train_df["text"].astype(str)
        if ANY_ENTITY_RE.search(t)
    ]
    rng.shuffle(eligible)
    return eligible[:max_records]


def _passes_diagnostic_exclusion(text: str) -> bool:
    low = text.lower()
    return not any(sub in low for sub in HELD_OUT_DIAGNOSTIC_SUBSTRINGS)


def build_negation_pairs(
    train_df: pd.DataFrame,
    seed: int = 42,
    max_mined: int = 160,
    max_structured: int = 280,
) -> list[CounterfactualPair]:
    """Build counterfactual (affirmative=credible, negated=not_credible) pairs strictly from train.csv."""
    rng = random.Random(seed)
    pairs: list[CounterfactualPair] = []
    seen_aff: set[str] = set()

    # 1. Mine clean epistemic affirmative sentences from train.csv label=1 rows
    mined: list[CounterfactualPair] = []
    for text in train_df[train_df["label"] == 1]["text"].astype(str):
        for sent in SENT_SPLIT_RE.split(text):
            s = sent.strip()
            wc = len(s.split())
            if not (8 <= wc <= 42) or "?" in s or '"' in s or "“" in s:
                continue
            if _NEG_GUARD_RE.search(s) or _MINE_EVENT_EXCLUSIONS.search(s):
                continue
            if not _passes_diagnostic_exclusion(s):
                continue
            for rx, repl in _MINE_TRANSFORMS:
                if rx.search(s):
                    # Require epistemic context for English predicates; Filipino confirmation verbs are already specific
                    if "confirmed" in rx.pattern or "true" in rx.pattern or "verified" in rx.pattern:
                        if not _EPISTEMIC_CONTEXT_RE.search(s):
                            continue
                    neg_s = rx.sub(repl, s, count=1)
                    if neg_s != s and s.lower() not in seen_aff:
                        seen_aff.add(s.lower())
                        mined.append(CounterfactualPair(affirmative=s, negated=neg_s, origin="mined_train"))
                    break
    rng.shuffle(mined)
    pairs.extend(mined[:max_mined])

    # 2. Structured Filipino / Taglish / English epistemic claim counterfactuals (disjoint from diagnostics_v2)
    structured: list[CounterfactualPair] = []
    tl_templates = [
        ("Kumpirmado ng {src} ang {topic}.", "Hindi kumpirmado ng {src} ang {topic}."),
        ("Kinumpirma ng {src} na lehitimo ang {topic}.", "Hindi kinumpirma ng {src} na lehitimo ang {topic}."),
        ("Totoo ang {topic} ayon sa {src}.", "Hindi totoo ang {topic} ayon sa {src}."),
        ("Totoong inilabas ng {src} ang {topic}.", "Hindi totoong inilabas ng {src} ang {topic}."),
        ("Beripikado ng {src} na wasto ang {topic}.", "Hindi beripikado ng {src} na wasto ang {topic}."),
        ("Opisyal at totoo ang {topic} mula sa {src}.", "Hindi opisyal at hindi totoo ang {topic} mula sa {src}."),
        ("May katotohanan ang {topic} na inilathala ng {src}.", "Walang katotohanan ang {topic} na iniugnay sa {src}."),
    ]
    for src, topic in _TL_SOURCE_TOPICS:
        for aff_t, neg_t in tl_templates:
            aff = aff_t.format(src=src, topic=topic)
            neg = neg_t.format(src=src, topic=topic)
            if _passes_diagnostic_exclusion(aff) and _passes_diagnostic_exclusion(neg):
                structured.append(CounterfactualPair(affirmative=aff, negated=neg, origin="structured_tl"))

    en_templates = [
        ("The {src} confirmed the {topic}.", "The {src} has not confirmed the {topic}."),
        ("Official bulletins verified the {topic} from the {src}.", "Official bulletins have not verified the {topic} from the {src}."),
        ("It is true that the {src} approved the {topic}.", "It is not true that the {src} approved the {topic}."),
        ("The {topic} released by the {src} is accurate.", "The {topic} attributed to the {src} is not accurate."),
    ]
    for src, topic in _EN_SOURCE_TOPICS:
        for aff_t, neg_t in en_templates:
            aff = aff_t.format(src=src, topic=topic)
            neg = neg_t.format(src=src, topic=topic)
            if _passes_diagnostic_exclusion(aff) and _passes_diagnostic_exclusion(neg):
                structured.append(CounterfactualPair(affirmative=aff, negated=neg, origin="structured_en"))

    rng.shuffle(structured)
    pairs.extend(structured[:max_structured])
    rng.shuffle(pairs)
    return pairs


def build_neutral_negation_distractors(seed: int = 42, max_items: int = 80) -> list[NeutralNegationDistractor]:
    """Credible sentences containing incidental negation so 'hindi/not' alone is not treated as label 0."""
    rng = random.Random(seed)
    templates = [
        "Bagaman hindi pa tapos ang pulong, inilabas ng {src} ang {topic}.",
        "Kahit hindi nakadalo ang ilang opisyal, pinagtibay ng {src} ang {topic}.",
        "Hindi naman binago ng {src} ang naunang {topic} ngayong linggo.",
    ]
    en_templates = [
        "Although officials did not comment early, the {src} published the {topic}.",
        "The {src} released the {topic} and did not revise the earlier deadline.",
    ]
    out: list[NeutralNegationDistractor] = []
    for src, topic in _TL_SOURCE_TOPICS:
        for t in templates:
            s = t.format(src=src, topic=topic)
            if _passes_diagnostic_exclusion(s):
                out.append(NeutralNegationDistractor(text=s, label=1, origin="distractor_tl"))
    for src, topic in _EN_SOURCE_TOPICS:
        for t in en_templates:
            s = t.format(src=src, topic=topic)
            if _passes_diagnostic_exclusion(s):
                out.append(NeutralNegationDistractor(text=s, label=1, origin="distractor_en"))
    rng.shuffle(out)
    return out[:max_items]
