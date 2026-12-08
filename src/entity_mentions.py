"""Post-hoc descriptive entity, outlet, and citation mention detector (never used as model features).

Identifies mentioned people/political figures, institutions/agencies, news outlets/blogs/platforms,
laws/citations/dates, and URLs/handles/hashtags in cleaned text for:
  1. Thesis Stage 5 analysis: quantifying how much IG attribution lands on named actors/outlets vs. claims.
  2. Demo UI context chips (with explicit disclaimer that mentions do not establish credibility).
"""
from __future__ import annotations

import re
from collections import defaultdict

ENTITY_DISCLAIMER = (
    "Listed for reader context only; mentioning a person, institution, news outlet, "
    "or citation does not establish credibility."
)

# Curated Philippine civic/election institutions, agencies, coalitions, and organizations
INSTITUTIONS = {
    "comelec", "commission on elections", "supreme court", "sc", "senate", "congress",
    "house of representatives", "malacanang", "malacañang", "pcoo", "doh", "department of health",
    "deped", "dilg", "doj", "dpwh", "dswd", "dole", "denr", "dost", "dti", "dotr", "dot", "dnd", "dfa",
    "bir", "coa", "commission on audit", "ombudsman", "sandiganbayan", "nbi", "pnp",
    "philippine national police", "afp", "armed forces of the philippines", "pcso", "ltfrb", "lrta",
    "ppcrv", "namfrel", "pulse asia", "sws", "social weather stations", "cbcp", "iglesia ni cristo", "inc",
    "uniteam", "pdp-laban", "liberal party", "lp", "nacionalista", "npc", "makabayan", "npa", "ndf", "cpp",
    "magdalo", "abu sayyaf", "maute", "world bank", "united nations", "un", "who",
    "university of the philippines", "up", "ateneo", "de la salle", "ust", "tesda", "bsp", "bpi", "bdo", "smc",
}

# Curated Philippine/international news outlets, fact-checkers, blogs, and platforms
OUTLETS_AND_PLATFORMS = {
    "inquirer", "philippine daily inquirer", "rappler", "philstar", "philippine star",
    "manila bulletin", "mb", "manila times", "abs-cbn", "gma", "gma news", "cnn philippines",
    "tv5", "news5", "ptv", "ptv4", "smni", "net25", "dzrh", "dzmm", "bombo radyo",
    "vera files", "verafiles", "tsek.ph", "factrack", "pressone", "mindanews", "sunstar",
    "thinking pinoy", "thinkingpinoy", "get real philippines", "grpundit", "adobo chronicles",
    "news media ph", "pinoy news blogger", "duterte daily stories", "pinoytrending",
    "hot news philippines", "pilipinas online updates", "mocha uson blog",
    "reuters", "associated press", "ap", "afp news", "bloomberg", "bbc", "guardian",
    "facebook", "fb", "youtube", "twitter", "x", "tiktok", "instagram", "ig", "reddit", "telegram",
}

# Known political figures & titles (for high-recall Filipino/Taglish detection even in lowercase social posts)
KNOWN_PERSONS = {
    "bongbong marcos", "ferdinand marcos", "marcos jr", "marcos sr", "ferdinand marcos sr", "bbm",
    "leni robredo", "robredo", "sara duterte", "rodrigo duterte", "duterte", "digong", "pulong duterte",
    "paolo duterte", "isko moreno", "manny pacquiao", "pacquiao", "kiko pangilinan", "pangilinan",
    "ping lacson", "panfilo lacson", "tito sotto", "vicente sotto", "antonio trillanes", "trillanes",
    "leila de lima", "de lima", "mar roxas", "noynoy aquino", "cory aquino", "kris aquino",
    "bato dela rosa", "ronald dela rosa", "bong go", "christopher go", "alan peter cayetano", "cayetano",
    "grace poe", "chiz escudero", "jejomar binay", "binay", "joseph estrada", "gloria macapagal arroyo",
    "risa hontiveros", "hontiveros", "loren legarda", "sonny angara", "richard gordon", "dick gordon",
    "harry roque", "salvador panelo", "ernesto abella", "martin andanar", "gina lopez", "mark villar",
    "arthur tugade", "mocha uson", "jim paredes", "maria ressa", "donald trump", "trump",
}

TITLE_PERSON_RE = re.compile(
    r"\b(?:Pres\.|President|VP|Vice President|Sen\.|Senator|Rep\.|Cong\.|Gov\.|Governor|"
    r"Mayor|Sec\.|Secretary|Atty\.|Attorney|Dr\.|Gen\.|Chief|Supt\.|Insp\.|Justice|Fr\.|Sr\.)\s+"
    r"([A-Z][a-zA-ZñÑ.\-]+(?:\s+[A-Z][a-zA-ZñÑ.\-]+){0,3})"
)
CAP_MULTI_RE = re.compile(r"\b([A-Z][a-zA-ZñÑ\-]{1,}(?:\s+(?:of|on|for|the|and|ng|sa|ni|de|del|la)\s+|\s+)[A-Z][a-zA-ZñÑ.\-]{1,}(?:\s+[A-Z][a-zA-ZñÑ.\-]{1,}){0,2})\b")
LAW_CITATION_RE = re.compile(
    r"\b(?:Republic Act|R\.?A\.?|Executive Order|E\.?O\.?|House Bill|H\.?B\.?|Senate Bill|S\.?B\.?|"
    r"Presidential Decree|P\.?D\.?|Section|Sec\.|Article|Art\.)\s*(?:No\.?\s*)?\d+[A-Za-z\-]*\b"
    r"|\b[A-Z][a-zA-Z\-]+\s+et\s+al\.(?:\s*\(\d{4}\))?"
    r"|\bSources?\s*:\s*[^.!?\n]{2,80}",
    re.I,
)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
HANDLE_TAG_RE = re.compile(r"(?<!\w)[@#][A-Za-z0-9_]{2,}")

# Build word-boundary regexes for curated gazetteers
def _compile_gazetteer(terms: set[str]) -> re.Pattern[str]:
    escaped = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", re.I)

INST_RE = _compile_gazetteer(INSTITUTIONS)
OUTLET_RE = _compile_gazetteer(OUTLETS_AND_PLATFORMS)
PERSON_LEX_RE = _compile_gazetteer(KNOWN_PERSONS)


def extract_mentions(text: str) -> dict:
    """Extract descriptive mentions grouped by category with character spans."""
    if not text or not text.strip():
        return {"disclaimer": ENTITY_DISCLAIMER, "categories": {}, "all_mentions": []}

    found: list[dict] = []
    seen_spans: set[tuple[int, int, str]] = set()

    def add(category: str, start: int, end: int, surface: str) -> None:
        key = (start, end, category)
        if key not in seen_spans:
            seen_spans.add(key)
            found.append({"category": category, "text": surface, "char_start": start, "char_end": end})

    for m in URL_RE.finditer(text):
        add("url", m.start(), m.end(), m.group())
    for m in HANDLE_TAG_RE.finditer(text):
        add("hashtag_or_handle", m.start(), m.end(), m.group())
    for m in LAW_CITATION_RE.finditer(text):
        add("law_or_citation", m.start(), m.end(), m.group().strip())
    for m in INST_RE.finditer(text):
        add("institution", m.start(), m.end(), m.group())
    for m in OUTLET_RE.finditer(text):
        add("outlet_or_platform", m.start(), m.end(), m.group())
    for m in PERSON_LEX_RE.finditer(text):
        add("person", m.start(), m.end(), m.group())
    for m in TITLE_PERSON_RE.finditer(text):
        add("person", m.start(), m.end(), m.group().strip())

    # Heuristic fallback for multi-word capitalized names not already covered by institution/outlet/person
    covered = [(x["char_start"], x["char_end"]) for x in found]
    for m in CAP_MULTI_RE.finditer(text):
        s, e = m.start(), m.end()
        if any(not (e <= cs or s >= ce) for cs, ce in covered):
            continue
        add("capitalized_entity", s, e, m.group().strip())

    found.sort(key=lambda x: (x["char_start"], -x["char_end"]))
    by_cat: dict[str, list[str]] = defaultdict(list)
    for item in found:
        surf = item["text"]
        if surf.lower() not in {x.lower() for x in by_cat[item["category"]]}:
            by_cat[item["category"]].append(surf)

    return {
        "disclaimer": ENTITY_DISCLAIMER,
        "categories": dict(by_cat),
        "all_mentions": found,
    }


def tag_phrase_entity_types(phrase_rec: dict, mentions: dict) -> list[str]:
    """Return entity categories overlapping a single IG phrase span [char_start, char_end)."""
    ps, pe = phrase_rec["char_start"], phrase_rec["char_end"]
    cats = sorted({
        m["category"]
        for m in mentions.get("all_mentions", [])
        if not (m["char_end"] <= ps or m["char_start"] >= pe)
    })
    return cats
