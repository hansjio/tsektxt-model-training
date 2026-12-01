"""Build a fixed, pre-label feature table for collected Taglish social-media posts.

    python src/build_features.py
    python src/build_features.py --csv path/to/input.csv --out .tmp/features.csv --report .tmp/features_report.json

Computes engagement, source, link, content, and election-timing features without
touching any label, fact-check, or hint columns (guarded by NEVER_FEATURES).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CSV = r"E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv"
DEFAULT_OUT = "data/external/features.csv"

ELECTION_DATE = pd.Timestamp("2022-05-09")

ENGAGEMENT_COLUMNS = [
    ("reactions", "reactions_count"),
    ("shares", "shares_reposts_count"),
    ("comments", "comments_count"),
]

ENGAGEMENT_BINS = ["0", "1-9", "10-99", "100-999", "1000+", "missing"]
LENGTH_BINS = ["under_20", "20_39", "40_99", "100_plus"]

HEARSAY_TERMS = (
    "daw",
    "raw",
    "umano",
    "diumano",
    "sabi nila",
    "ayon sa",
    "balita ko",
)

POLITICIANS = {
    "marcos": ("marcos", "bbm", "bongbong"),
    "robredo": ("robredo", "leni"),
    "duterte": ("duterte", "sara", "digong", "rodrigo"),
    "pacquiao": ("pacquiao", "manny"),
    "moreno": ("moreno", "isko"),
    "lacson": ("lacson", "ping"),
    "sotto": ("sotto", "tito"),
    "pangilinan": ("pangilinan", "kiko"),
}

# Fixed function-word lists (>= 25 words each) for Tagalog/English ratio.
TL_FUNCTION_WORDS = frozenset({
    "ang", "ng", "mga", "sa", "na", "at", "ay", "ito", "si", "ni",
    "para", "pero", "kung", "hindi", "ba", "po", "naman", "lang", "din", "rin",
    "yung", "daw", "raw", "ako", "ikaw", "siya", "kami", "tayo", "sila", "mo",
    "ko", "ka", "kay", "nang", "may", "mayroon", "wala", "walang", "dahil", "kasi",
    "talaga", "pa", "nga", "pala",
})

EN_FUNCTION_WORDS = frozenset({
    "the", "of", "and", "to", "in", "is", "that", "for", "with", "on",
    "as", "are", "was", "this", "by", "it", "be", "from", "at", "or",
    "an", "not", "have", "has", "but", "they", "their", "will", "who", "his",
    "her",
})

NEVER_FEATURES = [
    "factcheck_verdict_hint",
    "factcheck_link",
    "factcheck_rating",
    "all_factcheck_urls",
    "label_source",
    "credible_hint",
    "ai_prelabel_hint",
    "annotator_1_label",
    "annotator_2_label",
    "annotator_notes",
    "screen",
    "screen_reasons",
    "claim_summary",
]

_COUNT_RE = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?")
_URL_RE = re.compile(r"https?://\S*|www\.\S*", re.IGNORECASE)
_EMOJI_RE = re.compile(
    r"[\U0001F1E6-\U0001F1FF]{2}|[\U0001F300-\U0001FAFF\u2600-\u27BF\u231A-\u23FF]"
)
_HEARSAY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in HEARSAY_TERMS) + r")\b",
    re.IGNORECASE,
)
_POLITICIAN_RES = {
    group: re.compile(
        r"\b(?:" + "|".join(re.escape(a) for a in aliases) + r")\b",
        re.IGNORECASE,
    )
    for group, aliases in POLITICIANS.items()
}
_TOK_RE = re.compile(r"[a-zñ']+", re.IGNORECASE)


def parse_count(value) -> float:
    """Parse engagement counts such as '12K', '1.1K', '2M', '1,234' into integers (or NaN)."""
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    match = _COUNT_RE.fullmatch(text)
    if not match:
        return np.nan
    num_str, suffix = match.group(1).replace(",", ""), match.group(2)
    try:
        num = float(num_str)
    except ValueError:
        return np.nan
    mult = 1_000 if suffix and suffix.lower() == "k" else 1_000_000 if suffix and suffix.lower() == "m" else 1
    return float(int(round(num * mult)))


def bin_count(value) -> str:
    """Map a parsed engagement count to one of the fixed engagement bins."""
    if pd.isna(value):
        return "missing"
    v = int(value)
    if v == 0:
        return "0"
    if v <= 9:
        return "1-9"
    if v <= 99:
        return "10-99"
    if v <= 999:
        return "100-999"
    return "1000+"


def bin_length(n_words: int) -> str:
    """Map word count to one of the fixed post-length bins."""
    if n_words < 20:
        return "under_20"
    if n_words < 40:
        return "20_39"
    if n_words < 100:
        return "40_99"
    return "100_plus"


def caps_word_ratio(text: str, n_words: int) -> float:
    """Share of whitespace-delimited words having 3+ letters that are all uppercase."""
    if n_words == 0:
        return 0.0
    caps = 0
    for token in text.split():
        letters = [ch for ch in token if ch.isalpha()]
        if len(letters) >= 3 and all(ch.isupper() for ch in letters):
            caps += 1
    return caps / n_words


def tl_ratio(text: str) -> float:
    """Ratio of Tagalog function words to (Tagalog + English) function words; NaN if both 0."""
    tokens = _TOK_RE.findall(text.lower())
    n_tl = sum(1 for tok in tokens if tok in TL_FUNCTION_WORDS)
    n_en = sum(1 for tok in tokens if tok in EN_FUNCTION_WORDS)
    total = n_tl + n_en
    if total == 0:
        return np.nan
    return n_tl / total


def _clean_category(series: pd.Series, default: str = "unknown") -> pd.Categorical:
    cleaned = series.fillna("").astype(str).str.strip().replace("", default)
    return pd.Categorical(cleaned)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the fixed pre-label feature table from an input DataFrame."""
    assert len(TL_FUNCTION_WORDS) >= 25 and len(EN_FUNCTION_WORDS) >= 25

    out = pd.DataFrame(index=df.index)
    out["post_id"] = df["post_id"].fillna("").astype(str)
    out["platform"] = _clean_category(df["platform"], default="unknown")
    out["final_label"] = df["final_label"].fillna("").astype(str) if "final_label" in df.columns else ""

    # Engagement features
    for name, src_col in ENGAGEMENT_COLUMNS:
        raw = df[src_col] if src_col in df.columns else pd.Series("", index=df.index)
        parsed = raw.map(parse_count)
        out[name] = parsed.astype("Int64")
        out[f"{name}_missing"] = parsed.isna().astype(int)
        out[f"{name}_log1p"] = np.log1p(parsed.astype("float64"))
        out[f"{name}_bin"] = pd.Categorical(parsed.map(bin_count), categories=ENGAGEMENT_BINS)

    # Source category
    src_type = df["source_type"] if "source_type" in df.columns else pd.Series("", index=df.index)
    out["source_type"] = _clean_category(src_type, default="unknown")

    # Text / link / content features
    texts = df["text"].fillna("").astype(str)
    n_urls = texts.map(lambda t: len(_URL_RE.findall(t)))
    out["has_url"] = (n_urls > 0).astype(int)
    out["n_urls"] = n_urls.astype(int)

    n_words = texts.map(lambda t: len(t.split()))
    out["n_words"] = n_words.astype(int)
    out["length_bin"] = pd.Categorical(n_words.map(bin_length), categories=LENGTH_BINS)
    out["n_exclaim"] = texts.map(lambda t: t.count("!")).astype(int)
    out["n_question"] = texts.map(lambda t: t.count("?")).astype(int)
    out["caps_word_ratio"] = [caps_word_ratio(t, w) for t, w in zip(texts, n_words)]
    out["n_emoji"] = texts.map(lambda t: len(_EMOJI_RE.findall(t))).astype(int)
    out["has_hearsay"] = texts.map(lambda t: int(bool(_HEARSAY_RE.search(t)))).astype(int)

    pol_cols = []
    for group, regex in _POLITICIAN_RES.items():
        col = f"mentions_{group}"
        out[col] = texts.map(lambda t, rx=regex: int(bool(rx.search(t)))).astype(int)
        pol_cols.append(col)
    out["mentions_politician"] = out[pol_cols].max(axis=1).astype(int)

    out["tl_ratio"] = texts.map(tl_ratio).astype("float64")

    # Time feature: 2022-05-09 minus post_date
    raw_dates = df["post_date"] if "post_date" in df.columns else pd.Series("", index=df.index)
    cleaned_dates = raw_dates.fillna("").astype(str).str.strip().replace("", pd.NA)
    parsed_dates = pd.to_datetime(cleaned_dates, format="mixed", errors="coerce")
    out["days_before_election"] = (ELECTION_DATE - parsed_dates).dt.days.astype("Int64")

    leaked = set(NEVER_FEATURES).intersection(out.columns)
    assert not leaked, f"Leakage guard violated: {sorted(leaked)}"
    return out


def build_report(df_in: pd.DataFrame, out_df: pd.DataFrame, input_path: str) -> dict:
    """Build the JSON report containing only allowed counts, missingness, and bin/category counts."""
    assert not set(NEVER_FEATURES).intersection(out_df.columns)
    non_feature_cols = {"post_id", "final_label"}
    platforms = sorted(out_df["platform"].astype(str).unique().tolist())

    features_report = {}
    for col in out_df.columns:
        if col in non_feature_cols:
            continue
        series = out_df[col]
        n = len(series)
        by_platform = {}
        for plat in platforms:
            sub = series[out_df["platform"].astype(str) == plat]
            m = len(sub)
            by_platform[plat] = {
                "filled": int(sub.notna().sum()),
                "share_missing": round(float(sub.isna().mean()), 6) if m else 0.0,
            }
        features_report[col] = {
            "filled": int(series.notna().sum()),
            "share_missing": round(float(series.isna().mean()), 6) if n else 0.0,
            "by_platform": by_platform,
        }

    value_counts = {}
    for col in out_df.columns:
        if col.endswith("_bin") or isinstance(out_df[col].dtype, pd.CategoricalDtype):
            vc = out_df[col].value_counts(dropna=False)
            value_counts[col] = {str(k): int(v) for k, v in vc.items()}

    return {
        "input_path": str(input_path),
        "rows_in": int(len(df_in)),
        "rows_out": int(len(out_df)),
        "features": features_report,
        "value_counts": value_counts,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build fixed pre-label feature table.")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    in_path = Path(args.csv)
    out_path = Path(args.out)
    report_path = Path(args.report) if args.report else out_path.with_name(f"{out_path.stem}_report.json")

    df_in = pd.read_csv(in_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    out_df = build_features(df_in)
    assert not set(NEVER_FEATURES).intersection(out_df.columns)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    report = build_report(df_in, out_df, str(in_path))
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
