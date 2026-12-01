"""Merge, dedupe, screen, and priority-order newly collected Taglish posts into batch 2.

    E:/repos/tsektxt-app/.venv/Scripts/python.exe labeling/make_batch2.py ^
        --new .tmp/collect_t19/t19_posts.csv .tmp/collect_t20/t20_posts.csv ^
        --out-dir .tmp/batch2

Pure Python standard library plus existing repo modules in src/ and labeling/.
Never edits existing files or reads label/hint columns from existing data.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "labeling") not in sys.path:
    sys.path.insert(0, str(ROOT / "labeling"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import build_tool as bt  # noqa: E402
import make_batch as mb  # noqa: E402
import merge_candidates as mc  # noqa: E402
import profile_corpus as pc  # noqa: E402
import screen_candidates as sc  # noqa: E402

DEFAULT_EXISTING_DIR = r"E:\repos\tsektxt-model-training\data\external"
DEFAULT_BATCH1 = r"data\external\labeling\batch.csv"
DEFAULT_OUT_DIR = r".tmp\batch2"

STATUS_COLUMNS = [
    "input_file",
    "row_index",
    "post_id",
    "url",
    "norm_url",
    "platform",
    "post_date",
    "stratum",
    "source_type",
    "dedupe_status",
    "duplicate_of",
    "jaccard_score",
    "screen",
    "screen_reasons",
    "language_score",
    "tl_func_words",
    "en_func_words",
    "language_decision",
    "word_count",
    "url_starts_with_http",
    "eligible",
    "drop_stage",
    "drop_reasons",
    "batch_order",
]

TEXT_REVIEW_COLUMNS = ["order", "post_id", "reason"]

URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.I)
PUNCT_RE = re.compile(r"[^\w\s]|_")
X_STATUS_RE = re.compile(r"(?:twitter|x)\.com/(?:.+/)?status/(\d+)", re.I)
URL_PREFIX_RE = re.compile(r"^https?://(?:www\.|m\.|mbasic\.|web\.|mobile\.)?", re.I)

# Patterns for blocks that look copied from a fact-check article (never edit text; flag for lead).
BRACKET_NOTE_RE = re.compile(
    r"\[(?:[^\]]*(?:translat|english|tagalog|filipino|sic|editor'?s?\s+note)[^\]]*"
    r"|[^\]]*\s+[^\]]*\s+[^\]]*)\]",
    re.I,
)
FACTCHECK_LINE_RE = re.compile(
    r"(?:^|\r?\n)\s*(?:fact[\s-]*check|rating|verdict|claim|conclusion|the\s+claim|"
    r"what\s+was\s+claimed|why\s+it'?s?\s+false|totoo\s+o\s+hindi|hatol|pagsusuri|"
    r"fact[\s-]*check\s+rating)\s*[:\-–—]",
    re.I,
)
UPPER_VERDICT_LINE_RE = re.compile(
    r"(?:^|\r?\n)\s*(?:FALSE|MISLEADING|PARTLY\s+FALSE|MOSTLY\s+FALSE|ALTERED|"
    r"MISSING\s+CONTEXT|UNPROVEN|SATIRE|ACCURATE|TRUE)\s*[:\-–—]"
)
FACTCHECK_PHRASE_RE = re.compile(
    r"\b(?:fact[- ]?checked\s+by|read\s+the\s+full\s+fact[- ]?check|"
    r"this\s+claim\s+is\s+(?:false|misleading|unproven)|"
    r"rated\s+(?:false|misleading|partly\s+false)\s+by)\b",
    re.I,
)


def normalize_url(url: str) -> str:
    """Normalize URL: unify x.com/twitter.com, drop query/fragment, trailing slash, mobile prefixes."""
    u = mc.clean_url(url).lower()
    if not u:
        return ""
    m = X_STATUS_RE.search(u)
    if m:
        return "x:" + m.group(1)
    u = re.sub(r"[?#].*", "", u)
    u = URL_PREFIX_RE.sub("", u)
    if u.startswith("twitter.com/"):
        u = "x.com/" + u[len("twitter.com/"):]
    elif u == "twitter.com":
        u = "x.com"
    return u.rstrip("/")


def normalize_text(text: str) -> str:
    """Normalize post text: lowercase, strip URLs and punctuation, collapse whitespace."""
    t = html.unescape(text or "").lower()
    t = URL_RE.sub(" ", t)
    t = PUNCT_RE.sub(" ", t)
    return " ".join(t.split())


class DedupeIndex:
    """Exact URL, exact normalized text, and exact word-set Jaccard >= threshold index."""

    def __init__(self, jaccard_threshold: float = 0.9) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.seen_urls: dict[str, str] = {}
        self.seen_texts: dict[str, str] = {}
        self.docs: list[tuple[str, frozenset[str]]] = []
        self.inv: dict[str, list[int]] = defaultdict(list)

    def add(self, source_ref: str, url: str, text: str) -> None:
        """Register first occurrence of non-empty URL, normalized text, and token set."""
        nurl = normalize_url(url)
        if nurl and nurl not in self.seen_urls:
            self.seen_urls[nurl] = source_ref

        ntext = normalize_text(text)
        if ntext and ntext not in self.seen_texts:
            self.seen_texts[ntext] = source_ref
            wset = frozenset(ntext.split())
            if wset:
                doc_idx = len(self.docs)
                self.docs.append((source_ref, wset))
                for tok in wset:
                    self.inv[tok].append(doc_idx)

    def check(self, url: str, text: str) -> tuple[str | None, str, float | None]:
        """Return (drop_reason, duplicate_of, jaccard_score) or (None, '', max_jacc)."""
        nurl = normalize_url(url)
        if nurl and nurl in self.seen_urls:
            return "duplicate_url", self.seen_urls[nurl], None

        ntext = normalize_text(text)
        if ntext and ntext in self.seen_texts:
            return "duplicate_text", self.seen_texts[ntext], 1.0

        wset = frozenset(ntext.split()) if ntext else frozenset()
        if not wset:
            return None, "", None

        la = len(wset)
        # Pigeonhole bound: if |A & B| / |A U B| >= T, then |A & B| >= ceil(T * |A|),
        # so any subset of |A| - ceil(T * |A|) + 1 tokens of A must intersect B.
        min_inter = math.ceil(round(self.jaccard_threshold * la, 9))
        probe_count = min(la, max(1, la - min_inter + 1))
        ordered_tokens = sorted(wset, key=lambda tok: len(self.inv.get(tok, ())))[:probe_count]

        candidates: set[int] = set()
        for tok in ordered_tokens:
            candidates.update(self.inv.get(tok, ()))

        best_jacc = 0.0
        best_ref = ""
        for doc_idx in sorted(candidates):
            ref, other = self.docs[doc_idx]
            lb = len(other)
            if min(la, lb) < self.jaccard_threshold * max(la, lb) - 1e-12:
                continue
            inter = len(wset & other)
            jacc = inter / (la + lb - inter)
            if jacc > best_jacc:
                best_jacc = jacc
                best_ref = ref

        if best_jacc >= self.jaccard_threshold:
            return "near_duplicate_text", best_ref, round(best_jacc, 4)
        return None, "", round(best_jacc, 4) if candidates else 0.0


def _read_csv_header_and_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def load_existing_index(
    existing_dir: Path | None,
    batch1_path: Path | None,
    jaccard_threshold: float = 0.9,
) -> tuple[DedupeIndex, list[str], int]:
    """Load URLs and texts (never label/hint columns) from existing CSVs and batch1."""
    idx = DedupeIndex(jaccard_threshold=jaccard_threshold)
    paths: list[Path] = []
    seen_resolved: set[Path] = set()

    if existing_dir is not None:
        if not existing_dir.exists():
            raise FileNotFoundError(f"--existing-dir not found: {existing_dir}")
        for p in sorted(existing_dir.glob("*.csv")):
            rp = p.resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                paths.append(p)

    if batch1_path is not None:
        if not batch1_path.exists():
            raise FileNotFoundError(f"--batch1 not found: {batch1_path}")
        rp = batch1_path.resolve()
        if rp not in seen_resolved:
            seen_resolved.add(rp)
            paths.append(batch1_path)

    files_read: list[str] = []
    rows_indexed = 0
    for p in paths:
        files_read.append(str(p))
        fieldnames, rows = _read_csv_header_and_rows(p)
        url_col = "url" if "url" in fieldnames else ("post_url" if "post_url" in fieldnames else None)
        text_col = (
            "text"
            if "text" in fieldnames
            else ("fetched_text_from_X_embed" if "fetched_text_from_X_embed" in fieldnames else None)
        )
        if not url_col and not text_col:
            continue

        for row_num, r in enumerate(rows, start=1):
            u = r.get(url_col, "") if url_col else ""
            raw_t = r.get(text_col, "") if text_col else ""
            t = "" if mc.is_junk(raw_t) else raw_t
            if not u and not t:
                continue
            pid = (r.get("post_id") or "").strip() or f"row{row_num}"
            idx.add(f"existing:{p.name}:{pid}", u, t)
            rows_indexed += 1

    return idx, files_read, rows_indexed


def assess_language(text: str) -> tuple[float | None, str, int, int]:
    """Identify post language via src/profile_corpus.py function-word sets.

    A post is marked 'english' only when English is the clear winner (en >= 2)
    and it contains zero Tagalog function words (tl == 0).
    """
    words = pc.TOK.findall((text or "").lower())
    tl = sum(1 for w in words if w in pc.TL)
    en = sum(1 for w in words if w in pc.EN)
    total = tl + en
    if total == 0:
        return None, "unknown", tl, en
    en_share = round(en / total, 4)
    if total < 2:
        return en_share, "unknown", tl, en
    if tl == 0 and en >= 2:
        return en_share, "english", tl, en
    if (tl / total) > 0.8:
        return en_share, "filipino", tl, en
    return en_share, "taglish", tl, en


def screen_candidate(row: dict[str, str]) -> dict[str, object]:
    """Apply src/screen_candidates.py and src/merge_candidates.py screening rules."""
    raw_text = (row.get("text") or "").strip()
    junk = mc.is_junk(raw_text)
    text = "" if junk else raw_text
    words = sc.TOK.findall(text.lower())
    n_words = len(text.split())

    post_date = (row.get("collection date") or row.get("post_date") or "").strip()
    date10 = post_date[:10]
    in_window = "unknown" if not date10 else ("yes" if sc.WINDOW[0] <= date10 <= sc.WINDOW[1] else "no")

    url = mc.clean_url(row.get("url") or "")
    fc_raw = mc.clean_url(row.get("factcheck_url") or row.get("factcheck_link") or "")
    fc_url = fc_raw if mb.is_http_url(fc_raw) else ""
    terms = sorted({w for w in words if w in sc.ELECTION})

    drop_reasons: list[str] = []
    if junk:
        drop_reasons.append("junk_text")
    elif not text:
        drop_reasons.append("no_text")
    elif n_words < sc.MIN_WORDS:
        drop_reasons.append(f"under_{sc.MIN_WORDS}_words")

    if in_window == "no" or "OUTSIDE WINDOW" in (row.get("merge_notes") or ""):
        drop_reasons.append("outside_window")

    src_acct = row.get("source_account") or ""
    src_type = (row.get("source_type") or "").strip().lower()
    if (
        sc.FACTCHECKER.search(src_acct)
        or sc.FACTCHECKER.search(url)
        or sc.FACTCHECK_HEADER.search(text)
        or src_type in ("fact_checker", "factchecker")
    ):
        drop_reasons.append("post_by_factchecker")

    check_reasons: list[str] = []
    if not drop_reasons:
        if in_window == "unknown":
            check_reasons.append("post_date_unknown")
        if not terms:
            check_reasons.append("no_election_terms_found")
        if not mb.is_http_url(url):
            check_reasons.append("no_post_url")

    screen_val = "drop" if drop_reasons else ("check" if check_reasons else "ready")
    reasons_str = "; ".join(drop_reasons if drop_reasons else check_reasons)
    return {
        "raw_text": raw_text,
        "text": text,
        "n_words": n_words,
        "post_date": post_date,
        "in_window": in_window,
        "url": url,
        "factcheck_link": fc_url,
        "screen": screen_val,
        "screen_reasons": reasons_str,
        "drop_reasons": drop_reasons,
    }


def check_eligibility(
    screen_val: str,
    lang_decision: str,
    n_words: int,
    url: str,
    min_words: int = 10,
) -> list[str]:
    """Apply batch 1 eligibility rules from labeling/make_batch.py."""
    fails: list[str] = []
    if screen_val == "drop":
        fails.append("screen_drop")
    if lang_decision == "english":
        fails.append("language_english")
    if n_words < min_words:
        fails.append(f"below_{min_words}_words")
    if not mb.is_http_url(url):
        fails.append("missing_or_non_http_url")
    return fails


def find_factcheck_passage_reasons(text: str) -> list[str]:
    """Flag unedited post texts that appear to include copied fact-checker passages."""
    t = text or ""
    reasons: list[str] = []
    if BRACKET_NOTE_RE.search(t):
        reasons.append("bracketed_translation_or_note")
    if FACTCHECK_LINE_RE.search(t) or UPPER_VERDICT_LINE_RE.search(t):
        reasons.append("factcheck_or_rating_line")
    if FACTCHECK_PHRASE_RE.search(t):
        reasons.append("factcheck_article_phrase")
    return reasons


def _bucket_counts(items: list[dict[str, object]], key: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"input": 0, "dropped": 0, "eligible": 0})
    for it in items:
        val = str(it.get(key) or "").strip() or "_unknown"
        out[val]["input"] += 1
        if it["eligible"]:
            out[val]["eligible"] += 1
        else:
            out[val]["dropped"] += 1
    return dict(sorted(out.items()))


def build_batch2(
    new_paths: list[Path],
    existing_dir: Path | None,
    batch1_path: Path | None,
    first_order: int = 449,
    seed: int = 42,
    min_words: int = 10,
    jaccard_threshold: float = 0.9,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Run dedupe, screening, language ID, eligibility, ordering, and text review."""
    dedupe_idx, existing_files, existing_rows_indexed = load_existing_index(
        existing_dir=existing_dir,
        batch1_path=batch1_path,
        jaccard_threshold=jaccard_threshold,
    )

    records: list[dict[str, object]] = []
    dedupe_drop_counts: Counter[str] = Counter()
    screen_counts: Counter[str] = Counter()
    screen_drop_counts: Counter[str] = Counter()
    elig_primary_counts: Counter[str] = Counter()
    elig_cond_counts: Counter[str] = Counter()
    all_drop_counts: Counter[str] = Counter()

    eligible_items: list[dict[str, object]] = []

    for new_path in new_paths:
        if not new_path.exists():
            raise FileNotFoundError(f"--new CSV not found: {new_path}")
        _, rows = _read_csv_header_and_rows(new_path)
        for row_num, r in enumerate(rows, start=1):
            pid = (r.get("post_id") or "").strip() or f"{new_path.stem}-{row_num}"
            raw_url = mc.clean_url(r.get("url") or "")
            nurl = normalize_url(raw_url)
            platform = (r.get("platform") or "").strip()
            stratum = (r.get("stratum") or "").strip()
            source_type = (r.get("source_type") or "").strip()
            post_date = (r.get("collection date") or r.get("post_date") or "").strip()
            raw_text = r.get("text") or ""
            clean_text_for_dedupe = "" if mc.is_junk(raw_text) else raw_text

            dedupe_reason, dup_of, jacc = dedupe_idx.check(raw_url, clean_text_for_dedupe)
            if dedupe_reason:
                dedupe_drop_counts[dedupe_reason] += 1
                all_drop_counts[dedupe_reason] += 1
                rec = {
                    "input_file": str(new_path),
                    "row_index": row_num,
                    "post_id": pid,
                    "url": raw_url,
                    "norm_url": nurl,
                    "platform": platform,
                    "post_date": post_date,
                    "stratum": stratum,
                    "source_type": source_type,
                    "dedupe_status": f"drop_{dedupe_reason}",
                    "duplicate_of": dup_of,
                    "jaccard_score": "" if jacc is None else f"{jacc:.4f}",
                    "screen": "",
                    "screen_reasons": "",
                    "language_score": "",
                    "tl_func_words": "",
                    "en_func_words": "",
                    "language_decision": "",
                    "word_count": len(raw_text.split()),
                    "url_starts_with_http": "yes" if mb.is_http_url(raw_url) else "no",
                    "eligible": "no",
                    "drop_stage": "dedupe",
                    "drop_reasons": dedupe_reason,
                    "batch_order": "",
                }
                records.append({"status": rec, "eligible": False, "stratum": stratum, "platform": platform, "source_type": source_type})
                continue

            dedupe_idx.add(f"new:{pid}", raw_url, clean_text_for_dedupe)

            scr = screen_candidate(r)
            screen_val = str(scr["screen"])
            screen_counts[screen_val] += 1
            for dr in scr["drop_reasons"]:
                screen_drop_counts[dr] += 1

            lang_score, lang_decision, tl_cnt, en_cnt = assess_language(str(scr["text"]))
            n_words = int(scr["n_words"])
            url_clean = str(scr["url"])
            elig_fails = check_eligibility(screen_val, lang_decision, n_words, url_clean, min_words=min_words)

            is_elig = not elig_fails
            drop_stage = ""
            drop_reasons_list: list[str] = []
            if not is_elig:
                elig_primary_counts[elig_fails[0]] += 1
                for ef in elig_fails:
                    elig_cond_counts[ef] += 1
                if screen_val == "drop":
                    drop_stage = "screen"
                    drop_reasons_list.extend(scr["drop_reasons"])
                    for ef in elig_fails:
                        if ef != "screen_drop":
                            drop_reasons_list.append(ef)
                    all_drop_counts[scr["drop_reasons"][0]] += 1
                else:
                    drop_stage = "eligibility"
                    drop_reasons_list.extend(elig_fails)
                    all_drop_counts[elig_fails[0]] += 1

            rec = {
                "input_file": str(new_path),
                "row_index": row_num,
                "post_id": pid,
                "url": url_clean,
                "norm_url": nurl,
                "platform": platform,
                "post_date": str(scr["post_date"]),
                "stratum": stratum,
                "source_type": source_type,
                "dedupe_status": "kept",
                "duplicate_of": "",
                "jaccard_score": "" if jacc is None else f"{jacc:.4f}",
                "screen": screen_val,
                "screen_reasons": str(scr["screen_reasons"]),
                "language_score": "" if lang_score is None else f"{lang_score:.4f}",
                "tl_func_words": tl_cnt,
                "en_func_words": en_cnt,
                "language_decision": lang_decision,
                "word_count": n_words,
                "url_starts_with_http": "yes" if mb.is_http_url(url_clean) else "no",
                "eligible": "yes" if is_elig else "no",
                "drop_stage": drop_stage,
                "drop_reasons": "; ".join(drop_reasons_list),
                "batch_order": "",
            }
            item = {
                "status": rec,
                "eligible": is_elig,
                "stratum": stratum,
                "platform": platform,
                "source_type": source_type,
                "post_id": pid,
                "url": url_clean,
                "text": raw_text,  # preserve original unedited text in batch2.csv
                "platform_val": platform,
                "post_date": str(scr["post_date"]),
                "factcheck_link": str(scr["factcheck_link"]),
                "screen": screen_val,
            }
            records.append(item)
            if is_elig:
                eligible_items.append(item)

    # Stratify and order identically to labeling/make_batch.py
    has_link = [it for it in eligible_items if mb.is_http_url(str(it["factcheck_link"]))]
    no_link = [it for it in eligible_items if not mb.is_http_url(str(it["factcheck_link"]))]

    ordered_link = mb.order_stratum(has_link, seed=seed, proportional_by_source=False)
    ordered_nolink = mb.order_stratum(no_link, seed=seed, proportional_by_source=True)

    combined: list[dict[str, object]] = []
    i = 0
    while i < len(ordered_link) and i < len(ordered_nolink):
        combined.append(ordered_link[i])
        combined.append(ordered_nolink[i])
        i += 1
    combined.extend(ordered_link[i:])
    combined.extend(ordered_nolink[i:])

    batch_rows: list[dict[str, object]] = []
    text_review_rows: list[dict[str, object]] = []
    for order_idx, it in enumerate(combined, start=first_order):
        it["status"]["batch_order"] = order_idx
        batch_rows.append(
            {
                "order": order_idx,
                "core": 1,
                "post_id": it["post_id"],
                "url": it["url"],
                "text": it["text"],
                "platform": it["platform_val"],
                "post_date": it["post_date"],
                "factcheck_link": it["factcheck_link"],
            }
        )
        review_reasons = find_factcheck_passage_reasons(str(it["text"]))
        if review_reasons:
            text_review_rows.append(
                {
                    "order": order_idx,
                    "post_id": it["post_id"],
                    "reason": "; ".join(review_reasons),
                }
            )

    status_rows = [rec["status"] for rec in records]
    rows_after_dedupe = sum(1 for r in status_rows if r["dedupe_status"] == "kept")
    rows_after_screen = sum(1 for r in status_rows if r["dedupe_status"] == "kept" and r["screen"] != "drop")

    report = {
        "rows_new_in": len(status_rows),
        "rows_after_dedupe": rows_after_dedupe,
        "rows_after_screen": rows_after_screen,
        "rows_eligible": len(batch_rows),
        "rows_dropped_total": len(status_rows) - len(batch_rows),
        "dedupe_dropped": len(status_rows) - rows_after_dedupe,
        "dedupe_drop_reasons": dict(dedupe_drop_counts),
        "screen_counts": dict(screen_counts),
        "screen_drop_reasons": dict(screen_drop_counts),
        "eligibility_excluded": rows_after_dedupe - len(batch_rows),
        "eligibility_excluded_primary": dict(elig_primary_counts),
        "eligibility_excluded_conditions": dict(elig_cond_counts),
        "all_drop_reasons": dict(all_drop_counts),
        "by_stratum": _bucket_counts(records, "stratum"),
        "by_platform": _bucket_counts(records, "platform"),
        "by_source_type": _bucket_counts(records, "source_type"),
        "batch2_strata": {
            "has_factcheck_link": len(has_link),
            "no_factcheck_link": len(no_link),
        },
        "no_link_source_type_batch2": dict(
            Counter(str(it["source_type"] or "").strip() or "_unknown" for it in no_link)
        ),
        "text_review_count": len(text_review_rows),
        "first_order": first_order,
        "last_order": (first_order + len(batch_rows) - 1) if batch_rows else None,
        "seed": seed,
        "min_words": min_words,
        "jaccard_threshold": jaccard_threshold,
        "language_method": "src/profile_corpus.py (TL/EN function words; english only if tl==0 and en>=2)",
        "existing_files_read": existing_files,
        "existing_rows_indexed": existing_rows_indexed,
        "new_files": [str(p) for p in new_paths],
    }
    return batch_rows, status_rows, text_review_rows, report


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build batch2.csv and diagnostics from new T19/T20 CSVs.")
    ap.add_argument("--new", nargs="+", required=True, help="One or more new CSV files in T19/T20 schema")
    ap.add_argument("--existing-dir", default=DEFAULT_EXISTING_DIR, help="Read-only existing data/external directory")
    ap.add_argument("--batch1", default=DEFAULT_BATCH1, help="Path to batch 1 CSV")
    ap.add_argument("--first-order", type=int, default=449, help="Starting order number (default: 449)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for batch 2 artifacts")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for stratum shuffling (default: 42)")
    ap.add_argument("--min-words", type=int, default=10, help="Minimum whitespace words for eligibility (default: 10)")
    ap.add_argument("--jaccard-threshold", type=float, default=0.9, help="Near-duplicate Jaccard cutoff (default: 0.9)")
    args = ap.parse_args(argv)

    existing_dir = Path(args.existing_dir) if args.existing_dir else None
    batch1_path = Path(args.batch1) if args.batch1 else None
    new_paths = [Path(p) for p in args.new]

    batch_rows, status_rows, text_review_rows, report = build_batch2(
        new_paths=new_paths,
        existing_dir=existing_dir,
        batch1_path=batch1_path,
        first_order=args.first_order,
        seed=args.seed,
        min_words=args.min_words,
        jaccard_threshold=args.jaccard_threshold,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mb.write_batch_csv(out_dir / "batch2.csv", batch_rows)
    _write_csv(out_dir / "candidate_status.csv", STATUS_COLUMNS, status_rows)
    _write_csv(out_dir / "text_review.csv", TEXT_REVIEW_COLUMNS, text_review_rows)

    html_doc = bt.build_html(batch_rows, core_count=len(batch_rows))
    (out_dir / "labeler_batch2.html").write_text(html_doc, encoding="utf-8")
    report["labeler_html_built"] = True

    (out_dir / "batch2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
