"""Build a priority-ordered, de-hinted labeling batch from annotation_tab_import.csv.

    python labeling/make_batch.py
    python labeling/make_batch.py --csv E:/repos/tsektxt-model-training/data/external/annotation_tab_import.csv --out-dir .tmp/labeling

Outputs batch.csv (strict column whitelist, no AI hints or labels) and batch_report.json.
Pure Python standard library.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BATCH_COLUMNS = [
    "order",
    "core",
    "post_id",
    "url",
    "text",
    "platform",
    "post_date",
    "factcheck_link",
]

DEFAULT_CSV = Path("data/external/annotation_tab_import.csv")
DEFAULT_OUT = Path("data/external/labeling")


def is_http_url(val):
    return (val or "").strip().lower().startswith("http")


def filter_rows(rows, min_words=10, keep_english=False):
    """Return (eligible_rows, primary_excluded_counts, condition_fail_counts)."""
    eligible = []
    primary = Counter()
    conditions = Counter()

    for r in rows:
        screen = (r.get("screen") or "").strip().lower()
        lang = (r.get("language_check") or "").strip().lower()
        words = len((r.get("text") or "").split())
        url_ok = is_http_url(r.get("url"))

        fails = []
        if screen == "drop":
            fails.append("screen_drop")
        if not keep_english and lang == "english":
            fails.append("language_english")
        if words < min_words:
            fails.append(f"below_{min_words}_words")
        if not url_ok:
            fails.append("missing_or_non_http_url")

        if fails:
            primary[fails[0]] += 1
            for f in fails:
                conditions[f] += 1
        else:
            eligible.append(r)

    return eligible, dict(primary), dict(conditions)


def proportional_interleave(rows, key_fn, rng):
    """Shuffle each source_type bucket and interleave via Sainte-Lague so every prefix is proportional."""
    if not rows:
        return []
    buckets = defaultdict(list)
    for r in rows:
        buckets[key_fn(r)].append(r)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])

    totals = {k: len(buckets[k]) for k in keys}
    idx = {k: 0 for k in keys}
    out = []
    total_n = len(rows)
    for _ in range(total_n):
        best_k = min(
            (k for k in keys if idx[k] < totals[k]),
            key=lambda k: (idx[k] + 0.5) / totals[k],
        )
        out.append(buckets[best_k][idx[best_k]])
        idx[best_k] += 1
    return out


def order_stratum(rows, seed, proportional_by_source=False):
    """Order screen=ready before screen!=ready (check); shuffle deterministically with seed."""
    rng = random.Random(seed)
    ready = [r for r in rows if (r.get("screen") or "").strip().lower() == "ready"]
    other = [r for r in rows if (r.get("screen") or "").strip().lower() != "ready"]

    if proportional_by_source:
        key_fn = lambda r: (r.get("source_type") or "").strip() or "_unknown"
        return proportional_interleave(ready, key_fn, rng) + proportional_interleave(other, key_fn, rng)

    rng.shuffle(ready)
    rng.shuffle(other)
    return ready + other


def build_batch(rows, min_words=10, keep_english=False, core=220, seed=42):
    """Filter, stratify, order, and format rows into batch records + summary report."""
    eligible, primary_excl, cond_excl = filter_rows(rows, min_words=min_words, keep_english=keep_english)

    has_link = [r for r in eligible if is_http_url(r.get("factcheck_link"))]
    no_link = [r for r in eligible if not is_http_url(r.get("factcheck_link"))]

    ordered_link = order_stratum(has_link, seed=seed, proportional_by_source=False)
    ordered_nolink = order_stratum(no_link, seed=seed, proportional_by_source=True)

    combined = []
    i = 0
    while i < len(ordered_link) and i < len(ordered_nolink):
        combined.append(ordered_link[i])
        combined.append(ordered_nolink[i])
        i += 1
    combined.extend(ordered_link[i:])
    combined.extend(ordered_nolink[i:])

    batch_rows = []
    for order_idx, r in enumerate(combined, start=1):
        fc = (r.get("factcheck_link") or "").strip()
        batch_rows.append(
            {
                "order": order_idx,
                "core": 1 if order_idx <= core else 0,
                "post_id": (r.get("post_id") or "").strip(),
                "url": (r.get("url") or "").strip(),
                "text": r.get("text") or "",
                "platform": (r.get("platform") or "").strip(),
                "post_date": (r.get("post_date") or "").strip(),
                "factcheck_link": fc if is_http_url(fc) else "",
            }
        )

    core_src = combined[:core]
    spares_src = combined[core:]
    count_strata = lambda items: {
        "has_factcheck_link": sum(1 for r in items if is_http_url(r.get("factcheck_link"))),
        "no_factcheck_link": sum(1 for r in items if not is_http_url(r.get("factcheck_link"))),
    }
    count_nolink_sources = lambda items: dict(
        Counter((r.get("source_type") or "").strip() or "_unknown" for r in items if not is_http_url(r.get("factcheck_link")))
    )

    report = {
        "rows_in": len(rows),
        "rows_eligible": len(eligible),
        "rows_excluded": len(rows) - len(eligible),
        "filters": {
            "min_words": min_words,
            "keep_english": keep_english,
            "screen_not_drop": True,
            "url_starts_with_http": True,
            "core": core,
            "seed": seed,
        },
        "excluded_counts": primary_excl,
        "excluded_condition_counts": cond_excl,
        "strata_overall": count_strata(combined),
        "strata_core": count_strata(core_src),
        "strata_spares": count_strata(spares_src),
        "core_rows": len(core_src),
        "spare_rows": len(spares_src),
        "no_link_source_type_overall": count_nolink_sources(combined),
        "no_link_source_type_core": count_nolink_sources(core_src),
    }
    return batch_rows, report


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_batch_csv(path, batch_rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=BATCH_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(batch_rows)


def main():
    ap = argparse.ArgumentParser(description="Build priority-ordered labeling batch CSV and report.")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="Path to annotation_tab_import.csv")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT), help="Output directory for batch.csv and batch_report.json")
    ap.add_argument("--min-words", type=int, default=10, help="Minimum whitespace-separated words in text (default: 10)")
    ap.add_argument("--keep-english", action="store_true", help="Keep rows marked language_check=english")
    ap.add_argument("--core", type=int, default=220, help="Number of core posts (default: 220)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for stratum shuffling (default: 42)")
    args = ap.parse_args()

    rows = read_csv(args.csv)
    batch_rows, report = build_batch(
        rows,
        min_words=args.min_words,
        keep_english=args.keep_english,
        core=args.core,
        seed=args.seed,
    )
    report["input_csv"] = str(args.csv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_batch_csv(out_dir / "batch.csv", batch_rows)
    with open(out_dir / "batch_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
