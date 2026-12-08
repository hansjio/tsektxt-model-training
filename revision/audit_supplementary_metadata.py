"""Audit supplementary test-only cohort metadata (300 total, 245 Taglish, 55 non-Taglish) and evidence availability."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH_CSV = ROOT / "data" / "external" / "final_defense_2026-12-06" / "frozen_benchmark.csv"
REMOVED_CSV = ROOT / "data" / "external" / "final_defense_2026-12-06" / "removed_rows.csv"
OUT_JSON = ROOT / "results" / "revision_v2_2026-12-07" / "supplementary_cohort_audit.json"

HTTP_RE = re.compile(r"https?://", re.I)


def cohort_stats(df: pd.DataFrame) -> dict:
    lc = {str(k): int(v) for k, v in df["Final Annotation"].astype(int).value_counts().sort_index().items()}
    wc = df["Post text"].astype(str).str.split().str.len()
    return {
        "n": int(len(df)),
        "label_counts": lc,
        "platforms": {str(k): int(v) for k, v in df["Platform"].fillna("blank").value_counts().items()},
        "language_patterns": {str(k): int(v) for k, v in df["Language pattern"].fillna("blank").value_counts().items()},
        "word_count_median": float(wc.median()),
        "word_count_min": int(wc.min()),
        "word_count_max": int(wc.max()),
        "blank_evidence_urls": int(df["Evidence URL(s)"].fillna("").str.strip().eq("").sum()),
        "no_http_url_in_evidence_or_target": int(
            (~df["Evidence URL(s)"].fillna("").str.contains(HTTP_RE) & ~df["evidence_urls_parsed"].fillna("").str.contains(HTTP_RE)).sum()
        ),
        "nonblank_adjudication_notes": int(df["Adjudication notes"].fillna("").str.strip().ne("").sum()),
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(BENCH_CSV)
    removed = pd.read_csv(REMOVED_CSV) if REMOVED_CSV.exists() else pd.DataFrame()
    tag = bench[bench["is_taglish"].astype(bool)]
    nontag = bench[~bench["is_taglish"].astype(bool)]

    out = {
        "full_300": cohort_stats(bench),
        "taglish_245": cohort_stats(tag),
        "non_taglish_55": cohort_stats(nontag),
        "removed_rows_count": int(len(removed)),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v["n"] if isinstance(v, dict) else v for k, v in out.items()}, indent=2))
    print("Taglish labels:", out["taglish_245"]["label_counts"], "| Non-Taglish labels:", out["non_taglish_55"]["label_counts"])


if __name__ == "__main__":
    main()
