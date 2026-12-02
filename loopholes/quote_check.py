"""Re-open a sample of AI evidence pages and test whether the recorded quote is on the page. Saves a per-row log.

    python loopholes/quote_check.py --files a.csv b.csv --out results/loopholes/quote_check_batch2.json

All not-credible rows are sampled (up to --n), then random credible rows (seed 42). Only evidence quotes (<= 15 words),
evidence URLs and order numbers are written; no post text. Labels: 1 = credible, 0 = not credible.
"""
import argparse
import html
import json
import random
import re
import time
import unicodedata
import urllib.request
from datetime import datetime

import pandas as pd


def norm(s):
    s = unicodedata.normalize("NFKC", html.unescape(s))
    return " ".join(re.sub(r"[^0-9a-zA-ZñÑ]+", " ", s).lower().split())


def page_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research quote check)"})
    with urllib.request.urlopen(req, timeout=40) as r:
        raw = r.read(4_000_000).decode("utf-8", errors="replace")
    body = re.sub(r"(?is)<(style)[^>]*>.*?</\1>", " ", raw)
    # tags removed; also keep the raw source, since some sites ship the article inside script data
    return norm(re.sub(r"(?s)<[^>]+>", " ", body)), norm(re.sub(r"\\[nrt]|<[^>]+>|\\u003c[^ ]*?\\u003e", " ", raw))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--delay", type=float, default=4.0)
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in a.files], ignore_index=True)
    d = d[pd.to_numeric(d.ai_label, errors="coerce").isin([0, 1])].copy()
    d["ai_label"] = d.ai_label.astype(float).astype(int)
    nc = d[d.ai_label == 0]
    rng = random.Random(42)
    pick = list(nc.index)[: a.n]
    rest = list(d[d.ai_label == 1].index)
    pick += rng.sample(rest, max(0, min(a.n - len(pick), len(rest))))
    rows = []
    for i in pick:
        r = d.loc[i]
        rec = {"order": int(r.order), "ai_label": int(r.ai_label), "evidence_url": r.ai_evidence_url,
               "quote": r.ai_evidence_quote}
        try:
            visible, source = page_text(r.ai_evidence_url)
            q = norm(str(r.ai_evidence_quote))
            rec["result"] = "quote_found" if (q in visible or q in source) else "quote_not_found"
        except Exception as e:  # blocked or gone: reported, never bypassed
            rec["result"] = "page_not_loaded"
            rec["error"] = f"{type(e).__name__}: {str(e)[:80]}"
        rows.append(rec)
        print(rec["order"], rec["ai_label"], rec["result"])
        time.sleep(a.delay)
    summary = pd.Series([r["result"] for r in rows]).value_counts().to_dict()
    json.dump({"checked_at": datetime.now().isoformat(timespec="seconds"), "sampled": len(rows),
               "summary": summary, "rows": rows}, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(summary)


if __name__ == "__main__":
    main()
