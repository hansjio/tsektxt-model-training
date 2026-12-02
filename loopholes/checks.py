"""Checks for likely panel objections, on the labeled Taglish test set. Aggregates only, no post text.

    python loopholes/checks.py                      (from the repository root)
    python loopholes/checks.py --test <taglish_test.csv> --ai-dir <dir with ai_*.csv>

Nothing is trained and no model is loaded. Labels: 1 = credible, 0 = not credible.
"""
import argparse
import glob
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_features import (EN_FUNCTION_WORDS, POLITICIANS, TL_FUNCTION_WORDS,  # noqa: E402
                            _POLITICIAN_RES, build_features, parse_count)

_WORD = re.compile(r"[a-zñ][a-zñ'-]+", re.IGNORECASE)
_URL = re.compile(r"https?://\S*|www\.\S*", re.IGNORECASE)


def table(df, a, b):
    t = pd.crosstab(df[a].astype(str), df[b].astype(str))
    return {str(i): {str(c): int(t.loc[i, c]) for c in t.columns} for i in t.index}


def domain(u):
    if not isinstance(u, str) or not u.startswith("http"):
        return ""
    parts = urlparse(u).netloc.lower().replace("www.", "")
    if parts == "web.archive.org":
        m = re.search(r"/web/[^/]+/(https?://.+)$", u)
        return domain(m.group(1)) if m else parts
    return parts


def log_odds(docs_a, docs_b, top=20, min_df=3):
    """Weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008); z > 0 leans to group A."""
    ca, cb, df = Counter(), Counter(), Counter()
    for docs, c in ((docs_a, ca), (docs_b, cb)):
        for d in docs:
            c.update(d)
            df.update(set(d))
    vocab = [w for w in df if df[w] >= min_df]
    na, nb = sum(ca.values()), sum(cb.values())
    prior = {w: ca[w] + cb[w] for w in vocab}
    a0 = sum(prior.values())
    out = []
    for w in vocab:
        ya, yb, aw = ca[w], cb[w], prior[w]
        d = math.log((ya + aw) / (na + a0 - ya - aw)) - math.log((yb + aw) / (nb + a0 - yb - aw))
        z = d / math.sqrt(1 / (ya + aw) + 1 / (yb + aw))
        out.append((w, z, ya, yb, df[w]))
    out.sort(key=lambda r: -r[1])
    fmt = lambda r: {"word": r[0], "z": round(r[1], 2), "n_not_credible": r[2], "n_credible": r[3], "posts": r[4]}
    return {"vocab_min_posts": min_df, "vocab_size": len(vocab),
            "toward_not_credible": [fmt(r) for r in out[:top]],
            "toward_credible": [fmt(r) for r in out[::-1][:top]],
            "n_words_abs_z_over_1.96": sum(abs(r[1]) > 1.96 for r in out)}


def main():
    ap = argparse.ArgumentParser()
    ext = ROOT / "data" / "external"
    ap.add_argument("--test", default=str(ext / "taglish_final" / "taglish_test.csv"))
    ap.add_argument("--import-csv", default=str(ext / "annotation_tab_import.csv"))
    ap.add_argument("--ai-dir", default=str(ext / "labeling" / "ai_internal_DO_NOT_SHARE"))
    ap.add_argument("--out", default=str(ROOT / "results" / "loopholes"))
    args = ap.parse_args()

    t = pd.read_csv(args.test)
    imp = pd.read_csv(args.import_csv)
    bf = build_features(imp)
    # A few post_ids are shared by two URLs, so join on both (build_features keeps the row order).
    feat = imp[["post_id", "url", "text_origin", "language_check"]].copy()
    feat["has_url"] = bf["has_url"].to_numpy()
    feat = feat.drop_duplicates(["post_id", "url"])
    m = t.merge(feat, on=["post_id", "url"], how="left", validate="one_to_one")
    assert len(m) == len(t) and m["has_url"].notna().all()
    m["has_url"] = m["has_url"].astype(int)
    m["route"] = m["factcheck_link"].fillna("").astype(str).str.startswith("http").map(
        {True: "with_factcheck_link", False: "without_factcheck_link"})
    m["y"] = m["label"].map({1: "credible", 0: "not_credible"})
    m["text_origin"] = m["text_origin"].fillna("blank")
    res = {"n": int(len(m)), "labels": m["y"].value_counts().to_dict()}

    # 1. Is "link in text" a by-product of where the text was copied from?
    res["link_in_text"] = {
        "by_label": table(m, "y", "has_url"),
        "by_text_origin": table(m, "text_origin", "has_url"),
        "label_by_text_origin": table(m, "text_origin", "y"),
        "by_label_posts_copied_from_post_only": table(m[m.text_origin == "copied_from_post"], "y", "has_url"),
    }

    # 2. Who is the evidence, and do posts share evidence (non-independent rows)?
    ai = []
    for f in glob.glob(str(Path(args.ai_dir) / "ai_*.csv")):
        d = pd.read_csv(f)
        d["ai_file"] = Path(f).name
        ai.append(d)
    ai = pd.concat(ai, ignore_index=True)
    ev = []
    for _, r in m.iterrows():
        c = ai[(ai.post_id == r.post_id) & (ai.order == r.order)]
        src = str(r.get("ai_source_file", ""))
        if src and (c.ai_file == Path(src).name).any():
            c = c[c.ai_file == Path(src).name]
        c = c[c.ai_evidence_url.fillna("").str.startswith("http")]
        ev.append(c.ai_evidence_url.iloc[-1] if len(c) else "")
    m["evidence"] = ev
    m["evidence_domain"] = m["evidence"].map(domain)

    def own_outlet(r):
        acc = re.sub(r"[^a-z]", "", str(r.get("source_account", "")).lower())
        dom = re.sub(r"[^a-z]", "", r["evidence_domain"].split(".")[0])
        return bool(dom and len(acc) >= 3 and (dom in acc or acc.replace("dotcom", "").replace("news", "") == dom))

    m["own_outlet"] = m.apply(own_outlet, axis=1)
    news = m[m.source_type == "news_outlet"]
    reused = m[m.evidence != ""].groupby("evidence").size()
    res["evidence"] = {
        "rows_with_evidence_url": int((m.evidence != "").sum()),
        "top_domains_credible": dict(Counter(m[m.y == "credible"].evidence_domain).most_common(12)),
        "top_domains_not_credible": dict(Counter(m[m.y == "not_credible"].evidence_domain).most_common(12)),
        "news_outlet_posts": int(len(news)),
        "news_outlet_posts_with_own_outlet_as_evidence": int(news.own_outlet.sum()),
        "all_posts_with_own_outlet_as_evidence": int(m.own_outlet.sum()),
        "posts_sharing_an_evidence_page_with_another_post": int(reused[reused > 1].sum()),
        "evidence_pages_used_more_than_once": int((reused > 1).sum()),
    }

    # 3. How much of the set is Taglish rather than mostly Tagalog or mostly English?
    def mix(text):
        w = [x.lower() for x in _WORD.findall(_URL.sub(" ", str(text)))]
        tl = sum(x in TL_FUNCTION_WORDS for x in w)
        en = sum(x in EN_FUNCTION_WORDS for x in w)
        if tl and en:
            return "both_tagalog_and_english_function_words"
        return "tagalog_function_words_only" if tl else "english_function_words_only" if en else "neither"

    m["mix"] = m["text"].map(mix)
    res["language"] = {"function_word_mix": m["mix"].value_counts().to_dict(),
                       "screening_language_check": m["language_check"].fillna("blank").value_counts().to_dict(),
                       "note": "Function-word presence is a rough proxy, not a validated language identifier."}

    # 4. Candidate visibility and targeting (corpus analysis promised in Chapter I and III).
    cand = {}
    for name in POLITICIANS:
        hit = m["text"].astype(str).map(lambda s: bool(_POLITICIAN_RES[name].search(s)))
        n = int(hit.sum())
        nc = int((hit & (m.y == "not_credible")).sum())
        cand[name] = {"posts": n, "credible": n - nc, "not_credible": nc,
                      "share_not_credible": round(nc / n, 4) if n else None}
    any_hit = m["text"].astype(str).map(lambda s: any(r.search(s) for r in _POLITICIAN_RES.values()))
    res["candidates"] = {"per_candidate": cand,
                         "posts_naming_any": int(any_hit.sum()),
                         "share_not_credible_naming_any": round(float((m[any_hit].y == "not_credible").mean()), 4),
                         "share_not_credible_naming_none": round(float((m[~any_hit].y == "not_credible").mean()), 4),
                         "by_route": {k: {c: int(g["text"].astype(str).map(
                             lambda s, c=c: bool(_POLITICIAN_RES[c].search(s))).sum()) for c in POLITICIANS}
                             for k, g in m.groupby("route")}}

    # 5. Corpus words by label (all words except function words; names stay in).
    stop = TL_FUNCTION_WORDS | EN_FUNCTION_WORDS

    def toks(s):
        return [x.lower() for x in _WORD.findall(_URL.sub(" ", str(s))) if x.lower() not in stop]

    res["corpus_words"] = log_odds([toks(s) for s in m[m.y == "not_credible"].text],
                                   [toks(s) for s in m[m.y == "credible"].text])

    # 6. Engagement, descriptive only (captured 2026).
    eng = {}
    for col in ("reactions_count", "shares_reposts_count", "comments_count"):
        v = m[col].map(parse_count)
        eng[col] = {y: {"filled": int(v[m.y == y].notna().sum()), "of": int((m.y == y).sum()),
                        "median": None if v[m.y == y].dropna().empty else float(v[m.y == y].median())}
                    for y in ("credible", "not_credible")}
    res["engagement_descriptive"] = eng

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
