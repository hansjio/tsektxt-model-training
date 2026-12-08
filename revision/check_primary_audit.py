"""Independently replay the saved audit against the reconciled candidate CSV."""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

from audit_primary_text import REVIEW, SOURCE, SNAPSHOT, clean_surface, file_hash


def json_lines(path):
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(line) for line in f)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC",text).casefold())


def fivegrams(text):
    w = words(text)
    return set(zip(w, w[1:], w[2:], w[3:], w[4:]))


def verify_external(workbook, texts, folder):
    assert file_hash(workbook) == SNAPSHOT
    wb = load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = iter(wb["Final Supplementary Dataset"].values)
        fields = next(rows)
        posts = {r[fields.index("Review ID")]:r[fields.index("Post text")] for r in rows if r[fields.index("Review ID")] is not None}
    finally:
        wb.close()
    index = defaultdict(list)
    sizes = {}
    for rid,text in posts.items():
        grams = fivegrams(text)
        assert grams, "Review short posts separately"
        sizes[rid] = len(grams)
        for gram in grams:
            index[gram].append(rid)
    hits = set()
    most = 0
    for k,text in texts.items():
        grams = fivegrams(text)
        shared = Counter(rid for g in grams for rid in index.get(g, ()))
        for rid,n in shared.items():
            most = max(most,n)
            if 10*n >= 7*sizes[rid] or n >= 8:
                hits.add((k,rid))
    saved = {(k,r["review_id"]) for r in json_lines(folder/"supplementary_overlap.jsonl") for k in r["primary_ids"]}
    assert len(posts) == 300 and saved == hits
    return dict(posts=len(posts), matched_pairs=len(saved), maximum_shared_distinct_fivegrams=most)


def verify(folder, workbook):
    summary = json.loads((folder/"summary.json").read_text())
    reviews = {r["worksheet_row"]:r for r in json_lines(folder/"text_review.jsonl")}
    proposed = {int(r["worksheet_row"]):r for r in read_csv(folder/"master_proposals.csv")}
    assert set(proposed) == {k for k,r in reviews.items() if r["status"] == "propose"}
    reference = {int(r["worksheet_row"]):int(r["verified_project_label"]) for r in read_csv(SOURCE/"verified_project_labels_v2.csv")}
    flags = {int(r["worksheet_row"]) for r in read_csv(REVIEW/"update1_encoding_flags.csv")}
    assert flags == {k for k,r in reviews.items() if r["escape_spans"]}
    texts = {}
    for r in read_csv(REVIEW/"primary_review.csv"):
        k, t = int(r["worksheet_row"]), r["clean_candidate"]
        if r["review_flags"]:
            assert set(r["review_flags"].split("|")) <= set(reviews[k]["findings"])
        if k in reviews:
            item = reviews[k]
            assert item["candidate_sha256"] == hashlib.sha256(t.encode()).hexdigest()
            assert item["verified_project_label"] == reference[k]
            end = 0
            pieces = []
            for e in item["edits"]:
                assert end <= e["start"] <= e["end"] and t[e["start"]:e["end"]] == e["old"]
                pieces.extend([t[end:e["start"]],e["new"]])
                end = e["end"]
            t = "".join(pieces) + t[end:]
            assert item["proposed_sha256"] == hashlib.sha256(t.encode()).hexdigest()
            if item["edits"]:
                assert t == item["proposed_text"]
            if k in proposed:
                assert t == proposed[k]["proposed_text"] and int(proposed[k]["verified_project_label"]) == reference[k]
        assert k not in texts
        texts[k] = t
    assert set(texts) == set(reference) and len(texts) == 25398
    for t in ("", "?!", max(texts.values(), key=len)):
        assert clean_surface(t) == t
    # All exact and word-sequence groups, independent of candidate retrieval.
    exact, lexical = defaultdict(list), defaultdict(list)
    for k,t in texts.items():
        exact[t].append(k)
        lexical[" ".join(words(t))].append(k)
    exact_sets = {tuple(sorted(ids)) for ids in exact.values() if len(ids)>1}
    saved = {tuple(sorted(m["worksheet_row"] for m in g["members"])) for g in json_lines(folder/"exact_groups.jsonl")}
    assert saved == exact_sets
    pairs = list(json_lines(folder/"near_pairs.jsonl"))
    expected = {(a,b) for ids in lexical.values() for i,a in enumerate(sorted(ids)) for b in sorted(ids)[i+1:] if texts[a]!=texts[b]}
    assert {(p["left"],p["right"]) for p in pairs if p["kind"]=="same word sequence"} == expected
    for p in pairs:
        a,b = p["left"],p["right"]
        x,y = fivegrams(texts[a]),fivegrams(texts[b])
        n = len(x & y)
        assert n == p["shared_5grams"] and round(n/max(1,len(x|y)),5) == p["jaccard"]
        assert round(n/max(1,min(len(x),len(y))),5) == p["shorter_coverage"]
        assert (reference[a] != reference[b]) == p["mixed_labels"]
    components = list(json_lines(folder/"near_components.jsonl"))
    flat = [i for c in components for i in c["worksheet_rows"]]
    assert len(flat) == len(set(flat)) and set(flat) == {p[k] for p in pairs for k in ("left","right")}
    print(json.dumps(dict(primary_rows=len(texts), reviewed=len(reviews), proposals=len(proposed),
                          holds=sum(r["status"]=="hold" for r in reviews.values()), exact_groups=len(saved),
                          word_sequence_pairs=len(expected), rescored_pairs=len(pairs), components=len(components),
                          labels=dict(Counter(reference.values())), snapshot_sha256=summary["snapshot_sha256"],
                          supplementary=verify_external(workbook,texts,folder))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("workbook", type=Path)
    if not __debug__:
        raise RuntimeError("Verification requires Python without -O")
    args = p.parse_args()
    verify(args.output, args.workbook)
