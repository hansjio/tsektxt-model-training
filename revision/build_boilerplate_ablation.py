"""Build publisher-boilerplate ablation splits preserving exact v2 split membership.

Reads data/processed/revision_v2_2026-12-07/{train,val,test}.csv and strips explicit
publisher CTA footers, featured-comment footers, ministry footers, embedded ad tokens,
and terminal Source: credits for the Section B boilerplate ablation experiment.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
OUT_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07_no_boilerplate"

PATTERNS = [
    ("grp_featured_comment", re.compile(r"(?:-{3,}|_{3,})?\s*This is a GRP Featured Comment\.?\s*Join the discussion!.*$", re.I)),
    ("newsmediaph_cta", re.compile(r"(?:What can you say about this(?: story)?\?|So what can you say about this one\?)\s*(?:Let us know your thoughts|Leave your comments below).*?(?:visit our website more often for more updates\.?|with your friends on Facebook\.?)?", re.I)),
    ("newsmediaph_disclaimer", re.compile(r"This website cannot guarantee the legitimacy of some of the information.*$", re.I)),
    ("return_visit_tail", re.compile(r"(?:And also,\s*)?visit our website more often for more updates\.?$", re.I)),
    ("ministry_footer", re.compile(r"For this and other materials contact ODB.*$", re.I)),
    ("tp_donation_extended", re.compile(r"(?:Did you like this post\?\s*)?Help ThinkingPinoy(?:\.com)? stay up!.*?Even as little as 50 pesos will be a great help!.*?(?:Follow @iMthinkingPinoy)?", re.I)),
    ("tp_share_banner", re.compile(r"PLEASE\s+(?:DON['’]T\s+FORGET\s+TO\s+)?SHARE!\s*(?:THANKS!|RELATED POSTS:)?|DONT FORGET TO SHARE!\s*(?:RELATED POSTS:)?", re.I)),
    ("terminal_source_credit", re.compile(r"\bSources?\s*:\s*\S.{0,120}$", re.I)),
    ("embedded_ad_label", re.compile(r"(?<=[.!?])(?:Advertisement|Sponsor)(?=[A-Z“\"])")),
]


def strip_boilerplate(text: str) -> tuple[str, list[str]]:
    hits = []
    cur = str(text)
    for name, rx in PATTERNS:
        nxt = rx.sub(" ", cur)
        if nxt != cur:
            hits.append(name)
            cur = nxt
    cur = re.sub(r"\s+", " ", cur).strip()
    return cur, hits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"splits": {}, "pattern_hits": {}}
    from collections import Counter
    pc = Counter()

    for split in ("train", "val", "test"):
        df = pd.read_csv(SRC_DIR / f"{split}.csv")
        cleaned_list = []
        changed = 0
        for t in df["text"]:
            ct, hits = strip_boilerplate(t)
            if not ct:
                ct = str(t)  # safety guard: never produce empty text
            if ct != t:
                changed += 1
            pc.update(hits)
            cleaned_list.append(ct)
        out_df = df.copy()
        out_df["text"] = cleaned_list
        out_df["word_count"] = out_df["text"].str.split().str.len()
        out_df.to_csv(OUT_DIR / f"{split}.csv", index=False, encoding="utf-8")
        summary["splits"][split] = {"n": int(len(out_df)), "modified": int(changed), "min_words": int(out_df["word_count"].min())}

    summary["pattern_hits"] = dict(pc)
    (OUT_DIR / "boilerplate_ablation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
