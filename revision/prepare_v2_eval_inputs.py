"""Build cleaned test-only supplementary benchmark (taglish_test_v2.csv) and defended-split exposure mask."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
APP_SITE = ROOT.parent / "tsektxt-app" / ".venv" / "Lib" / "site-packages"
if APP_SITE.exists() and str(APP_SITE) not in sys.path:
    sys.path.append(str(APP_SITE))

from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

BENCH_CSV = ROOT / "data" / "external" / "final_defense_2026-12-06" / "frozen_benchmark.csv"
OLD_PROCESSED = ROOT / "data" / "external" / "_superseded" / "pre_revision_2026-12-06" / "data" / "processed"
V2_PROCESSED = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
OUT_EXT = ROOT / "data" / "external" / "revision_v2_2026-12-07"
OUT_EXT.mkdir(parents=True, exist_ok=True)


def norm_words(t: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", str(t)).casefold()))


def sha256(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def main() -> None:
    # 1. Build cleaned test-only supplementary file (zero metadata/evidence/summaries in model input)
    bench = pd.read_csv(BENCH_CSV)
    assert len(bench) == 300
    assert bench["Review ID"].is_unique
    assert (bench["Final Annotation"].astype(int) == bench["human_final_label"].astype(int)).all()

    rows = []
    for _, r in bench.iterrows():
        raw_post = str(r["Post text"])
        cleaned_post = clean_text(raw_post)
        assert cleaned_post and clean_text(cleaned_post) == cleaned_post
        rows.append(
            {
                "id": str(r["Review ID"]),
                "text": cleaned_post,
                "raw_text": raw_post,
                "label": int(r["Final Annotation"]),
                "is_taglish": bool(r["is_taglish"]),
                "word_count": len(cleaned_post.split()),
                "raw_post_sha256": sha256(raw_post),
                "cleaned_text_sha256": sha256(cleaned_post),
                "cleaner_version": CLEANER_VERSION,
            }
        )
    ext_df = pd.DataFrame(rows)
    ext_out = OUT_EXT / "taglish_test_v2.csv"
    ext_df.to_csv(ext_out, index=False, encoding="utf-8")

    # 2. Identify mutually held-out rows in v2 test.csv vs old defended train/val splits
    old_train = pd.read_csv(OLD_PROCESSED / "train.csv")
    old_val = pd.read_csv(OLD_PROCESSED / "val.csv")
    old_test = pd.read_csv(OLD_PROCESSED / "test.csv")

    old_train_val_keys = {norm_words(t) for t in old_train["text"]} | {norm_words(t) for t in old_val["text"]}
    old_test_keys = {norm_words(t) for t in old_test["text"]}

    v2_test = pd.read_csv(V2_PROCESSED / "test.csv")
    exp_rows = []
    for _, r in v2_test.iterrows():
        nk = norm_words(r["text"])
        in_tv = nk in old_train_val_keys
        in_te = nk in old_test_keys
        exp_rows.append(
            {
                "id": int(r["id"]),
                "in_defended_train_or_val": in_tv,
                "in_defended_test": in_te,
                "mutually_held_out": not in_tv,
            }
        )
    exp_df = pd.DataFrame(exp_rows)
    exp_out = V2_PROCESSED / "defended_test_exposure.csv"
    exp_df.to_csv(exp_out, index=False, encoding="utf-8")

    summary = {
        "supplementary_total": len(ext_df),
        "supplementary_taglish": int(ext_df["is_taglish"].sum()),
        "supplementary_labels": {str(k): int(v) for k, v in ext_df["label"].value_counts().sort_index().items()},
        "v2_test_total": len(exp_df),
        "v2_test_in_defended_train_or_val": int(exp_df["in_defended_train_or_val"].sum()),
        "v2_test_mutually_held_out": int(exp_df["mutually_held_out"].sum()),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
