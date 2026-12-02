"""Sensitivity: some copied posts had line breaks inside links ("https:// bit.ly/x"), which URL removal missed.

    python loopholes/link_fragments.py        (from the repository root; runs the three frozen models on 152 posts)

Writes aggregates to results/loopholes/link_fragments.json. The repaired text stays in data/external (private).
Labels: 1 = credible, 0 = not credible. Post-hoc.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["roberta-tagalog", "mbert", "xlmr"]
# a scheme followed by white space, then the pieces of the broken address (tokens holding "." or "/")
FRAGMENT = re.compile(r"https?://(?:\s+(?=\S*[./])\S+)*\s*…?")


def main():
    final = ROOT / "data" / "external" / "taglish_final"
    t = pd.read_csv(final / "taglish_test.csv")
    had = t["text"].str.contains("http")
    t["text"] = t["text"].map(lambda s: re.sub(r"\s+", " ", FRAGMENT.sub(" ", str(s))).strip())
    assert not t["text"].str.contains("http").any()
    out = final / "linkfix"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "taglish_test_linkfix.csv", index=False)

    res = {"note": "Post-hoc sensitivity.", "n": int(len(t)), "posts_with_fragments": int(had.sum()),
           "labels_of_those": {str(k): int(v) for k, v in t[had]["label"].value_counts().items()},
           "min_words_after": int(t["text"].str.split().str.len().min()), "models": {}}
    for m in MODELS:
        subprocess.run([sys.executable, "src/evaluate_external.py", "--model", m, "--csv",
                        str(out / "taglish_test_linkfix.csv"), "--out-dir", str(out)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        a = pd.read_csv(final / m / "external_predictions.csv", encoding="utf-8-sig")
        b = pd.read_csv(out / m / "external_predictions.csv")
        j = a.merge(b, on="id", suffixes=("_old", "_new"), validate="one_to_one")
        nc = (j.y_true_old == 0).astype(int)
        res["models"][m] = {
            "decisions_changed": int((j.y_pred_old != j.y_pred_new).sum()),
            "accuracy_reported": round(accuracy_score(j.y_true_old, j.y_pred_old), 4),
            "accuracy_repaired": round(accuracy_score(j.y_true_old, j.y_pred_new), 4),
            "roc_auc_reported": round(roc_auc_score(nc, 1 - j.prob_credible_old), 4),
            "roc_auc_repaired": round(roc_auc_score(nc, 1 - j.prob_credible_new), 4),
        }
    p = ROOT / "results" / "loopholes" / "link_fragments.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
