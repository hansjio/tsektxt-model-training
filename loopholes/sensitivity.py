"""Post-hoc sensitivity analyses for the text-origin confound. Labels: 1 = credible, 0 = not credible.

    python loopholes/sensitivity.py            (from the repository root)

Not pre-registered: report as post-hoc. Reuses the frozen nested cross-validation of predictors/rank_predictors.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "predictors"))
sys.path.insert(0, str(ROOT / "src"))
import rank_predictors as rp  # noqa: E402

MODELS = ["roberta-tagalog", "mbert", "xlmr", "baseline-tfidf"]
SEED = 42


def boot_auc(y, s, n=2000):
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i]))
    return {"auc": round(float(roc_auc_score(y, s)), 4),
            "ci95": [round(float(x), 4) for x in np.percentile(out, [2.5, 97.5])]}


def main():
    final = ROOT / "data" / "external" / "taglish_final"
    imp_csv = ROOT / "data" / "external" / "annotation_tab_import.csv"
    merged, _, meta = rp.load_and_prepare_data(str(imp_csv), str(final / "taglish_test.csv"), [])
    imp = pd.read_csv(imp_csv)[["post_id", "url", "text_origin"]].drop_duplicates(["post_id", "url"])
    lbl = pd.read_csv(final / "taglish_test.csv")[["id", "post_id", "url"]]
    org = lbl.merge(imp, on=["post_id", "url"], how="left", validate="one_to_one")
    key = merged[["post_id"]].astype(str).merge(org.astype({"post_id": str}).drop_duplicates("post_id"),
                                                on="post_id", how="left")
    assert len(key) == len(merged) == 152
    quoted = (key["text_origin"] == "quoted_in_factcheck").to_numpy()
    y = merged["y"].to_numpy(int)  # 1 = not credible

    res = {"note": "Post-hoc; not pre-registered.", "n": int(len(y)), "n_not_credible": int(y.sum())}
    res["text_origin"] = {
        "quoted_in_factcheck": {"n": int(quoted.sum()), "not_credible": int(y[quoted].sum())},
        "other": {"n": int((~quoted).sum()), "not_credible": int(y[~quoted].sum())},
        "auc_text_origin_alone": boot_auc(y, quoted.astype(float)),
    }

    content = [f for f in ["log_words", "has_exclaim", "has_question", "caps_word_ratio", "has_hearsay",
                           "mentions_politician", "tl_ratio", "has_url"]]
    res["content_models"] = {}
    for name, feats in (("M1_as_reported", content), ("M1_without_has_url", [f for f in content if f != "has_url"])):
        ev = rp.evaluate_nested_cv(merged, y, feats, SEED)
        sh = rp.run_label_shuffle_test(merged, y, feats, ev["metrics"]["roc_auc"], 1000, SEED)
        res["content_models"][name] = {
            "roc_auc": round(ev["metrics"]["roc_auc"], 4),
            "shuffle_p": round(sh["p_value"], 4),
            "importance_mean": {k: round(v, 4) for k, v in sorted(ev["importance_mean"].items(), key=lambda kv: -kv[1])},
        }

    res["model_auc_within_quoted_text_only"] = {}
    for m in MODELS:
        p = pd.read_csv(final / m / "external_predictions.csv", encoding="utf-8-sig")
        p = org[["id", "text_origin"]].merge(p, on="id", validate="one_to_one")
        assert len(p) == 152
        yy = (p["y_true"] == 0).to_numpy(int)
        score = 1 - p["prob_credible"].to_numpy(float)
        q = (p["text_origin"] == "quoted_in_factcheck").to_numpy()
        res["model_auc_within_quoted_text_only"][m] = {
            "all_152": boot_auc(yy, score), "quoted_only": boot_auc(yy[q], score[q]),
            "n_quoted": int(q.sum()), "not_credible_quoted": int(yy[q].sum())}

    out = ROOT / "results" / "loopholes"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sensitivity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
