"""Revised TF-IDF + class-balanced Logistic Regression comparator (revision v2).

Fits vocabulary and IDF strictly on train.csv, compares (1,1), (1,2), (1,3), and
negation-retaining stopword variants on val.csv, audits coefficient signs against
class order (0=not_credible, 1=credible), and evaluates the frozen choice on test.csv
(plus optional external test CSV cleaned via text_cleaner.clean_text).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
APP_SITE = ROOT.parent / "tsektxt-app" / ".venv" / "Lib" / "site-packages"
if APP_SITE.exists() and str(APP_SITE) not in sys.path:
    sys.path.append(str(APP_SITE))

from eval_metrics import metrics_from  # noqa: E402
from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DEFAULT_OUT_DIR = ROOT / "results" / "revision_v2_2026-12-07" / "baseline-tfidf"

NEGATION_KEEP = {
    "no", "not", "nor", "neither", "never", "none", "nothing", "nowhere",
    "cannot", "can", "without", "against", "few", "more", "most",
}
REVIEWED_EN_STOPWORDS = sorted(set(ENGLISH_STOP_WORDS) - NEGATION_KEEP)


def truncate_words(text: str, max_words: int | None) -> str:
    if not max_words:
        return str(text)
    return " ".join(str(text).split()[:max_words])


def fit_variant(
    train_df: pd.DataFrame,
    ngram_range: tuple[int, int],
    max_words: int | None,
    seed: int,
    stop_words: list[str] | None = None,
):
    pipe = make_pipeline(
        TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=2,
            max_features=200000,
            sublinear_tf=True,
            stop_words=stop_words,
        ),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    )
    x_tr = train_df["text"].map(lambda s: truncate_words(s, max_words))
    pipe.fit(x_tr, train_df["label"].astype(int))
    return pipe


def audit_coefficients(pipe, top_n: int = 15) -> dict:
    vec = pipe.named_steps["tfidfvectorizer"]
    clf = pipe.named_steps["logisticregression"]
    assert list(clf.classes_) == [0, 1], f"Unexpected class order: {clf.classes_}"
    names = np.asarray(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    # In binary sklearn LogReg with classes_=[0, 1], positive coef pushes toward class 1 (credible)
    # and negative coef pushes toward class 0 (not_credible).
    top_not_cred_idx = np.argsort(coefs)[:top_n]
    top_cred_idx = np.argsort(coefs)[-top_n:][::-1]
    return {
        "class_order": [int(c) for c in clf.classes_],
        "coef_interpretation": "negative_coef -> class 0 (not_credible); positive_coef -> class 1 (credible)",
        "vocab_size": int(len(names)),
        "top_not_credible_features": [
            {"feature": str(names[i]), "coef": round(float(coefs[i]), 4)} for i in top_not_idx_safe(top_not_cred_idx)
        ],
        "top_credible_features": [
            {"feature": str(names[i]), "coef": round(float(coefs[i]), 4)} for i in top_not_idx_safe(top_cred_idx)
        ],
    }


def top_not_idx_safe(arr):
    return [int(i) for i in arr]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-words", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--external", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(args.data_dir / "train.csv")
    va = pd.read_csv(args.data_dir / "val.csv")
    te = pd.read_csv(args.data_dir / "test.csv")

    variants = [
        ("unigram_128w", (1, 1), args.max_words, None),
        ("unigram_bigram_128w", (1, 2), args.max_words, None),
        ("trigram_128w", (1, 3), args.max_words, None),
        ("unigram_bigram_negkeep_128w", (1, 2), args.max_words, REVIEWED_EN_STOPWORDS),
    ]

    val_results = {}
    fitted = {}
    x_va_128 = va["text"].map(lambda s: truncate_words(s, args.max_words))
    for name, ng, mw, sw in variants:
        pipe = fit_variant(tr, ng, mw, args.seed, sw)
        pred = pipe.predict(x_va_128)
        m = metrics_from(va["label"].values, pred, pos=0)
        val_results[name] = m
        fitted[name] = (pipe, ng, mw, sw)

    # Select best variant by validation macro_f1 (tie-break accuracy)
    best_name = max(
        val_results,
        key=lambda k: (val_results[k]["macro_f1"], val_results[k]["accuracy"]),
    )
    best_pipe, best_ng, best_mw, best_sw = fitted[best_name]

    x_te_128 = te["text"].map(lambda s: truncate_words(s, args.max_words))
    te_pred = best_pipe.predict(x_te_128)
    te_prob = best_pipe.predict_proba(x_te_128)
    te_metrics = metrics_from(te["label"].values, te_pred, pos=0)
    te_metrics.update(
        model="baseline-tfidf-v2",
        selected_variant=best_name,
        ngram_range=list(best_ng),
        max_words=args.max_words,
        cleaner_version=CLEANER_VERSION,
        truncation_rate_test=float((te["word_count"] > args.max_words).mean()),
    )

    # Majority-class reference (class 1 = credible in training set)
    maj_label = int(tr["label"].value_counts().idxmax())
    maj_pred = np.full(len(te), maj_label, dtype=int)
    maj_metrics = metrics_from(te["label"].values, maj_pred, pos=0)
    maj_metrics.update(model="majority-class-reference", majority_class=maj_label)

    # Full-text (1, 2) reference
    full_pipe = fit_variant(tr, (1, 2), None, args.seed, None)
    full_pred = full_pipe.predict(te["text"])
    full_metrics = metrics_from(te["label"].values, full_pred, pos=0)
    full_metrics.update(model="baseline-tfidf-fulltext-v2", ngram_range=[1, 2], max_words=None)

    coef_audit = audit_coefficients(best_pipe, top_n=15)

    (args.out_dir / "val_comparison.json").write_text(json.dumps(val_results, indent=2), encoding="utf-8")
    (args.out_dir / "metrics.json").write_text(json.dumps(te_metrics, indent=2), encoding="utf-8")
    (args.out_dir / "metrics_majority.json").write_text(json.dumps(maj_metrics, indent=2), encoding="utf-8")
    (args.out_dir / "metrics_fulltext.json").write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")
    (args.out_dir / "coefficient_audit.json").write_text(json.dumps(coef_audit, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            "id": te["id"],
            "y_true": te["label"],
            "y_pred": te_pred,
            "prob_not_credible": te_prob[:, 0],
            "prob_credible": te_prob[:, 1],
        }
    ).to_csv(args.out_dir / "test_predictions.csv", index=False)

    model_dir = ROOT / "models" / "revision_v2_2026-12-07" / "baseline-tfidf"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipe": best_pipe, "variant": best_name, "max_words": args.max_words, "cleaner_version": CLEANER_VERSION},
        model_dir / "model.joblib",
    )

    if args.external:
        ext_df = pd.read_csv(args.external)
        text_col = "Post text" if "Post text" in ext_df.columns else "text"
        label_col = "Final Annotation" if "Final Annotation" in ext_df.columns else "label"
        id_col = "Review ID" if "Review ID" in ext_df.columns else "id"
        ext_texts = ext_df[text_col].map(clean_text).map(lambda s: truncate_words(s, args.max_words))
        ext_y = ext_df[label_col].astype(int).values
        ext_pred = best_pipe.predict(ext_texts)
        ext_prob = best_pipe.predict_proba(ext_texts)
        ext_m = metrics_from(ext_y, ext_pred, pos=0)
        ext_m.update(model="baseline-tfidf-v2", selected_variant=best_name, cleaner_version=CLEANER_VERSION)
        (args.out_dir / "external_metrics.json").write_text(json.dumps(ext_m, indent=2), encoding="utf-8")

        ext_maj_pred = np.full(len(ext_df), maj_label, dtype=int)
        ext_maj_m = metrics_from(ext_y, ext_maj_pred, pos=0)
        ext_maj_m.update(model="majority-class-reference", majority_class=maj_label)
        (args.out_dir / "external_metrics_majority.json").write_text(json.dumps(ext_maj_m, indent=2), encoding="utf-8")

        if "is_taglish" in ext_df.columns:
            tm = ext_df["is_taglish"].astype(bool).values
            tag_m = metrics_from(ext_y[tm], ext_pred[tm], pos=0)
            tag_m.update(model="baseline-tfidf-v2", cohort="external_taglish_245", selected_variant=best_name, cleaner_version=CLEANER_VERSION)
            (args.out_dir / "external_metrics_taglish245.json").write_text(json.dumps(tag_m, indent=2), encoding="utf-8")
            nontag_m = metrics_from(ext_y[~tm], ext_pred[~tm], pos=0)
            nontag_m.update(model="baseline-tfidf-v2", cohort="external_non_taglish_55", selected_variant=best_name, cleaner_version=CLEANER_VERSION)
            (args.out_dir / "external_metrics_nontaglish55.json").write_text(json.dumps(nontag_m, indent=2), encoding="utf-8")
            tag_maj_m = metrics_from(ext_y[tm], ext_maj_pred[tm], pos=0)
            tag_maj_m.update(model="majority-class-reference", cohort="external_taglish_245", majority_class=maj_label)
            (args.out_dir / "external_metrics_majority_taglish245.json").write_text(json.dumps(tag_maj_m, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "id": ext_df[id_col],
                "y_true": ext_y,
                "y_pred": ext_pred,
                "prob_not_credible": ext_prob[:, 0],
                "prob_credible": ext_prob[:, 1],
            }
        ).to_csv(args.out_dir / "external_predictions.csv", index=False)

    summary = {
        "selected_variant": best_name,
        "val_macro_f1": {k: round(v["macro_f1"], 4) for k, v in val_results.items()},
        "test_selected": {k: round(v, 4) for k, v in te_metrics.items() if isinstance(v, float)},
        "test_majority": {k: round(v, 4) for k, v in maj_metrics.items() if isinstance(v, float)},
        "test_fulltext": {k: round(v, 4) for k, v in full_metrics.items() if isinstance(v, float)},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
