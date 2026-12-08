"""Revision v2 audit tests: label convention (0=not credible, 1=credible), cleaner, and frozen splits."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
APP_SITE = ROOT.parent / "tsektxt-app" / ".venv" / "Lib" / "site-packages"
if APP_SITE.exists() and str(APP_SITE) not in sys.path:
    sys.path.append(str(APP_SITE))

from analyze_v2_results import _jaccard  # noqa: E402
from calibrate import calibrate_p_credible, report as cal_report, softmax_T  # noqa: E402
from entity_mentions import ENTITY_DISCLAIMER, extract_mentions, tag_phrase_entity_types  # noqa: E402
from eval_metrics import credible_first_to_not_credible_first, metrics_from  # noqa: E402
from interpret_phrases import group_phrase_spans, map_words_with_offsets  # noqa: E402
from text_cleaner import CLEANER_VERSION, clean_text, clean_text_with_audit  # noqa: E402

FROZEN_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"


def test_asymmetric_label_fixture_and_matrix_conversion():
    """Hand-computed 10-row asymmetric fixture verifying 0=not_credible, 1=credible across all boundaries."""
    # 6 not_credible (0), 4 credible (1); 4 TP, 2 FN, 1 FP, 3 TN
    y_true = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]

    m = metrics_from(y_true, y_pred, pos=0)
    assert m["positive_label"] == 0
    assert m["n"] == 10
    assert m["accuracy"] == pytest.approx(0.70)
    assert m["support_not_credible"] == 6
    assert m["support_credible"] == 4

    # Not credible (label 0): TP=4, FP=1, FN=2 -> P=4/5=0.80, R=4/6, F1=8/11
    assert m["precision_not_credible"] == pytest.approx(0.80)
    assert m["recall_not_credible"] == pytest.approx(4 / 6)
    assert m["f1_not_credible"] == pytest.approx(8 / 11)

    # Credible (label 1): TP_1=3, FP_1=2, FN_1=1 -> P=3/5=0.60, R=3/4=0.75, F1=2/3
    assert m["precision_credible"] == pytest.approx(0.60)
    assert m["recall_credible"] == pytest.approx(0.75)
    assert m["f1_credible"] == pytest.approx(2 / 3)

    # Macro & weighted F1
    expected_macro = ((8 / 11) + (2 / 3)) / 2
    expected_weighted = (6 * (8 / 11) + 4 * (2 / 3)) / 10
    assert m["macro_f1"] == pytest.approx(expected_macro)
    assert m["weighted_f1"] == pytest.approx(expected_weighted)

    # Credible-first matrix [[TN, FP], [FN, TP]] vs not-credible-first display [[TP, FN], [FP, TN]]
    assert m["confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible"] == [[3, 1], [2, 4]]
    assert m["confusion_matrix_[[tp,fn],[fp,tn]]_not_credible_first"] == [[4, 2], [1, 3]]
    assert credible_first_to_not_credible_first([[3, 1], [2, 4]]) == [[4, 2], [1, 3]]


def test_score_vectors_calibration_and_ig_target_sign():
    """Verify class-0 / class-1 logit score vectors and target margin sign."""
    # Column 0 = not_credible, Column 1 = credible
    logits = np.array([[3.0, -1.0], [-1.0, 3.0], [2.0, 0.0], [0.0, 2.0]])
    y = np.array([0, 1, 0, 1])

    probs = softmax_T(logits, T=1.0)
    assert probs[0, 0] > 0.95 and probs[0].argmax() == 0  # not_credible
    assert probs[1, 1] > 0.95 and probs[1].argmax() == 1  # credible

    # Temperature scaling preserves argmax and matches scalar calibrate_p_credible
    probs_t2 = softmax_T(logits, T=2.0)
    assert list(probs_t2.argmax(1)) == [0, 1, 0, 1]
    assert probs_t2[0, 1] == pytest.approx(calibrate_p_credible(probs[0, 1], T=2.0), abs=1e-6)

    rep, pred = cal_report(logits, y, T=1.0)
    assert list(pred) == [0, 1, 0, 1]
    assert rep["accuracy"] == pytest.approx(1.0)

    # IG target margin: logit[not_credible] - logit[credible] > 0 favors class 0 (not_credible)
    assert (logits[0, 0] - logits[0, 1]) > 0
    assert (logits[1, 0] - logits[1, 1]) < 0


def test_text_cleaner_rules_and_idempotence():
    """Verify cleaner preserves masking/quotes/negation/URLs while stripping HTML/controls/Markdown."""
    assert CLEANER_VERSION.startswith("v2.")
    assert clean_text("") == ""
    assert clean_text("   \n\t ") == ""
    assert clean_text("?!...") == "?!..."

    # Diagnostic 11-word style Markdown bold
    cleaned_diag, log = clean_text_with_audit("**Ang** sabi niya ay hindi ito kumpirmado.")
    assert cleaned_diag == "Ang sabi niya ay hindi ito kumpirmado."
    assert any(c.rule == "markdown_bold" for c in log)

    # Preserve profanity/digit masking, quotes, URLs, hashtags, and negation
    sample = 'Pu**ng i** sabi niya "hindi ito totoo" #Check https://example.com/a P** million 19**'
    assert clean_text(sample) == sample

    # OOXML escape + control + soft hyphen + HTML + PUA + U+FFFD
    dirty = '<p>Hello_x009d_World_x000D__x000A_next\u00ad! \uf020i lo\uf059ve you\ufffd</p> <a href="https://x.com">#Tag</a>'
    out = clean_text(dirty)
    assert out == "Hello World next! i love you #Tag"
    assert clean_text(out) == out  # idempotent

    # Long text idempotence
    long_txt = ("Hindi ito totoo ayon sa ulat. " * 250).strip()
    assert clean_text(long_txt) == long_txt


def test_frozen_corpus_and_leakage_free_splits():
    """Verify the frozen primary corpus and 70/15/15 grouped splits."""
    assert (FROZEN_DIR / "freeze_report.json").exists()
    rep = json.loads((FROZEN_DIR / "freeze_report.json").read_text(encoding="utf-8"))

    cleaned = pd.read_csv(FROZEN_DIR / "cleaned.csv")
    train = pd.read_csv(FROZEN_DIR / "train.csv")
    val = pd.read_csv(FROZEN_DIR / "val.csv")
    test = pd.read_csv(FROZEN_DIR / "test.csv")
    excl = pd.read_csv(FROZEN_DIR / "excluded_rows.csv")

    assert len(cleaned) == rep["rows_frozen"] == 25339
    assert len(excl) == rep["rows_excluded"] == 59
    assert len(cleaned) + len(excl) == 25398
    assert len(train) + len(val) + len(test) == len(cleaned)

    # Opposite-label pair excluded
    assert {22734, 23069} <= set(excl["worksheet_row"])
    assert not ({22734, 23069} & set(cleaned["id"]))

    # Zero ID or split_group_id leakage
    assert not (set(train["id"]) & set(val["id"]))
    assert not (set(train["id"]) & set(test["id"]))
    assert not (set(val["id"]) & set(test["id"]))
    assert not (set(train["split_group_id"]) & set(val["split_group_id"]))
    assert not (set(train["split_group_id"]) & set(test["split_group_id"]))
    assert not (set(val["split_group_id"]) & set(test["split_group_id"]))

    # Zero exact text duplicates, min_words >= 10, labels in {0, 1}
    assert cleaned["text_sha256"].is_unique
    assert (cleaned["word_count"] >= 10).all()
    assert set(cleaned["label"].unique()) == {0, 1}
    # Verify spot idempotence of clean_text on frozen rows
    for t in cleaned["text"].head(50):
        assert clean_text(t) == t


def test_phrase_grouping_and_function_word_quarantine():
    """Verify phrase spans preserve negation/attribution and quarantine standalone function words."""
    text = "Ang sabi ng COMELEC ay hindi totoong may dayaan."
    # Tokenize by whitespace spans to simulate subword offsets
    import re
    spans = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
    offsets = [[s, e] for s, e, _ in spans]
    # Give high attribution to 'Ang' (function) vs 'hindi' 'totoong' (negation+predicate)
    attrs = [0.05, 0.25, 0.02, -0.35, 0.01, 0.40, 0.30, 0.02, 0.20]
    word_items, max_read = map_words_with_offsets(text, offsets, attrs)
    assert max_read == len(text)
    grouped = group_phrase_spans(word_items, text)

    phrases_text = [p["phrase"] for p in grouped["phrases"]]
    diag_words = [w["word"] for w in grouped["diagnostic_isolated_function_words"]]

    assert "Ang" in diag_words
    assert any("hindi totoong" in p for p in phrases_text)
    assert any("sabi ng COMELEC" in p for p in phrases_text)
    assert not grouped["mainly_sensitive_to_wording_or_formatting"]

    # When isolated function words dominate (>50% of |attr|), flag wording/formatting sensitivity
    attrs_fn = [0.90, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    wi2, _ = map_words_with_offsets(text, offsets, attrs_fn)
    g2 = group_phrase_spans(wi2, text)
    assert g2["excluded_attribution_share"] > 0.50
    assert g2["mainly_sensitive_to_wording_or_formatting"]
    assert _jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)

    # Colloquial Taglish function words ("yung") are also quarantined into diagnostics
    colloq = "Yung balita ay hindi kumpirmado."
    cspans = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", colloq)]
    cwi, _ = map_words_with_offsets(colloq, [[s, e] for s, e, _ in cspans], [0.45, 0.05, 0.02, 0.30, 0.25])
    cg = group_phrase_spans(cwi, colloq)
    assert "Yung" in [w["word"] for w in cg["diagnostic_isolated_function_words"]]


def test_boilerplate_ablation_splits_and_supplementary_cohort():
    """Verify boilerplate ablation splits preserve exact IDs/labels and supplementary cohort counts."""
    bp_dir = ROOT / "data" / "processed" / "revision_v2_2026-12-07_no_boilerplate"
    for sp in ("train", "val", "test"):
        orig = pd.read_csv(FROZEN_DIR / f"{sp}.csv")
        bp = pd.read_csv(bp_dir / f"{sp}.csv")
        assert list(orig["id"]) == list(bp["id"])
        assert list(orig["label"]) == list(bp["label"])
        assert (bp["word_count"] >= 10).all()
    ext = pd.read_csv(ROOT / "data" / "external" / "revision_v2_2026-12-07" / "taglish_test_v2.csv")
    assert len(ext) == 300
    assert int(ext["is_taglish"].sum()) == 245
    assert "raw_text" in ext.columns


def test_entity_mentions_extractor_and_phrase_tagging():
    """Verify descriptive entity/outlet/citation extraction without credibility scoring."""
    sample = "Ayon sa COMELEC at Inquirer, sinabi ni Pres. Rodrigo Duterte sa Republic Act 10963 #Halalan2022 https://comelec.gov.ph"
    m = extract_mentions(sample)
    assert m["disclaimer"] == ENTITY_DISCLAIMER
    cats = m["categories"]
    assert "COMELEC" in cats.get("institution", [])
    assert "Inquirer" in cats.get("outlet_or_platform", [])
    assert any("Rodrigo Duterte" in p for p in cats.get("person", []))
    assert any("Republic Act 10963" in c for c in cats.get("law_or_citation", []))
    assert "#Halalan2022" in cats.get("hashtag_or_handle", [])
    assert "https://comelec.gov.ph" in cats.get("url", [])

    idx = sample.index("COMELEC")
    tagged = tag_phrase_entity_types({"char_start": idx, "char_end": idx + 7}, m)
    assert "institution" in tagged


def test_train_v2_weighted_trainer_forwarding():
    """Guard against WeightedTrainer.__init__ forwarding class_weights to Trainer(**kwargs)."""
    import ast

    src = (ROOT / "src" / "train_v2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    wt = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WeightedTrainer")
    init_fn = next(n for n in wt.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    super_calls = [
        node for node in ast.walk(init_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "__init__"
    ]
    assert super_calls, "WeightedTrainer.__init__ must call super().__init__"
    kw_names = [kw.arg for kw in super_calls[0].keywords]
    assert None in kw_names, "WeightedTrainer.__init__ must forward **kwargs to super().__init__"
    assert "class_weights" not in kw_names, "WeightedTrainer.__init__ must not pass class_weights to super().__init__"


def test_external_calibration_and_app_research_json_parity():
    """Verify external Taglish calibration report and tsektxt-app defense_results.json stay synchronized."""
    res_dir = ROOT / "results" / "revision_v2_2026-12-07"
    ext_cal = json.loads((res_dir / "external_calibration_report.json").read_text(encoding="utf-8"))
    tag_cal = ext_cal["cohorts"]["taglish_245"]
    assert set(tag_cal.keys()) == {"roberta-tagalog", "mbert", "xlmr"}
    for m, rec in tag_cal.items():
        assert rec["before"]["n"] == 245 and rec["after"]["n"] == 245
        assert rec["after"]["errors_conf_at_least_0.99"] == 0

    app_json = ROOT.parent / "tsektxt-app" / "frontend" / "data" / "defense_results.json"
    if app_json.exists():
        dr = json.loads(app_json.read_text(encoding="utf-8"))
        assert dr["cohort"] == {"n": 245, "credible": 70, "not_credible": 175}
        assert len(dr["phrase_ig_v2"]) == 3
        assert len(dr["v3_probe"]) == 9
        for row in dr["phrase_ig_v2"]:
            m = row["model"]
            assert row["taglish_ece_after"] == pytest.approx(tag_cal[m]["after"]["ece_15_bins"], abs=1e-4)
            assert row["taglish_errors_ge90_after"] == tag_cal[m]["after"]["errors_conf_at_least_0.90"]



