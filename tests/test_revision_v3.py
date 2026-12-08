"""Revision v3 unit tests: counterfactual negation, entity-swap invariance, cropping, losses, and val threshold checks."""
from __future__ import annotations

import json
import random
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

from v3_augment import (  # noqa: E402
    HELD_OUT_DIAGNOSTIC_SUBSTRINGS,
    build_negation_pairs,
    crop_short_window,
    strip_dateline,
    swap_political_entity,
)

FROZEN_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DIAG_NEG_TEXTS = {
    "kumpirmado ng ahensya na totoo ang impormasyon.",
    "hindi kumpirmado ng ahensya na totoo ang impormasyon.",
    "totoo ang kumakalat na balita tungkol sa ayuda.",
    "hindi totoo ang kumakalat na balita tungkol sa ayuda.",
    "official records confirmed the disbursement report today.",
    "official records have not confirmed the disbursement report today.",
}


def test_v3_negation_pairs_disjoint_from_heldout_and_test():
    """Counterfactual negation pairs must never leak diagnostics_v2 or taglish_test_v2 sentences."""
    tr = pd.read_csv(FROZEN_DIR / "train.csv").head(500)
    pairs = build_negation_pairs(tr, seed=42, max_mined=50, max_structured=100)
    assert len(pairs) >= 100

    diag_texts = DIAG_NEG_TEXTS
    ext_df = pd.read_csv(ROOT / "data" / "external" / "revision_v2_2026-12-07" / "taglish_test_v2.csv")
    ext_texts = {str(t).strip().lower() for t in ext_df["text"]}

    for p in pairs:
        assert p.affirmative != p.negated
        assert p.affirmative.lower() not in diag_texts
        assert p.negated.lower() not in diag_texts
        assert p.affirmative.lower() not in ext_texts
        assert p.negated.lower() not in ext_texts
        for sub in HELD_OUT_DIAGNOSTIC_SUBSTRINGS:
            assert sub not in p.affirmative.lower()
            assert sub not in p.negated.lower()


def test_v3_entity_swap_and_short_window_cropping():
    """Entity swaps must change the text without self-collision; short crops must respect word bounds."""
    rng = random.Random(42)
    sample = "Ayon sa ulat, dumalo si Rodrigo Duterte at binanggit ni Duterte ang proyekto."
    swapped = swap_political_entity(sample, rng)
    assert swapped is not None
    assert "Duterte" not in swapped
    assert swapped != sample

    no_ent = "Naglabas ng opisyal na abiso ang PAGASA tungkol sa bagyo ngayong umaga."
    assert swap_political_entity(no_ent, rng) is None

    dateline_doc = (
        "MANILA, Philippines (AP) -- Naglabas ng bagong panuntunan ang kagawaran ngayong linggo. "
        + " ".join(["Ito ay bahagi ng opisyal na programa ng ahensya para sa publiko."] * 15)
    )
    stripped = strip_dateline(dateline_doc)
    assert not stripped.startswith("MANILA, Philippines")
    cropped = crop_short_window(dateline_doc, rng, min_words=30, max_words=90)
    wc = len(cropped.split())
    assert 10 <= wc <= 90


def test_v3_class_weights_and_auxiliary_losses_backward():
    """Verify class-weight modes and finite gradients for entity-swap and negation losses on a tiny model."""
    try:
        import torch
        from transformers import BertConfig, BertForSequenceClassification
        from train_v3 import _aux_entity_loss, _aux_negation_loss, compute_class_weights
    except (ImportError, OSError) as exc:
        pytest.skip(f"torch/transformers unavailable in this Python runtime: {exc}")

    labels = pd.Series([0, 0, 1, 1, 1, 1])
    assert compute_class_weights(labels, "none") is None
    w_bal = compute_class_weights(labels, "balanced")
    w_sqrt = compute_class_weights(labels, "sqrt")
    assert w_bal is not None and w_sqrt is not None
    assert float(w_bal[0] / w_bal[1]) == pytest.approx(2.0)
    assert float(w_sqrt[0] / w_sqrt[1]) == pytest.approx(2.0**0.5)

    class _DummyTok:
        def __call__(self, texts, truncation=True, max_length=32, padding=True, return_tensors="pt"):
            n = len(texts)
            ids = torch.randint(1, 50, (n, 8))
            mask = torch.ones((n, 8), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": mask}

    cfg = BertConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=2)
    model = BertForSequenceClassification(cfg)
    tok = _DummyTok()

    loss_ent = _aux_entity_loss(model, tok, ["a", "b"], ["c", "d"], max_length=16, dev="cpu")
    loss_neg = _aux_negation_loss(model, tok, ["a", "b"], ["c", "d"], ["e"], neg_margin=2.0, max_length=16, dev="cpu")
    total = loss_ent + loss_neg
    assert torch.isfinite(total)
    total.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_val_threshold_check_strictly_val_internal():
    """Verify val_threshold_check.json is strictly val/internal (never touches Taglish test)."""
    vt_path = ROOT / "results" / "revision_v2_2026-12-07" / "val_threshold_check.json"
    assert vt_path.exists()
    vt = json.loads(vt_path.read_text(encoding="utf-8"))
    assert set(vt["models"]) == {"roberta-tagalog", "mbert", "xlmr"}
    for m_info in vt["models"].values():
        assert "val" in m_info["strategies"]["default_0.50"]
        assert "taglish" not in json.dumps(m_info).lower()


def test_evaluate_v3_helpers():
    """Verify evaluate_v3 McNemar and diagnostics summary helpers."""
    try:
        from evaluate_v3 import _paired_v3_vs_v2_mcnemar, _summarize_diag_model
    except (ImportError, OSError) as exc:
        pytest.skip(f"evaluate_v3 requires torch in this runtime: {exc}")

    y = np.array([0, 0, 1, 1, 0, 1])
    v2p = {"roberta-tagalog": np.array([0, 1, 1, 0, 0, 1])}
    v3p = {"roberta-tagalog": np.array([0, 0, 1, 1, 0, 1])}
    res = _paired_v3_vs_v2_mcnemar(y, v2p, v3p, ["roberta-tagalog"])
    assert res[0]["v3_only_correct"] == 2
    assert res[0]["v2_only_correct"] == 0

    diag_sum = _summarize_diag_model({
        "negation_sensitivity": [{"case": "kumpirmado", "pred_affirmative": 1, "pred_negated": 0, "delta_p_not_cred": 0.7}],
        "political_name_sensitivity": [{"template_idx": 0, "max_prob_spread": 0.02, "any_label_flip": False}],
        "formatting_stability": [{"case": "bold_ang", "cleaned_max_prob_diff": 0.0}],
    })
    assert diag_sum["negation_exact_flips_1_to_0"] == 1
    assert diag_sum["political_name_max_spread"] == pytest.approx(0.02)
