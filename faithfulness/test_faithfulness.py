"""Tests for faithfulness package using an in-memory stub model (no network, no real data)."""
from __future__ import annotations

from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import re
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "name_audit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from faithfulness.categories import categorize_ig_words, is_mention_or_url  # noqa: E402
from faithfulness.metrics import (  # noqa: E402
    build_perturbed_text,
    k_for_pct,
    load_posts,
    rank_words_toward_predicted,
    sample_random_indices,
    top_words_not_credible,
)


# ---------------------------------------------------------------------------
# Unit tests: top-k selection, sign flip, random baseline size, categories
# ---------------------------------------------------------------------------
def test_sign_flip_and_top_k_selection():
    words = [
        {"word": "fake", "norm": "fake", "attr": 0.80},
        {"word": "daw", "norm": "daw", "attr": 0.30},
        {"word": "opisyal", "norm": "opisyal", "attr": -0.90},
        {"word": "ulat", "norm": "ulat", "attr": -0.40},
        {"word": "ng", "norm": "ng", "attr": 0.05},
    ]
    # Predicted not_credible (0): rank highest positive attr first.
    ranked_nc = rank_words_toward_predicted(words, pred_label=0)
    assert ranked_nc[:2] == [0, 1]
    # Predicted credible (1): flip sign -> most negative attr first.
    ranked_cr = rank_words_toward_predicted(words, pred_label=1)
    assert ranked_cr[:2] == [2, 3]

    # k_for_pct: 10%, 20%, 30% on 5 words -> max(1, round(pct*5)) = 1, 1, 2
    assert k_for_pct(5, 0.10) == 1
    assert k_for_pct(5, 0.20) == 1
    assert k_for_pct(5, 0.30) == 2
    assert k_for_pct(10, 0.20) == 2
    assert k_for_pct(1, 0.10) == 1
    assert k_for_pct(0, 0.10) == 0

    k = k_for_pct(len(words), 0.30)
    comp_text = build_perturbed_text(words, ranked_nc[:k], "comprehensiveness")
    suff_text = build_perturbed_text(words, ranked_nc[:k], "sufficiency")
    assert comp_text == "opisyal ulat ng"
    assert suff_text == "fake daw"


def test_random_baseline_size_and_determinism():
    seen_sets = []
    for rep in range(5):
        idx = sample_random_indices(n_words=20, k=4, seed=42, post_id="p_1", repeat=rep)
        assert len(idx) == 4
        assert len(set(idx)) == 4
        assert all(0 <= i < 20 for i in idx)
        assert idx == sorted(idx)
        seen_sets.append(tuple(idx))

    # Deterministic on repeat call
    assert seen_sets[0] == tuple(sample_random_indices(20, 4, 42, "p_1", 0))
    # Distinct across repeats
    assert len(set(seen_sets)) > 1
    # Boundary: k >= n_words
    assert sample_random_indices(3, 5, 42, "p_1", 0) == [0, 1, 2]
    assert sample_random_indices(0, 1, 42, "p_1", 0) == []


def test_categories_and_drop_mentions_urls():
    text = "@user1 https://t.co/xyz Marcos Rappler boto daw fake 2022 URGENT!! ang the randomword"
    words = [
        {"word": w, "norm": re.sub(r"^\W+|\W+$", "", w.lower()) or w.lower(), "attr": 0.2}
        for w in text.split()
    ]
    cats = categorize_ig_words(text, words)
    assert cats == [
        "links_tags",
        "links_tags",
        "candidate_names",
        "news_outlets",
        "election_terms",
        "hearsay_attribution",
        "accusation_verdict",
        "numbers_dates",
        "emphasis",
        "tagalog_function",
        "english_function",
        "other",
    ]
    assert is_mention_or_url("@user1")
    assert is_mention_or_url("https://t.co/xyz,")
    assert not is_mention_or_url("fake")

    recs = [
        {
            "words": [
                {"word": "@spammer", "norm": "spammer", "attr": 5.0},
                {"word": "https://bad.site/a", "norm": "https://bad.site/a", "attr": 4.0},
                {"word": "fake", "norm": "fake", "attr": 2.0},
                {"word": "totoo", "norm": "totoo", "attr": -1.0},
            ]
        }
        for _ in range(5)
    ]
    tw = top_words_not_credible(recs, top_k=20, min_df=5)
    returned_words = [x["word"] for x in tw["toward_not_credible"]]
    assert returned_words == ["fake"]
    assert tw["dropped_mention_or_url_occurrences"] == 10


def test_load_posts_removals_ordering_and_no_label_columns(tmp_path: Path):
    batch_csv = tmp_path / "batch.csv"
    removals_csv = tmp_path / "text_removals.csv"

    pd.DataFrame(
        [
            {"order": 1, "core": 0, "post_id": "rest_1", "text": "Non core post", "factcheck_verdict_hint": "SECRET_HINT", "label": 0},
            {"order": 2, "core": 1, "post_id": "core_2", "text": "Core two FACT CHECK: false", "factcheck_verdict_hint": "SECRET_HINT", "label": 1},
            {"order": 1, "core": 1, "post_id": "core_1", "text": "Core one clean text", "factcheck_verdict_hint": "SECRET_HINT", "label": 0},
        ]
    ).to_csv(batch_csv, index=False)

    pd.DataFrame(
        [{"order": 2, "post_id": "core_2", "remove_text": "FACT CHECK: false", "reason": "fc"}]
    ).to_csv(removals_csv, index=False)

    df, stats = load_posts(batch_csv, removals_csv)
    assert list(df.columns) == ["order", "core", "post_id", "text"]
    assert df["post_id"].tolist() == ["core_1", "core_2", "rest_1"]
    assert df.loc[df["post_id"] == "core_2", "text"].iloc[0] == "Core two"
    assert stats == {
        "removals_in_file": 1,
        "passages_removed": 1,
        "posts_modified": 1,
        "unmatched_removals": 0,
    }


# ---------------------------------------------------------------------------
# Stub-model end-to-end tests
# ---------------------------------------------------------------------------
def _install_stub_ml():
    """Install in-memory torch + interpret stubs so tests run without GPU/real weights."""
    saved = {k: sys.modules[k] for k in ("torch", "interpret") if k in sys.modules}

    class _Tensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=float)

        def to(self, _dev):
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def argmax(self, axis=-1):
            return _Tensor(np.argmax(self.arr, axis=axis))

        def tolist(self):
            return self.arr.tolist()

        def __getitem__(self, item):
            return _Tensor(self.arr[item])

    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_stub.no_grad = lambda: nullcontext()
    torch_stub.softmax = lambda logits, dim=-1: _Tensor(
        np.exp(logits.arr - logits.arr.max(axis=dim, keepdims=True))
        / np.exp(logits.arr - logits.arr.max(axis=dim, keepdims=True)).sum(axis=dim, keepdims=True)
    )

    class _Batch(dict):
        def to(self, _dev):
            return self

    class _StubTok:
        def __call__(
            self,
            texts,
            truncation=True,
            max_length=128,
            padding=False,
            return_offsets_mapping=False,
            return_tensors=None,
        ):
            if isinstance(texts, str):
                words = list(re.finditer(r"\S+", texts))[:max_length]
                return _Batch({"offset_mapping": [(m.start(), m.end()) for m in words]})
            return _Batch({"texts": texts})

    WORD_WEIGHTS = {
        "fake": 2.2,
        "scam": 1.9,
        "daw": 0.9,
        "marcos": 1.2,
        "duterte": 1.1,
        "opisyal": -2.1,
        "rappler": -1.4,
        "robredo": -1.0,
        "totoo": -1.3,
        "kandidato": -0.3,
    }

    def _score_text_logit(text: str) -> float:
        # Positive logit diff = pushes toward not_credible (0); negative = toward credible (1)
        total = 0.0
        for tok_w in text.split():
            norm = re.sub(r"^\W+|\W+$", "", tok_w.lower()) or tok_w.lower()
            total += WORD_WEIGHTS.get(norm, 0.0)
        return total

    class _StubModel:
        config = types.SimpleNamespace(id2label={0: "not_credible", 1: "credible"})

        def __call__(self, texts=None, **_kw):
            logits = []
            for t in texts:
                s = _score_text_logit(t)
                logits.append([0.5 * s, -0.5 * s])
            return types.SimpleNamespace(logits=_Tensor(logits))

    explain_calls = {"count": 0}
    sampled_sizes = []

    interp_stub = types.ModuleType("interpret")
    interp_stub.NAMES = ["roberta-tagalog", "mbert", "xlmr"]
    interp_stub.MAXLEN = 128
    interp_stub.DEFAULT_STEPS = 100
    interp_stub.MAX_STEPS = 800
    interp_stub.TOL = 0.05
    interp_stub.DEV = "cpu"
    interp_stub.NOTES = ["Stub note."]
    interp_stub.load = lambda name, overrides=None: (_StubTok(), _StubModel(), f"stub://{name}")
    interp_stub.label_index = lambda _m: (0, 1)

    def _stub_explain(_tok, _model, text, n_steps=100, internal_batch_size=16, tol=0.05, max_steps=800):
        explain_calls["count"] += 1
        words = []
        for m in re.finditer(r"\S+", text):
            w = m.group(0)
            norm = re.sub(r"^\W+|\W+$", "", w.lower()) or w.lower()
            attr = WORD_WEIGHTS.get(norm, 0.02)
            words.append({"word": w, "norm": norm, "attr": float(attr)})
        fx = sum(x["attr"] for x in words)
        p_nc = float(1.0 / (1.0 + np.exp(-fx)))
        p_cr = float(1.0 - p_nc)
        # Mark one deterministic case unconverged if "unconverged_trigger" appears
        rel_err = 0.08 if "unconverged_trigger" in text else 0.01
        return {
            "pred_label": 0 if fx > 0 else 1,
            "pred_name": "not_credible" if fx > 0 else "credible",
            "prob_not_credible": p_nc,
            "prob_credible": p_cr,
            "words": words,
            "completeness": {
                "sum_attributions": fx,
                "f_input": fx,
                "f_baseline": 0.0,
                "logit_diff": fx,
                "abs_error": abs(fx) * rel_err,
                "rel_error": rel_err,
                "n_steps": n_steps,
                "n_steps_start": n_steps,
                "tolerance": tol,
                "converged": rel_err <= tol,
            },
        }

    def _stub_comp_summary(recs, tol=0.05):
        errs = sorted(r["completeness"]["rel_error"] for r in recs)
        return {
            "n": len(errs),
            "rel_error_mean": sum(errs) / len(errs) if errs else 0.0,
            "rel_error_median": errs[len(errs) // 2] if errs else 0.0,
            "rel_error_max": errs[-1] if errs else 0.0,
            f"share_within_{tol}": sum(e <= tol for e in errs) / len(errs) if errs else 0.0,
            "tolerance": tol,
        }

    interp_stub.explain = _stub_explain
    interp_stub.completeness_summary = _stub_comp_summary

    sys.modules["torch"] = torch_stub
    sys.modules["interpret"] = interp_stub
    sys.modules.pop("faithfulness.run_faithfulness", None)
    mod = importlib.import_module("faithfulness.run_faithfulness")
    return mod, saved, explain_calls, sampled_sizes


def test_end_to_end_stub_outputs_no_per_post_data_and_resume():
    run_faithfulness, saved, explain_calls, _ = _install_stub_ml()
    try:
        rows = []
        # 6 core posts (3 predicted not_credible, 3 predicted credible) + 2 non-core posts
        for i in range(3):
            rows.append(
                {
                    "order": i + 1,
                    "core": 1,
                    "post_id": f"PID_CORE_NC_{i}",
                    "text": f"UNIQUESENTENCE_NC_{i} @user{i} https://example.com/{i} Marcos fake scam daw sa balita ngayon.",
                    "factcheck_verdict_hint": "FORBIDDEN_HINT_TOKEN",
                }
            )
        for i in range(3):
            rows.append(
                {
                    "order": i + 4,
                    "core": 1,
                    "post_id": f"PID_CORE_CR_{i}",
                    "text": f"UNIQUESENTENCE_CR_{i} Robredo opisyal Rappler totoo ulat ng ahensya 2022.",
                    "factcheck_verdict_hint": "FORBIDDEN_HINT_TOKEN",
                }
            )
        rows.append(
            {
                "order": 7,
                "core": 0,
                "post_id": "PID_REST_0",
                "text": "UNIQUESENTENCE_REST_0 Duterte fake news daw sa halalan.",
                "factcheck_verdict_hint": "FORBIDDEN_HINT_TOKEN",
            }
        )
        rows.append(
            {
                "order": 8,
                "core": 0,
                "post_id": "PID_REST_1",
                "text": "UNIQUESENTENCE_REST_1 opisyal Rappler totoo ang balita.",
                "factcheck_verdict_hint": "FORBIDDEN_HINT_TOKEN",
            }
        )

        # Spy on sample_random_indices to verify random baseline size matches k_for_pct
        orig_sample = run_faithfulness.sample_random_indices
        recorded_random_sizes = []

        def _spy_sample(n_words, k, seed, post_id, repeat):
            res = orig_sample(n_words, k, seed, post_id, repeat)
            recorded_random_sizes.append((n_words, k, len(res)))
            return res

        run_faithfulness.sample_random_indices = _spy_sample

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "batch.csv"
            out_dir = tmp_path / "out"
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            # 1. Run core only first
            argv_core = [
                "--csv", str(csv_path),
                "--out-dir", str(out_dir),
                "--models", "roberta-tagalog", "mbert",
                "--scope", "core",
                "--n-bootstrap", "30",
                "--random-repeats", "5",
                "--min-df", "3",
                "--seed", "42",
            ]
            payload_core = run_faithfulness.main(argv_core)
            assert payload_core["meta"]["scope"] == "core"
            assert payload_core["meta"]["dataset_stats"]["n_evaluated_posts"] == 6
            assert explain_calls["count"] == 12  # 6 core posts * 2 models

            # Random baseline size always equals k
            assert recorded_random_sizes
            assert all(k == got_len for _, k, got_len in recorded_random_sizes)

            # Faithfulness: removing top IG words drops probability more than random
            rt = payload_core["models"]["roberta-tagalog"]
            assert rt["completeness"]["unconverged_count"] == 0
            comp_nc_20 = rt["faithfulness"]["pred_not_credible"]["by_k"]["20%"]["comprehensiveness"]
            assert comp_nc_20["top"]["drop"]["mean"] > comp_nc_20["random"]["drop"]["mean"]
            comp_cr_20 = rt["faithfulness"]["pred_credible"]["by_k"]["20%"]["comprehensiveness"]
            assert comp_cr_20["top"]["drop"]["mean"] > comp_cr_20["random"]["drop"]["mean"]

            # @mentions and URLs dropped from top words
            top_nc_words = [w["word"] for w in rt["top_words_not_credible"]["toward_not_credible"]]
            assert all(not w.startswith("@") and "http" not in w for w in top_nc_words)
            assert rt["top_words_not_credible"]["dropped_mention_or_url_occurrences"] > 0

            # Name swap: small n marked too_small=True
            assert rt["name_swap"]["n_matched_in_truncated"] == 6
            assert rt["name_swap"]["per_candidate"]["marcos"]["n"] == 3
            assert rt["name_swap"]["per_candidate"]["marcos"]["too_small"] is True

            # Output files exist and contain NO per-post text, IDs, or hint columns
            json_text = (out_dir / "faithfulness.json").read_text(encoding="utf-8")
            md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
            for forbidden in (
                "PID_CORE_NC_0",
                "PID_CORE_CR_0",
                "UNIQUESENTENCE_NC_0",
                "UNIQUESENTENCE_CR_0",
                "FORBIDDEN_HINT_TOKEN",
            ):
                assert forbidden not in json_text
                assert forbidden not in md_text
            for fig_name in (
                "fig_faithfulness_drops.png",
                "fig_faithfulness_drops.pdf",
                "fig_category_enrichment.png",
                "fig_category_enrichment.pdf",
            ):
                assert (out_dir / fig_name).exists()

            # 2. Resume with --scope all: should NOT re-run explain on the 6 core posts!
            calls_before_all = explain_calls["count"]
            payload_all = run_faithfulness.main(
                [
                    "--csv", str(csv_path),
                    "--out-dir", str(out_dir),
                    "--models", "roberta-tagalog", "mbert",
                    "--scope", "all",
                    "--n-bootstrap", "30",
                    "--random-repeats", "5",
                    "--min-df", "3",
                    "--seed", "42",
                ]
            )
            assert payload_all["meta"]["scope"] == "all"
            assert payload_all["meta"]["dataset_stats"]["n_evaluated_posts"] == 8
            # Only the 2 rest posts * 2 models = 4 new explain calls
            assert explain_calls["count"] - calls_before_all == 4
    finally:
        for k in ("torch", "interpret"):
            if k in saved:
                sys.modules[k] = saved[k]
            else:
                sys.modules.pop(k, None)
        sys.modules.pop("faithfulness.run_faithfulness", None)
