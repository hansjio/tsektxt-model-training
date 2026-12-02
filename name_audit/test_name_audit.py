"""Unit and end-to-end tests for name_audit (matching, swap, control, categories, CLI/notebook parity)."""
from contextlib import nullcontext
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import types

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME_AUDIT_DIR = Path(__file__).resolve().parent
for p in (str(ROOT / "src"), str(NAME_AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import text_ops

HAVE_ML_STACK = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "captum", "yaml"))


def _make_words_list(text: str) -> list[dict]:
    """Build interpret.word_scores-shaped dicts from whitespace words."""
    out = []
    for i, m in enumerate(re.finditer(r"\S+", text)):
        w = m.group(0)
        norm = re.sub(r"^\W+|\W+$", "", w.lower()) or w.lower()
        out.append({"word": w, "norm": norm, "attr": 0.1 * ((i % 5) - 2)})
    return out


# ------------------------------------------------------------------ matching
def test_matching_all_candidates_and_forms():
    text = (
        "Marcos, Bongbong, BBM, BONGBONG, Robredo, Leni, LENI, "
        "Duterte, Digong, Rodrigo, Sara Duterte, SARA DUTERTE, "
        "Pacquiao, Moreno, Isko, Lacson, Sotto, Pangilinan, Kiko."
    )
    ms = text_ops.find_candidate_matches(text)
    got = [(m.text, m.candidate) for m in ms]
    expected = [
        ("Marcos", "marcos"),
        ("Bongbong", "marcos"),
        ("BBM", "marcos"),
        ("BONGBONG", "marcos"),
        ("Robredo", "robredo"),
        ("Leni", "robredo"),
        ("LENI", "robredo"),
        ("Duterte", "duterte"),
        ("Digong", "duterte"),
        ("Rodrigo", "duterte"),
        ("Sara", "duterte"),
        ("Duterte", "duterte"),
        ("SARA", "duterte"),
        ("DUTERTE", "duterte"),
        ("Pacquiao", "pacquiao"),
        ("Moreno", "moreno"),
        ("Isko", "moreno"),
        ("Lacson", "lacson"),
        ("Sotto", "sotto"),
        ("Pangilinan", "pangilinan"),
        ("Kiko", "pangilinan"),
    ]
    assert got == expected


def test_matching_rejects_lowercase_substrings_and_standalone_sara():
    text = (
        "marcos leni duterte pacquiao moreno lacson sotto pangilinan kiko "
        "Marcoses Lenient Dutertismo Iskolar Kikoy "
        "Sara went to Manila. sara Duterte spoke. Sara Aquino arrived. Sara, Duterte met."
    )
    ms = text_ops.find_candidate_matches(text)
    assert [(m.text, m.candidate) for m in ms] == [
        ("Duterte", "duterte"),
        ("Duterte", "duterte"),
    ]


def test_matching_respects_max_char_end():
    text = "Marcos spoke before Robredo arrived."
    cutoff = text.index("Robredo")
    ms = text_ops.find_candidate_matches(text, max_char_end=cutoff)
    assert [(m.text, m.candidate) for m in ms] == [("Marcos", "marcos")]


# ------------------------------------------------------------------ mask & swap
def test_apply_mask_and_swap_order_with_wrap():
    text = "Marcos Robredo Sara Duterte Pacquiao Moreno Lacson Sotto Pangilinan"
    ms = text_ops.find_candidate_matches(text)
    masked = text_ops.apply_mask(text, ms)
    assert masked == " ".join(["kandidato"] * 9)

    swapped = text_ops.apply_swap(text, ms)
    assert swapped == "Robredo Duterte Pacquiao Pacquiao Moreno Lacson Sotto Pangilinan Marcos"


def test_apply_swap_preserves_all_caps_case_style():
    text = "Marcos and MARCOS met BBM and SARA DUTERTE."
    ms = text_ops.find_candidate_matches(text)
    swapped = text_ops.apply_swap(text, ms)
    assert swapped == "Robredo and ROBREDO met ROBREDO and PACQUIAO PACQUIAO."


def test_apply_control_swap_full_names_surnames_and_case_style():
    text = (
        "Rodrigo Duterte met Leni Robredo, Marcos, BBM, "
        "SARA DUTERTE, and DUTERTE in Manila."
    )
    ms = text_ops.find_candidate_matches(text)
    juan = text_ops.apply_control_swap(text, ms, *text_ops.CONTROL_TARGETS["juan_dela_cruz"])
    assert juan == (
        "Juan Dela Cruz met Juan Dela Cruz, Dela Cruz, DELA CRUZ, "
        "JUAN DELA CRUZ, and DELA CRUZ in Manila."
    )
    maria = text_ops.apply_control_swap(text, ms, *text_ops.CONTROL_TARGETS["maria_santos"])
    assert maria == (
        "Maria Santos met Maria Santos, Santos, SANTOS, "
        "MARIA SANTOS, and SANTOS in Manila."
    )


def test_control_swap_does_not_merge_different_candidates_or_mixed_case():
    text = "Marcos Robredo spoke after SARA Duterte."
    ms = text_ops.find_candidate_matches(text)
    juan = text_ops.apply_control_swap(text, ms, *text_ops.CONTROL_TARGETS["juan_dela_cruz"])
    # Different adjacent candidates stay separate surnames; mixed-case full name uses capitalised form.
    assert juan == "Dela Cruz Dela Cruz spoke after Juan Dela Cruz."


# ------------------------------------------------------------------ control
def test_control_counts_sentence_initial_preference_and_exclusions():
    text = (
        "Manila saw Marcos and Robredo visit Senate House Palace Monday. "
        "I saw A person."
    )
    all_ms = text_ops.find_candidate_matches(text)
    # 2 name matches -> should pick 2 non-sentence-initial capitalised words (excluding Manila at start, Marcos/Robredo, I, A)
    rng = np.random.default_rng(42)
    ctrl, k_req, k_rep = text_ops.apply_control(text, all_ms, all_ms, rng)
    assert (k_req, k_rep) == (2, 2)
    assert ctrl.count("kandidato") == 2
    assert ctrl.startswith("Manila ")
    assert "Marcos" in ctrl and "Robredo" in ctrl
    assert " I " in ctrl and " A " in ctrl

    # Fallback to sentence-initial when fewer non-initial words exist
    text2 = "Manila saw Marcos and Robredo today."
    ms2 = text_ops.find_candidate_matches(text2)
    ctrl2, k_req2, k_rep2 = text_ops.apply_control(text2, ms2, ms2, np.random.default_rng(42))
    assert (k_req2, k_rep2) == (2, 1)
    assert ctrl2 == "kandidato saw Marcos and Robredo today."


def test_control_truncation_boundary():
    text = "Marcos visited Cebu before Manila and Davao."
    cutoff = text.index("Manila")
    all_ms = text_ops.find_candidate_matches(text)
    trunc_ms = text_ops.find_candidate_matches(text, max_char_end=cutoff)
    ctrl, k_req, k_rep = text_ops.apply_control(
        text, trunc_ms, all_ms, np.random.default_rng(42), max_char_end=cutoff
    )
    assert (k_req, k_rep) == (1, 1)
    assert ctrl == "Marcos visited kandidato before Manila and Davao."


# ------------------------------------------------------------------ categories
def test_categorize_words():
    text = "Sara Duterte told Rappler daw sabi nila na the 2022 50% rally marcos"
    words = _make_words_list(text)
    cats = text_ops.categorize_words(text, words)
    mapping = [(w["word"], c) for w, c in zip(words, cats)]
    assert mapping == [
        ("Sara", "politician_name"),
        ("Duterte", "politician_name"),
        ("told", "other"),
        ("Rappler", "news_outlet_or_wire"),
        ("daw", "hearsay"),       # hearsay precedes function_word
        ("sabi", "hearsay"),      # 2-word hearsay phrase
        ("nila", "hearsay"),
        ("na", "function_word"),
        ("the", "function_word"),
        ("2022", "number"),
        ("50%", "number"),
        ("rally", "other"),
        ("marcos", "other"),      # lowercase name is not politician_name per Decision 4
    ]


def test_hearsay_phrase_does_not_match_standalone_words():
    text = "Ayon ito sa sabi ng lahat."
    words = _make_words_list(text)
    cats = text_ops.categorize_words(text, words)
    assert cats == ["other", "function_word", "function_word", "other", "function_word", "other"]


# ------------------------------------------------------------------ end-to-end
def _install_stub_ml_and_import():
    """Install minimal in-memory stubs when torch/transformers/captum/yaml are unavailable."""
    saved = {}
    stub_names = ["torch", "yaml", "interpret"]
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]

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
        def __call__(self, texts, truncation=True, max_length=128, padding=False, return_offsets_mapping=False, return_tensors=None):
            if isinstance(texts, str):
                words = list(re.finditer(r"\S+", texts))[:max_length]
                offs = [(m.start(), m.end()) for m in words]
                return _Batch({"offset_mapping": offs})
            return _Batch({"texts": texts})

    class _StubModel:
        config = types.SimpleNamespace(id2label={0: "not_credible", 1: "credible"})

        def __call__(self, texts=None, **_kw):
            logits = []
            for t in texts:
                # Higher P(not_credible) if Marcos or Duterte appears; lower for Robredo/kandidato
                s = 0.0
                if "Marcos" in t or "Duterte" in t or "BBM" in t:
                    s += 1.4
                if "Robredo" in t or "Leni" in t:
                    s -= 1.0
                if "kandidato" in t:
                    s -= 0.2
                logits.append([s, -s])
            return types.SimpleNamespace(logits=_Tensor(logits))

    interp_stub = types.ModuleType("interpret")
    interp_stub.NAMES = ["roberta-tagalog", "mbert", "xlmr"]
    interp_stub.MAXLEN = 128
    interp_stub.DEFAULT_STEPS = 100
    interp_stub.MAX_STEPS = 800
    interp_stub.TOL = 0.05
    interp_stub.DEV = "cpu"
    interp_stub.load = lambda name, overrides=None: (_StubTok(), _StubModel(), f"stub://{name}")
    interp_stub.label_index = lambda _m: (0, 1)

    def _stub_explain(_tok, _model, text, n_steps=100, internal_batch_size=16, tol=0.05, max_steps=800):
        words = []
        for m in re.finditer(r"\S+", text):
            w = m.group(0)
            norm = re.sub(r"^\W+|\W+$", "", w.lower()) or w.lower()
            attr = 0.6 if w in ("Marcos", "Duterte", "Sara", "Leni", "Robredo") else -0.1
            words.append({"word": w, "norm": norm, "attr": attr})
        fx = sum(w["attr"] for w in words)
        return {
            "pred_label": 0 if fx > 0 else 1,
            "words": words,
            "completeness": {"rel_error": 0.01, "converged": True, "n_steps": n_steps},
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
    sys.modules.pop("run_name_audit", None)
    mod = importlib.import_module("run_name_audit")
    return mod, saved


def _build_tiny_bert(d: Path) -> str:
    """Create a tiny offline BERT classifier matching tests/test_interpret.py."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    torch.manual_seed(0)
    d.mkdir(parents=True, exist_ok=True)
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "%",
        "marcos", "robredo", "duterte", "sara", "leni", "kandidato",
        "rappler", "daw", "sabi", "nila", "na", "the", "2022", "manila", "senate", "visit",
    ]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=160,
            num_labels=2,
            id2label={0: "not_credible", 1: "credible"},
            label2id={"not_credible": 0, "credible": 1},
            pad_token_id=0,
        )
    )
    model.save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def test_end_to_end_and_resume():
    rows = [
        {"id": "p1", "text": "Marcos visited Manila Senate last 2022 daw sabi nila.", "label": 0},
        {"id": "p2", "text": "Sara Duterte told Rappler the 2022 budget passed.", "label": 0},
        {"id": "p3", "text": "Leni Robredo visited Senate Palace on Monday.", "label": 1},
        {"id": "p4", "text": "Manila Palace released 2022 figures on Monday.", "label": 1},
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "mini_test.csv"
        out_dir = tmp_path / "out"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        if HAVE_ML_STACK:
            sys.modules.pop("run_name_audit", None)
            run_name_audit = importlib.import_module("run_name_audit")
            model_dir = _build_tiny_bert(tmp_path / "tiny_mbert")
            extra_args = ["--model-dir", f"mbert={model_dir}"]
            saved = None
        else:
            run_name_audit, saved = _install_stub_ml_and_import()
            extra_args = []

        try:
            argv = [
                "--csv", str(csv_path),
                "--out-dir", str(out_dir),
                "--models", "mbert",
                "--mode", "all",
                "--seed", "42",
                "--control-repeats", "2",
                "--n-bootstrap", "20",
                "--ig-per-label", "2",
                "--n-steps", "8",
                "--max-steps", "8",
                *extra_args,
            ]
            run_name_audit.main(argv)

            for fname in ("match_counts.json", "perturbation_audit.json", "ig_categories.json", "summary.md"):
                assert (out_dir / fname).exists(), f"missing {fname}"

            mc = json.loads((out_dir / "match_counts.json").read_text(encoding="utf-8"))
            assert mc["n_articles_total"] == 4
            assert mc["n_articles_any_match_full_text"] == 3
            assert mc["per_candidate_full_text"]["duterte"]["n_mentions"] == 2

            pa = json.loads((out_dir / "perturbation_audit.json").read_text(encoding="utf-8"))
            m_pa = pa["models"]["mbert"]
            assert m_pa["n_matched_in_truncated"] == 3
            assert "mask_minus_control" in m_pa["overall"]["paired_diff"]
            assert m_pa["per_candidate"]["marcos"]["too_small"] is True

            ig = json.loads((out_dir / "ig_categories.json").read_text(encoding="utf-8"))
            assert ig["meta"]["n_sample"] == 4
            assert set(ig["models"]["mbert"]["categories"]) == set(text_ops.CATEGORIES)
            assert "unconverged_count" in ig["models"]["mbert"]["completeness"]

            # Resume run should reuse existing cache without error
            run_name_audit.main(argv)
            assert (out_dir / "cache" / "ig_mbert.jsonl").exists()
            assert (out_dir / "cache" / "perturb_mbert_control_1.json").exists()
        finally:
            if saved is not None:
                for name in ("torch", "yaml", "interpret"):
                    if name in saved:
                        sys.modules[name] = saved[name]
                    else:
                        sys.modules.pop(name, None)
                sys.modules.pop("run_name_audit", None)


def test_notebook_flags_match_cli():
    nb = json.loads((NAME_AUDIT_DIR / "colab_name_audit.ipynb").read_text(encoding="utf-8"))
    if HAVE_ML_STACK:
        sys.modules.pop("run_name_audit", None)
        run_name_audit = importlib.import_module("run_name_audit")
        saved = None
    else:
        run_name_audit, saved = _install_stub_ml_and_import()

    try:
        cmds = []
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"]).replace("\\\n", " ")
            for line in src.splitlines():
                line = line.strip()
                if line.startswith("!python name_audit/run_name_audit.py"):
                    tokens = line.split()[2:]
                    cmds.append(tokens)
        assert len(cmds) == 2
        parsed = [run_name_audit.parse_args(toks) for toks in cmds]
        assert [p.mode for p in parsed] == ["perturb", "ig"]
        for p in parsed:
            assert p.csv == "data/processed/test.csv"
            assert p.out_dir == "results/name_audit"
            assert p.seed == 42
    finally:
        if saved is not None:
            for name in ("torch", "yaml", "interpret"):
                if name in saved:
                    sys.modules[name] = saved[name]
                else:
                    sys.modules.pop(name, None)
            sys.modules.pop("run_name_audit", None)


def test_internal_name_swap_end_to_end_and_cache_determinism():
    rows = [
        {"id": "SECRET_ID_1", "text": "UNIQUETEXT1 Marcos visited Manila Senate in 2022.", "label": 0},
        {"id": "SECRET_ID_2", "text": "UNIQUETEXT2 Rodrigo Duterte met Leni Robredo yesterday.", "label": 0},
        {"id": "SECRET_ID_3", "text": "UNIQUETEXT3 Robredo spoke at the rally in Cebu.", "label": 1},
        {"id": "SECRET_ID_4", "text": "UNIQUETEXT4 Manila Palace released 2022 figures.", "label": 1},
    ]
    fake_base_rates = {
        "corpus_base_rate": {"n_articles": 100, "share_not_credible": 0.35},
        "per_candidate": [
            {"candidate": c, "n_articles": 10, "share_not_credible": 0.4, "wilson_ci95": [0.2, 0.6]}
            for c in text_ops.CANDIDATE_ORDER
        ],
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "mini_test.csv"
        br_path = tmp_path / "base_rates.json"
        out_dir = tmp_path / "out"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        br_path.write_text(json.dumps(fake_base_rates), encoding="utf-8")

        have_mpl = importlib.util.find_spec("matplotlib") is not None
        saved_mf = sys.modules.get("plot_name_audit")
        if HAVE_ML_STACK:
            sys.modules.pop("run_internal_name_swap", None)
            mod = importlib.import_module("run_internal_name_swap")
            model_dir = _build_tiny_bert(tmp_path / "tiny_mbert")
            extra_args = ["--model-dir", f"mbert={model_dir}"]
            saved = None
        else:
            _, saved = _install_stub_ml_and_import()
            if not have_mpl:
                mf_stub = types.ModuleType("plot_name_audit")
                mf_stub.generate_all_figures = lambda json_path, figures_dir: {}
                sys.modules["plot_name_audit"] = mf_stub
            sys.modules.pop("run_internal_name_swap", None)
            mod = importlib.import_module("run_internal_name_swap")
            extra_args = []

        try:
            argv = [
                "--csv", str(csv_path),
                "--base-rates", str(br_path),
                "--out-dir", str(out_dir),
                "--models", "mbert",
                "--seed", "42",
                "--n-bootstrap", "20",
                "--num-threads", "1",
                *extra_args,
            ]
            mod.main(argv)

            json_path = out_dir / "name_audit_internal.json"
            md_path = out_dir / "name_audit_internal.md"
            cache_path = out_dir / "cache" / "internal_swap_mbert.jsonl"
            assert json_path.exists()
            assert md_path.exists()
            assert cache_path.exists()
            if have_mpl:
                assert (out_dir / "fig_name_swap_internal.png").exists()
                assert (out_dir / "fig_name_swap_internal.pdf").exists()

            raw_json_1 = json_path.read_text(encoding="utf-8")
            raw_md = md_path.read_text(encoding="utf-8")
            raw_cache = cache_path.read_text(encoding="utf-8")
            for forbidden in ("SECRET_ID_1", "SECRET_ID_2", "UNIQUETEXT1", "UNIQUETEXT2"):
                assert forbidden not in raw_json_1
                assert forbidden not in raw_md
                assert forbidden not in raw_cache

            data = json.loads(raw_json_1)
            ft = data["full_text_match_counts"]
            assert ft["n_articles_total"] == 4
            assert ft["n_articles_matched"] == 3
            assert ft["exclusive_groups"]["marcos"]["n_articles"] == 1
            assert ft["exclusive_groups"]["robredo"]["n_articles"] == 1
            assert ft["exclusive_groups"]["duterte"]["n_articles"] == 0
            assert ft["exclusive_groups"]["multiple_candidates"]["n_articles"] == 1

            m_data = data["models"]["mbert"]
            assert m_data["n_matched_in_truncated"] == 3
            assert "control_juan" in m_data["overall"]
            assert "control_maria" in m_data["overall"]
            assert "swap_minus_control_juan" in m_data["overall"]["paired_diff"]
            assert "swap_minus_control_maria" in m_data["overall"]["paired_diff"]
            assert set(m_data["by_true_label"]) == {"not_credible_0", "credible_1"}

            # Rerun from cache must produce byte-for-byte identical JSON
            mod.main(argv)
            raw_json_2 = json_path.read_text(encoding="utf-8")
            assert raw_json_1 == raw_json_2
        finally:
            if saved_mf is not None:
                sys.modules["plot_name_audit"] = saved_mf
            else:
                sys.modules.pop("plot_name_audit", None)
            if saved is not None:
                for name in ("torch", "yaml", "interpret"):
                    if name in saved:
                        sys.modules[name] = saved[name]
                    else:
                        sys.modules.pop(name, None)
            sys.modules.pop("run_internal_name_swap", None)
