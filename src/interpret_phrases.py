"""Stage 5: Phrase-level Integrated Gradients and masking faithfulness checks.

    python src/interpret_phrases.py post --text "..." --model-root models/revision_v2_2026-12-07
    python src/interpret_phrases.py corpus --csv data/external/revision_v2_2026-12-07/taglish_test_v2.csv --taglish-only

Target score: f(x) = logit[not_credible] - logit[credible].
Positive attribution supports class 0 (not credible); negative supports class 1 (credible).
Subword attributions are summed into exact character spans of the cleaned text read by the tokenizer,
grouped into contiguous non-overlapping phrases around negation, attribution/reporting verbs,
entities, and substantive content, while quarantining isolated function words and punctuation.
"""
from __future__ import annotations

import argparse
import bisect
import gc
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
MODELS = list(CFG["models"])
MAXLEN = int(CFG["training"]["max_length"])
DEFAULT_STEPS, MAX_STEPS, TOL = 100, 800, 0.05

NEGATION_WORDS = {
    "hindi", "di", "hinde", "wala", "walang", "huwag", "wag",
    "no", "not", "never", "neither", "nor", "none", "nothing", "without",
    "cannot", "cant", "dont", "didnt", "isnt", "wasnt", "arent", "wont", "wouldnt",
}

REPORTING_WORDS = {
    "ayon", "sabi", "ani", "aniya", "pahayag", "ulat", "dagdag", "giit", "saad", "wika",
    "sinabi", "iniulat", "ipinahayag", "claimed", "claims", "claim", "said", "says",
    "stated", "reported", "reports", "according", "announced", "denied", "confirmed",
    "alleged", "alleges", "told", "wrote", "posted",
}

BRIDGE_WORDS = {
    "ng", "ni", "kay", "kina", "sa", "na", "of", "the", "a", "an", "to", "in", "on", "for", "that", "by", "with", "at",
}

FUNCTION_WORDS = BRIDGE_WORDS | {
    "ang", "si", "sina", "niya", "nila", "nito", "ito", "iyan", "iyon", "yung", "ung", "yan", "yun", "mga", "din", "rin",
    "daw", "raw", "lang", "lamang", "ay", "o", "pa", "ba", "po", "ho", "ko", "mo", "ka",
    "kami", "tayo", "kayo", "sila", "nila", "namin", "natin", "inyo", "kanila", "kung",
    "dahil", "kaya", "pero", "ngunit", "subalit", "habang", "kaysa", "para", "mula",
    "is", "are", "was", "were", "be", "been", "being", "am", "this", "these", "those",
    "it", "its", "he", "she", "they", "we", "you", "i", "his", "her", "their", "our",
    "from", "as", "or", "and", "but", "if", "so", "than", "then", "also", "just", "very",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "may", "might",
}

SENT_END_RE = re.compile(r"[.!?;:]$")


def _norm(word: str) -> str:
    s = re.sub(r"^\W+|\W+$", "", word.lower())
    return s


def _word_role(raw_word: str, norm: str) -> str:
    if not norm or not any(ch.isalnum() for ch in norm):
        return "punctuation"
    if norm in NEGATION_WORDS:
        return "negation"
    if norm in REPORTING_WORDS:
        return "reporting"
    if norm in FUNCTION_WORDS:
        return "function"
    return "content"


def _is_cap_entity(raw_word: str) -> bool:
    clean_w = re.sub(r"^[^\w@#]+|[^\w]+$", "", raw_word)
    return bool(clean_w) and (clean_w[0].isupper() or clean_w.startswith("@") or clean_w.startswith("#"))


def map_words_with_offsets(text: str, offsets: list[list[int]], tok_attr: list[float]) -> tuple[list[dict], int]:
    """Map subword attributions onto exact whitespace word character spans."""
    spans = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
    starts = [s for s, _, _ in spans]
    acc: dict[int, float] = defaultdict(float)
    max_char_read = 0
    for (s, e), a in zip(offsets, tok_attr):
        if e <= s:
            continue
        max_char_read = max(max_char_read, e)
        while s < e and text[s].isspace():
            s += 1
        j = bisect.bisect_right(starts, s) - 1
        if j >= 0 and s < spans[j][1]:
            acc[j] += float(a)
    word_items = []
    for j in sorted(acc):
        cs, ce, raw_w = spans[j]
        nm = _norm(raw_w)
        word_items.append(
            {
                "word": raw_w,
                "norm": nm,
                "role": _word_role(raw_w, nm),
                "is_cap": _is_cap_entity(raw_w),
                "char_start": cs,
                "char_end": ce,
                "attr": float(acc[j]),
            }
        )
    return word_items, max_char_read


def group_phrase_spans(word_items: list[dict], full_text: str, max_phrase_words: int = 4) -> dict:
    """Group word-level IG scores into contiguous non-overlapping phrase spans.

    Quarantines isolated function words and punctuation to diagnostics.
    """
    n = len(word_items)
    phrases: list[dict] = []
    diagnostic_isolated: list[dict] = []
    i = 0
    while i < n:
        w = word_items[i]
        if w["role"] in ("punctuation", "function"):
            diagnostic_isolated.append(w)
            i += 1
            continue

        # Start a substantive span from negation, reporting, or content/entity
        span = [w]
        kind = (
            "negation_phrase"
            if w["role"] == "negation"
            else "attribution_phrase"
            if w["role"] == "reporting"
            else "entity_phrase"
            if w["is_cap"]
            else "content_phrase"
        )
        j = i + 1
        while j < n and len(span) < max_phrase_words:
            if SENT_END_RE.search(span[-1]["word"]):
                break
            nxt = word_items[j]
            if nxt["role"] == "punctuation":
                break
            if nxt["role"] == "function":
                # Allow a single bridging preposition/article only if followed by a substantive word
                if (
                    nxt["norm"] in BRIDGE_WORDS
                    and j + 1 < n
                    and word_items[j + 1]["role"] in ("content", "negation", "reporting")
                    and len(span) + 2 <= max_phrase_words
                ):
                    span.append(nxt)
                    j += 1
                    continue
                break
            # Extend entity runs or compatible substantive neighbors (preferring same-sign or trigger-complement)
            if kind == "entity_phrase" and nxt["is_cap"]:
                span.append(nxt)
                j += 1
                continue
            if kind in ("negation_phrase", "attribution_phrase"):
                span.append(nxt)
                j += 1
                continue
            # Content phrases merge adjacent content words of the same attribution direction
            if (nxt["attr"] >= 0) == (span[0]["attr"] >= 0):
                span.append(nxt)
                j += 1
                continue
            break

        cs, ce = span[0]["char_start"], span[-1]["char_end"]
        signed_attr = float(sum(x["attr"] for x in span))
        if len(span) == 1 and kind == "content_phrase":
            kind = "content_word"
        phrases.append(
            {
                "phrase": full_text[cs:ce],
                "char_start": cs,
                "char_end": ce,
                "word_count": len(span),
                "kind": kind,
                "signed_attr": signed_attr,
                "direction": "not_credible" if signed_attr > 0 else "credible",
                "words": [x["word"] for x in span],
            }
        )
        i = j

    total_abs = float(sum(abs(x["attr"]) for x in word_items))
    diag_abs = float(sum(abs(x["attr"]) for x in diagnostic_isolated))
    excluded_share = float(diag_abs / total_abs) if total_abs > 1e-12 else 1.0
    mainly_wording = bool(excluded_share > 0.50 or len(phrases) == 0)

    toward_not_credible = sorted(
        (p for p in phrases if p["signed_attr"] > 0), key=lambda p: -p["signed_attr"]
    )
    toward_credible = sorted(
        (p for p in phrases if p["signed_attr"] < 0), key=lambda p: p["signed_attr"]
    )
    return {
        "phrases": phrases,
        "toward_not_credible": toward_not_credible,
        "toward_credible": toward_credible,
        "diagnostic_isolated_function_words": diagnostic_isolated,
        "excluded_attribution_share": excluded_share,
        "mainly_sensitive_to_wording_or_formatting": mainly_wording,
    }


def _target_margin(tok, model, text: str, nc: int, cr: int) -> float:
    import torch
    from interpret import DEV
    enc = tok(text, truncation=True, max_length=MAXLEN, return_tensors="pt").to(DEV)
    with torch.no_grad():
        lg = model(**enc).logits[0]
    return float((lg[nc] - lg[cr]).item())


def _pick_control_span(phrases: list[dict], top_phrase: dict, full_text: str) -> dict | None:
    """Select a disjoint non-overlapping phrase of matched word_count with smallest |signed_attr|."""
    target_len = top_phrase["word_count"]
    candidates = [
        p for p in phrases
        if p is not top_phrase and (p["char_end"] <= top_phrase["char_start"] or p["char_start"] >= top_phrase["char_end"])
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (abs(p["word_count"] - target_len), abs(p["signed_attr"])))
    return candidates[0]


def _mask_span(text: str, cs: int, ce: int) -> str:
    return re.sub(r"\s+", " ", (text[:cs] + " " + text[ce:])).strip()


def explain_phrases(
    tok,
    model,
    raw_text: str,
    n_steps: int = DEFAULT_STEPS,
    max_steps: int = MAX_STEPS,
    tol: float = TOL,
    internal_batch_size: int = 16,
    compute_masking: bool = True,
    apply_cleaning: bool = True,
) -> dict:
    """Run IG on cleaned (or optional uncleaned) text, group into phrase spans, and evaluate masking faithfulness."""
    import torch
    from captum.attr import LayerIntegratedGradients
    from interpret import DEV, label_index

    cleaned = clean_text(raw_text) if apply_cleaning else str(raw_text or "").strip()
    if not cleaned:
        return {"cleaned_text": "", "empty_after_cleaning": True, "phrases": [], "mainly_sensitive_to_wording_or_formatting": True}

    nc, cr = label_index(model)
    enc = tok(cleaned, truncation=True, max_length=MAXLEN, return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    ids, mask = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
    special = torch.tensor(tok.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True), device=DEV).bool()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    base = torch.where(special, ids, torch.full_like(ids, pad))

    def f(input_ids, attention_mask):
        lg = model(input_ids=input_ids, attention_mask=attention_mask).logits
        return lg[:, nc] - lg[:, cr]

    emb_layer = model.get_input_embeddings()
    lig = LayerIntegratedGradients(f, emb_layer)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits[0]
        fx = f(ids, mask).item()
        base_emb = emb_layer(base)
        hook = emb_layer.register_forward_hook(lambda m, i, o: base_emb)
        try:
            fb = f(ids, mask).item()
        finally:
            hook.remove()
    diff = fx - fb

    steps = int(n_steps)
    while True:
        attr = lig.attribute(
            ids, baselines=base, additional_forward_args=(mask,), n_steps=steps, internal_batch_size=internal_batch_size
        )
        tok_attr = attr.sum(-1)[0].detach().cpu().tolist()
        total = float(sum(tok_attr))
        gap = total - diff
        rel = abs(gap) / max(abs(diff), 1e-8)
        if rel <= tol or steps >= max_steps:
            break
        steps = min(steps * 2, max_steps)

    probs = torch.softmax(logits, -1).cpu().tolist()
    word_items, max_char_read = map_words_with_offsets(cleaned, offsets, tok_attr)
    grouped = group_phrase_spans(word_items, cleaned)

    truncated_tail = cleaned[max_char_read:].strip() if max_char_read < len(cleaned) else ""
    masking_info = None
    if compute_masking and grouped["phrases"]:
        top_p = max(grouped["phrases"], key=lambda p: abs(p["signed_attr"]))
        top_masked_text = _mask_span(cleaned, top_p["char_start"], top_p["char_end"])
        fx_top = _target_margin(tok, model, top_masked_text, nc, cr)
        top_drop = abs(fx - fx_top)
        ctrl_p = _pick_control_span(grouped["phrases"], top_p, cleaned)
        ctrl_drop = None
        if ctrl_p is not None:
            ctrl_masked_text = _mask_span(cleaned, ctrl_p["char_start"], ctrl_p["char_end"])
            fx_ctrl = _target_margin(tok, model, ctrl_masked_text, nc, cr)
            ctrl_drop = abs(fx - fx_ctrl)
        masking_info = {
            "top_phrase": top_p["phrase"],
            "top_phrase_signed_attr": top_p["signed_attr"],
            "target_score_orig": fx,
            "target_score_after_top_mask": fx_top,
            "top_span_abs_drop": top_drop,
            "control_phrase": ctrl_p["phrase"] if ctrl_p else None,
            "control_span_abs_drop": ctrl_drop,
            "faithfulness_margin": (top_drop - ctrl_drop) if ctrl_drop is not None else None,
        }

    return {
        "cleaner_version": CLEANER_VERSION,
        "cleaned_text": cleaned,
        "read_text": cleaned[:max_char_read],
        "truncated_tail": truncated_tail,
        "truncated": bool(truncated_tail),
        "pred_label": 0 if fx > 0 else 1,
        "pred_name": "not_credible" if fx > 0 else "credible",
        "prob_not_credible": float(probs[nc]),
        "prob_credible": float(probs[cr]),
        "target_score_not_cred_minus_cred": float(fx),
        "completeness": {
            "sum_attributions": total,
            "f_input": fx,
            "f_baseline": fb,
            "logit_diff": diff,
            "abs_error": abs(gap),
            "rel_error": rel,
            "n_steps": steps,
            "tolerance": tol,
            "converged": rel <= tol,
        },
        "words": word_items,
        **grouped,
        "masking_faithfulness": masking_info,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_post = sub.add_parser("post")
    p_post.add_argument("--text", required=True)
    p_post.add_argument("--model-root", type=Path, default=ROOT / "models" / "revision_v2_2026-12-07")
    p_post.add_argument("--model-source", choices=["auto", "local", "hub"], default="auto")
    p_post.add_argument("--out", type=Path, default=None)

    p_corp = sub.add_parser("corpus")
    p_corp.add_argument("--csv", type=Path, required=True)
    p_corp.add_argument("--taglish-only", action="store_true")
    p_corp.add_argument("--model-root", type=Path, default=ROOT / "models" / "revision_v2_2026-12-07")
    p_corp.add_argument("--model-source", choices=["auto", "local", "hub"], default="auto")
    p_corp.add_argument("--out-dir", type=Path, default=ROOT / "results" / "revision_v2_2026-12-07" / "ig_phrases")
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from interpret import DEV, completeness_summary, label_index

    def load_model(name: str):
        local_p = args.model_root / name
        use_local = args.model_source == "local" or (args.model_source == "auto" and local_p.exists())
        if use_local:
            path = str(local_p)
            load_kw = {}
        else:
            path = f"{CFG['hub']['user']}/{CFG['hub']['repo_names'][name]}"
            rev = CFG.get("hub", {}).get("revisions", {}).get(name)
            load_kw = {"revision": rev} if rev else {}
        print(f"[{name}] loading for phrase IG from {path}", file=sys.stderr)
        tok = AutoTokenizer.from_pretrained(path, **load_kw)
        model = AutoModelForSequenceClassification.from_pretrained(path, **load_kw).eval().to(DEV)
        return tok, model

    if args.cmd == "post":
        out = {}
        for name in MODELS:
            tok, model = load_model(name)
            out[name] = explain_phrases(tok, model, args.text)
        txt = json.dumps(out, indent=2, ensure_ascii=False)
        if args.out:
            args.out.write_text(txt, encoding="utf-8")
        else:
            print(txt)
        return

    df = pd.read_csv(args.csv)
    if args.taglish_only and "is_taglish" in df.columns:
        df = df[df["is_taglish"].astype(bool)].reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"n_posts": int(len(df)), "cleaner_version": CLEANER_VERSION, "models": {}}
    for name in MODELS:
        tok, model = load_model(name)
        nc, cr = label_index(model)
        recs = []
        phrase_scores = defaultdict(list)
        faith_margins = []
        bigram_margins = []
        wording_only = 0
        strata = defaultdict(list)
        for _, row in df.iterrows():
            r = explain_phrases(tok, model, str(row["text"]), compute_masking=True)
            r["id"] = str(row["id"])
            r["y_true"] = int(row["label"])
            recs.append(r)
            if r["mainly_sensitive_to_wording_or_formatting"]:
                wording_only += 1
            mf = r.get("masking_faithfulness")
            if mf and mf.get("faithfulness_margin") is not None:
                faith_margins.append(float(mf["faithfulness_margin"]))
                # Fixed 2-word window comparator (largest |attr| consecutive bigram vs control)
                wi = r["words"]
                if len(wi) >= 4:
                    bgs = [
                        (wi[k]["char_start"], wi[k + 1]["char_end"], abs(wi[k]["attr"] + wi[k + 1]["attr"]))
                        for k in range(len(wi) - 1)
                    ]
                    top_bg = max(bgs, key=lambda x: x[2])
                    disj = [b for b in bgs if b[1] <= top_bg[0] or b[0] >= top_bg[1]]
                    if disj:
                        ctrl_bg = min(disj, key=lambda x: x[2])
                        fx = mf["target_score_orig"]
                        d_top = abs(fx - _target_margin(tok, model, _mask_span(r["cleaned_text"], top_bg[0], top_bg[1]), nc, cr))
                        d_ctrl = abs(fx - _target_margin(tok, model, _mask_span(r["cleaned_text"], ctrl_bg[0], ctrl_bg[1]), nc, cr))
                        bigram_margins.append(float(d_top - d_ctrl))

            outcome = "correct" if r["pred_label"] == r["y_true"] else "error"
            strata[f"y_true_{r['y_true']}"].append(r)
            strata[outcome].append(r)
            tot = sum(abs(p["signed_attr"]) for p in r["phrases"]) or 1.0
            for p in r["phrases"]:
                key = re.sub(r"^\W+|\W+$", "", p["phrase"].lower()).strip() or p["phrase"].lower()
                phrase_scores[key].append(p["signed_attr"] / tot)

        (args.out_dir / f"ig_phrases_{name}.json").write_text(
            json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        agg = [
            {
                "phrase": ph,
                "support": len(vals),
                "mean_norm_attr": float(np.mean(vals)),
                "median_norm_attr": float(np.median(vals)),
                "sum_norm_attr": float(np.sum(vals)),
            }
            for ph, vals in phrase_scores.items()
            if len(vals) >= 3
        ]
        summary["models"][name] = {
            "completeness": completeness_summary(recs),
            "share_mainly_wording_or_formatting": float(wording_only / max(1, len(recs))),
            "masking_faithfulness": {
                "n_tested": len(faith_margins),
                "mean_margin_top_minus_control": float(np.mean(faith_margins)) if faith_margins else None,
                "median_margin_top_minus_control": float(np.median(faith_margins)) if faith_margins else None,
                "share_top_gt_control": float(np.mean([m > 0 for m in faith_margins])) if faith_margins else None,
                "fixed_bigram_n_tested": len(bigram_margins),
                "fixed_bigram_mean_margin": float(np.mean(bigram_margins)) if bigram_margins else None,
                "fixed_bigram_share_top_gt_control": float(np.mean([m > 0 for m in bigram_margins])) if bigram_margins else None,
            },
            "by_class_and_outcome": {
                k: {
                    "n": len(v),
                    "mean_excluded_share": float(np.mean([x["excluded_attribution_share"] for x in v])) if v else None,
                    "share_mainly_wording": float(np.mean([x["mainly_sensitive_to_wording_or_formatting"] for x in v])) if v else None,
                }
                for k, v in strata.items()
            },
            "top_not_credible_phrases": sorted((x for x in agg if x["sum_norm_attr"] > 0), key=lambda x: -x["sum_norm_attr"])[:20],
            "top_credible_phrases": sorted((x for x in agg if x["sum_norm_attr"] < 0), key=lambda x: x["sum_norm_attr"])[:20],
        }
        del tok, model
        gc.collect()
        if DEV == "cuda":
            import torch
            torch.cuda.empty_cache()

    (args.out_dir / "ig_phrase_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v["masking_faithfulness"] for k, v in summary["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
