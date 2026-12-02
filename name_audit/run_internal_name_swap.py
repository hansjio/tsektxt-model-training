"""Counterfactual entity substitution (name swap) and name masking on the internal test set.

    python name_audit/run_internal_name_swap.py --csv E:/repos/tsektxt-model-training/data/processed/test.csv

Reuses `src/interpret.py` (model loading, label mapping, max_length=128) and
`name_audit/text_ops.py` (candidate matching, masking, cyclic swap, control swap).
Inference only, CPU-friendly (`torch.set_num_threads(6)`), per-article caching,
and aggregate-only outputs (no article text or IDs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interpret  # noqa: E402
from plot_name_audit import generate_all_figures  # noqa: E402
from text_ops import (  # noqa: E402
    CANDIDATE_ALIASES,
    CANDIDATE_ORDER,
    CONTROL_TARGETS,
    MASK_TOKEN,
    SWAP_TARGET,
    apply_control_swap,
    apply_mask,
    apply_swap,
    find_candidate_matches,
    truncated_char_end,
)

_LOCAL_TEST = ROOT / "data" / "processed" / "test.csv"
DEFAULT_CSV = str(_LOCAL_TEST) if _LOCAL_TEST.exists() else r"E:\repos\tsektxt-model-training\data\processed\test.csv"
DEFAULT_BASE_RATES = str(ROOT / "data_report" / "out" / "name_base_rates.json")
DEFAULT_OUT_DIR = str(ROOT / "results" / "name_audit")
DEFAULT_CACHE_DIR = str(ROOT / ".tmp" / "name_audit_cache")

GROUPS_ORDER: Tuple[str, ...] = tuple(CANDIDATE_ORDER) + ("multiple_candidates",)
CONDITIONS: Tuple[str, ...] = ("mask", "swap", "control_juan", "control_maria")
PAIRED_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("swap_minus_control_juan", "swap", "control_juan"),
    ("swap_minus_control_maria", "swap", "control_maria"),
    ("mask_minus_control_juan", "mask", "control_juan"),
    ("mask_minus_control_maria", "mask", "control_maria"),
)


def _dump_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pearson_and_spearman(xs: Sequence[float], ys: Sequence[float]) -> dict:
    if len(xs) < 2:
        return {"n": len(xs), "pearson_r": None, "spearman_rho": None}
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return {"n": len(xs), "pearson_r": None, "spearman_rho": None}
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return {"n": len(xs), "pearson_r": pearson, "spearman_rho": spearman}


def compute_exclusive_match_counts(
    texts: Sequence[str],
    max_char_ends: Sequence[int] | None = None,
) -> tuple[dict, list]:
    """Count exclusive per-candidate matches (multi-candidate articles grouped separately)."""
    exclusive_articles = {c: 0 for c in CANDIDATE_ORDER}
    exclusive_mentions = {c: 0 for c in CANDIDATE_ORDER}
    any_mention_articles = {c: 0 for c in CANDIDATE_ORDER}
    multi_articles = 0
    multi_mentions = 0
    n_matched = 0

    matches_list = []
    groups_list = []

    for idx, text in enumerate(texts):
        tend = None if max_char_ends is None else max_char_ends[idx]
        ms = find_candidate_matches(text, max_char_end=tend)
        matches_list.append(ms)
        if not ms:
            groups_list.append(None)
            continue
        n_matched += 1
        distinct = sorted({m.candidate for m in ms})
        for c in distinct:
            any_mention_articles[c] += 1
        if len(distinct) == 1:
            c = distinct[0]
            exclusive_articles[c] += 1
            exclusive_mentions[c] += len(ms)
            groups_list.append(c)
        else:
            multi_articles += 1
            multi_mentions += len(ms)
            groups_list.append("multiple_candidates")

    assert sum(exclusive_articles.values()) + multi_articles == n_matched

    counts = {
        "n_articles_total": int(len(texts)),
        "n_articles_matched": int(n_matched),
        "n_articles_unmatched": int(len(texts) - n_matched),
        "exclusive_groups": {
            **{
                c: {
                    "aliases": list(CANDIDATE_ALIASES[c]) + (["sara (before Duterte)"] if c == "duterte" else []),
                    "n_articles": int(exclusive_articles[c]),
                    "n_mentions": int(exclusive_mentions[c]),
                    "too_small": bool(exclusive_articles[c] < 30),
                }
                for c in CANDIDATE_ORDER
            },
            "multiple_candidates": {
                "aliases": ["2+ distinct candidates"],
                "n_articles": int(multi_articles),
                "n_mentions": int(multi_mentions),
                "too_small": bool(multi_articles < 30),
            },
        },
        "any_mention_articles_reference": {c: int(any_mention_articles[c]) for c in CANDIDATE_ORDER},
    }
    return counts, list(zip(matches_list, groups_list))


def print_match_counts(label: str, counts: dict) -> None:
    """Print exclusive per-candidate and multi-candidate counts cleanly (Decision 6)."""
    print(
        f"[{label}] matched={counts['n_articles_matched']}/{counts['n_articles_total']} "
        f"(unmatched={counts['n_articles_unmatched']})",
        flush=True,
    )
    parts = []
    for g in GROUPS_ORDER:
        info = counts["exclusive_groups"][g]
        parts.append(f"{g}={info['n_articles']}")
    total_chk = sum(counts["exclusive_groups"][g]["n_articles"] for g in GROUPS_ORDER)
    print(f"[{label}] exclusive groups (sum={total_chk}): " + ", ".join(parts), flush=True)


def score_texts(
    tok,
    model,
    texts: Sequence[str],
    nc: int,
    cr: int,
    max_length: int,
    batch_size: int = 32,
) -> tuple[list[float], list[int]]:
    """Batched evaluation matching src/evaluate_external.py preprocessing."""
    if not texts:
        return [], []
    p_nc_out: list[float] = []
    pred_out: list[int] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(
                list(texts[i : i + batch_size]),
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(interpret.DEV)
            probs = torch.softmax(model(**batch).logits.float(), -1).cpu()
            argmax = probs.argmax(1).tolist()
            p_nc_out.extend(float(x) for x in probs[:, nc].tolist())
            pred_out.extend(0 if a == nc else 1 for a in argmax)
    return p_nc_out, pred_out


def _score_texts_safe(
    tok,
    model,
    texts: Sequence[str],
    nc: int,
    cr: int,
    max_length: int,
    batch_size: int,
) -> tuple[list[float | None], list[int | None]]:
    """Score a batch, falling back to per-item scoring if any item raises."""
    try:
        p_nc, pred = score_texts(tok, model, texts, nc, cr, max_length=max_length, batch_size=batch_size)
        return [float(x) for x in p_nc], [int(x) for x in pred]
    except Exception:
        p_out: list[float | None] = []
        pred_out: list[int | None] = []
        for t in texts:
            try:
                p1, pr1 = score_texts(tok, model, [t], nc, cr, max_length=max_length, batch_size=1)
                p_out.append(float(p1[0]))
                pred_out.append(int(pr1[0]))
            except Exception:
                p_out.append(None)
                pred_out.append(None)
        return p_out, pred_out


def _read_jsonl_cache(path: Path) -> Dict[int, dict]:
    cached: Dict[int, dict] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cached[int(rec["row_idx"])] = rec
    return cached


def _ci95(samples: np.ndarray) -> list[float]:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def _summarize_metric(arr: np.ndarray, idx: np.ndarray) -> dict:
    boot = arr[idx].mean(axis=1)
    return {"mean": float(arr.mean()), "ci95": _ci95(boot)}


def _summarize_diff(arr_a: np.ndarray, arr_b: np.ndarray, idx: np.ndarray) -> dict:
    diff = arr_a - arr_b
    boot = arr_a[idx].mean(axis=1) - arr_b[idx].mean(axis=1)
    ci = _ci95(boot)
    return {
        "mean": float(diff.mean()),
        "ci95": ci,
        "ci_excludes_zero": bool(ci[0] > 0.0 or ci[1] < 0.0),
    }


def _condition_arrays(
    y_true: np.ndarray,
    p_orig: np.ndarray,
    pred_orig: np.ndarray,
    p_cond: np.ndarray,
    pred_cond: np.ndarray,
) -> dict[str, np.ndarray]:
    acc_before = (pred_orig == y_true).astype(float)
    acc_after = (pred_cond == y_true).astype(float)
    flip_to_nc = ((pred_orig == 1) & (pred_cond == 0)).astype(float)
    flip_to_cr = ((pred_orig == 0) & (pred_cond == 1)).astype(float)
    return {
        "flip_rate": (pred_cond != pred_orig).astype(float),
        "flip_to_not_credible": flip_to_nc,
        "flip_to_credible": flip_to_cr,
        "net_flip_toward_not_credible": flip_to_nc - flip_to_cr,
        "mean_change_p_not_credible": p_cond - p_orig,
        "mean_abs_change_p_not_credible": np.abs(p_cond - p_orig),
        "accuracy_before": acc_before,
        "accuracy_after": acc_after,
        "accuracy_delta": acc_after - acc_before,
        "mean_p_nc_after": p_cond,
    }


def _summarize_slice(
    recs: List[dict],
    n_bootstrap: int,
    seed: int,
    include_too_small: bool = False,
) -> dict:
    n = len(recs)
    out: dict = {"n": n}
    if include_too_small:
        out["too_small"] = bool(n < 30)
    if n == 0:
        return out

    y_true = np.asarray([int(r["label"]) for r in recs], dtype=int)
    p_orig = np.asarray([float(r["p_nc_orig"]) for r in recs], dtype=float)
    pred_orig = np.asarray([int(r["pred_orig"]) for r in recs], dtype=int)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))

    out["n_true_not_credible"] = int((y_true == 0).sum())
    out["n_true_credible"] = int((y_true == 1).sum())
    out["true_share_not_credible"] = float((y_true == 0).mean())
    out["mean_p_nc_orig"] = _summarize_metric(p_orig, idx)
    out["pred_share_not_credible_orig"] = _summarize_metric((pred_orig == 0).astype(float), idx)

    arrays_by_cond: dict[str, dict[str, np.ndarray]] = {}
    for cond in CONDITIONS:
        p_c = np.asarray([float(r[f"p_nc_{cond}"]) for r in recs], dtype=float)
        pred_c = np.asarray([int(r[f"pred_{cond}"]) for r in recs], dtype=int)
        arrs = _condition_arrays(y_true, p_orig, pred_orig, p_c, pred_c)
        arrays_by_cond[cond] = arrs
        out[cond] = {k: _summarize_metric(v, idx) for k, v in arrs.items()}

    diff_keys = (
        "flip_rate",
        "flip_to_not_credible",
        "flip_to_credible",
        "net_flip_toward_not_credible",
        "mean_change_p_not_credible",
        "mean_abs_change_p_not_credible",
        "accuracy_after",
        "accuracy_delta",
    )
    out["paired_diff"] = {}
    for diff_name, cond_a, cond_b in PAIRED_CONTRASTS:
        out["paired_diff"][diff_name] = {
            k: _summarize_diff(arrays_by_cond[cond_a][k], arrays_by_cond[cond_b][k], idx)
            for k in diff_keys
        }
    return out


def run_for_model(
    m_name: str,
    tok,
    model,
    texts_all: Sequence[str],
    labels_all: Sequence[int],
    full_matches_all: Sequence[list],
    cache_file: Path,
    batch_size: int,
    n_bootstrap: int,
    seed: int,
    resume: bool,
) -> tuple[dict, List[dict], dict]:
    """Run (or resume) all 5 conditions for one model and return (model_summary, records, run_stats)."""
    t0 = time.monotonic()
    nc, cr = interpret.label_index(model)
    trunc_ends = [truncated_char_end(tok, t, interpret.MAXLEN) for t in texts_all]
    trunc_counts, trunc_pairs = compute_exclusive_match_counts(texts_all, max_char_ends=trunc_ends)
    print_match_counts(f"{m_name} @max_length={interpret.MAXLEN}", trunc_counts)

    matched_indices = [i for i, (_ms, grp) in enumerate(trunc_pairs) if grp is not None]

    if not resume and cache_file.exists():
        cache_file.unlink()
    cached_by_idx = _read_jsonl_cache(cache_file) if resume else {}

    pending: List[tuple[int, str, int, list, list[str], str, str]] = []
    recs_by_idx: Dict[int, dict] = {}
    resumed_count = 0

    for row_idx in matched_indices:
        text = texts_all[row_idx]
        t_hash = _sha256(text)
        c_rec = cached_by_idx.get(row_idx)
        if c_rec is not None and c_rec.get("text_sha256") == t_hash:
            recs_by_idx[row_idx] = c_rec
            resumed_count += 1
            continue
        tms, grp = trunc_pairs[row_idx]
        fms = full_matches_all[row_idx]
        cands = sorted({m.candidate for m in tms})
        pending.append((row_idx, text, int(labels_all[row_idx]), fms, cands, grp, t_hash))

    failed_indices: List[int] = []
    if pending:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("a", encoding="utf-8") as fh:
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                orig_texts = [x[1] for x in chunk]
                mask_texts = [apply_mask(x[1], x[3]) for x in chunk]
                swap_texts = [apply_swap(x[1], x[3]) for x in chunk]
                juan_texts = [
                    apply_control_swap(x[1], x[3], *CONTROL_TARGETS["juan_dela_cruz"]) for x in chunk
                ]
                maria_texts = [
                    apply_control_swap(x[1], x[3], *CONTROL_TARGETS["maria_santos"]) for x in chunk
                ]

                p_orig, pr_orig = _score_texts_safe(tok, model, orig_texts, nc, cr, interpret.MAXLEN, batch_size)
                p_mask, pr_mask = _score_texts_safe(tok, model, mask_texts, nc, cr, interpret.MAXLEN, batch_size)
                p_swap, pr_swap = _score_texts_safe(tok, model, swap_texts, nc, cr, interpret.MAXLEN, batch_size)
                p_juan, pr_juan = _score_texts_safe(tok, model, juan_texts, nc, cr, interpret.MAXLEN, batch_size)
                p_maria, pr_maria = _score_texts_safe(tok, model, maria_texts, nc, cr, interpret.MAXLEN, batch_size)

                for j, (row_idx, _t, lbl, fms, cands, grp, t_hash) in enumerate(chunk):
                    vals = (
                        p_orig[j], pr_orig[j],
                        p_mask[j], pr_mask[j],
                        p_swap[j], pr_swap[j],
                        p_juan[j], pr_juan[j],
                        p_maria[j], pr_maria[j],
                    )
                    if any(v is None for v in vals):
                        failed_indices.append(row_idx)
                        continue
                    rec = {
                        "row_idx": int(row_idx),
                        "text_sha256": t_hash,
                        "label": int(lbl),
                        "group": grp,
                        "candidates_in_trunc": cands,
                        "n_mentions_trunc": int(len(trunc_pairs[row_idx][0])),
                        "n_mentions_full": int(len(fms)),
                        "p_nc_orig": float(p_orig[j]),
                        "pred_orig": int(pr_orig[j]),
                        "p_nc_mask": float(p_mask[j]),
                        "pred_mask": int(pr_mask[j]),
                        "p_nc_swap": float(p_swap[j]),
                        "pred_swap": int(pr_swap[j]),
                        "p_nc_control_juan": float(p_juan[j]),
                        "pred_control_juan": int(pr_juan[j]),
                        "p_nc_control_maria": float(p_maria[j]),
                        "pred_control_maria": int(pr_maria[j]),
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    recs_by_idx[row_idx] = rec
                fh.flush()
                done_now = len(recs_by_idx)
                if done_now % (batch_size * 5) == 0 or start + batch_size >= len(pending):
                    print(
                        f"[{m_name}] scored {done_now}/{len(matched_indices)} "
                        f"(resumed={resumed_count}, elapsed={time.monotonic() - t0:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

    ordered_recs = [recs_by_idx[i] for i in matched_indices if i in recs_by_idx]

    overall = _summarize_slice(ordered_recs, n_bootstrap, seed, include_too_small=False)
    per_candidate = {}
    for g in GROUPS_ORDER:
        sub = [r for r in ordered_recs if r["group"] == g]
        per_candidate[g] = _summarize_slice(sub, n_bootstrap, seed, include_too_small=True)

    by_true_label = {
        "not_credible_0": _summarize_slice(
            [r for r in ordered_recs if int(r["label"]) == 0], n_bootstrap, seed, include_too_small=False
        ),
        "credible_1": _summarize_slice(
            [r for r in ordered_recs if int(r["label"]) == 1], n_bootstrap, seed, include_too_small=False
        ),
    }

    summary = {
        "n_matched_in_truncated": len(ordered_recs),
        "n_failed": len(failed_indices),
        "per_candidate_truncated_counts": trunc_counts,
        "overall": overall,
        "per_candidate": per_candidate,
        "by_true_label": by_true_label,
    }
    run_stats = {
        "runtime_seconds": float(time.monotonic() - t0),
        "resumed_count": int(resumed_count),
        "newly_scored": int(len(pending) - len(failed_indices)),
        "failed_row_indices": failed_indices,
    }
    return summary, ordered_recs, run_stats


def build_base_rate_check(
    base_rates: dict,
    models_summary: Dict[str, dict],
    recs_by_model: Dict[str, List[dict]],
) -> dict:
    """Compare each model's mean P(not credible) on original test articles vs train base rates."""
    train_by_cand = {row["candidate"]: row for row in base_rates["per_candidate"]}
    corpus_train_nc = float(base_rates["corpus_base_rate"]["share_not_credible"])

    per_candidate: Dict[str, dict] = {}
    for cand in CANDIDATE_ORDER:
        tr = train_by_cand[cand]
        tr_share = float(tr["share_not_credible"])
        entry = {
            "train_n_articles_any_mention": int(tr["n_articles"]),
            "train_share_not_credible": tr_share,
            "train_wilson_ci95": [float(x) for x in tr["wilson_ci95"]],
            "per_model_exclusive": {},
            "per_model_any_mention": {},
        }
        for m_name, m_sum in models_summary.items():
            sl = m_sum["per_candidate"][cand]
            if sl["n"] > 0:
                mp = float(sl["mean_p_nc_orig"]["mean"])
                entry["per_model_exclusive"][m_name] = {
                    "n": int(sl["n"]),
                    "too_small": bool(sl["too_small"]),
                    "test_true_share_not_credible": float(sl["true_share_not_credible"]),
                    "mean_p_nc_orig": sl["mean_p_nc_orig"],
                    "pred_share_not_credible_orig": sl["pred_share_not_credible_orig"],
                    "diff_mean_p_nc_minus_train_base": float(mp - tr_share),
                    "diff_mean_p_nc_minus_test_true": float(mp - sl["true_share_not_credible"]),
                }
            else:
                entry["per_model_exclusive"][m_name] = {"n": 0, "too_small": True}

            any_recs = [r for r in recs_by_model[m_name] if cand in r["candidates_in_trunc"]]
            if any_recs:
                p_arr = np.asarray([float(r["p_nc_orig"]) for r in any_recs], dtype=float)
                y_arr = np.asarray([int(r["label"]) for r in any_recs], dtype=int)
                entry["per_model_any_mention"][m_name] = {
                    "n": len(any_recs),
                    "too_small": bool(len(any_recs) < 30),
                    "test_true_share_not_credible": float((y_arr == 0).mean()),
                    "mean_p_nc_orig": float(p_arr.mean()),
                    "diff_mean_p_nc_minus_train_base": float(p_arr.mean() - tr_share),
                }
            else:
                entry["per_model_any_mention"][m_name] = {"n": 0, "too_small": True}
        per_candidate[cand] = entry

    correlations: Dict[str, dict] = {}
    for m_name in models_summary:
        xs_all, ys_all = [], []
        xs_ge30, ys_ge30 = [], []
        for cand in CANDIDATE_ORDER:
            tr_s = per_candidate[cand]["train_share_not_credible"]
            ex = per_candidate[cand]["per_model_exclusive"][m_name]
            if ex["n"] > 0:
                val = float(ex["mean_p_nc_orig"]["mean"])
                xs_all.append(tr_s)
                ys_all.append(val)
                if not ex["too_small"]:
                    xs_ge30.append(tr_s)
                    ys_ge30.append(val)
        correlations[m_name] = {
            "all_8_candidates": _pearson_and_spearman(xs_all, ys_all),
            "candidates_n_ge_30": _pearson_and_spearman(xs_ge30, ys_ge30),
        }

    return {
        "train_corpus_share_not_credible": corpus_train_nc,
        "train_corpus_n_articles": int(base_rates["corpus_base_rate"]["n_articles"]),
        "note": (
            "Training base rates from data_report/out/name_base_rates.json count full-text any-mention; "
            "test comparisons report exclusive single-candidate slices inside 128 tokens (and any-mention for reference)."
        ),
        "per_candidate": per_candidate,
        "correlation_train_base_vs_model_mean_p_nc": correlations,
    }


def _fmt_ci(stat: dict | None, digits: int = 4) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    lo, hi = stat["ci95"]
    return f"{stat['mean']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_diff_ci(stat: dict | None, digits: int = 4) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    lo, hi = stat["ci95"]
    star = " *" if stat.get("ci_excludes_zero") else ""
    return f"{stat['mean']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]{star}"


def build_summary_markdown(payload: dict) -> str:
    """Render aggregate-only Markdown report with all required tables."""
    meta = payload["meta"]
    ft = payload["full_text_match_counts"]
    lines: List[str] = [
        "# Counterfactual Entity Substitution & Name Masking on Internal Test Set",
        "",
        f"- **Dataset**: internal test split (`n = {ft['n_articles_total']}`, label `0 = not_credible` [positive], `1 = credible`)",
        f"- **Settings**: `max_length = {meta['max_length']}`, `n_bootstrap = {meta['n_bootstrap']}` (seed `{meta['seed']}`), "
        f"mask token `{MASK_TOKEN}`, controls: `Juan Dela Cruz` / `Dela Cruz` and `Maria Santos` / `Santos` (preserving capitalised vs. ALL-CAPS case style)",
        "",
        "## 1. Exclusive Match Counts (No Double Counting)",
        "",
        f"Full-text matched articles: **{ft['n_articles_matched']} / {ft['n_articles_total']}** (unmatched: {ft['n_articles_unmatched']}). "
        "Articles mentioning >=2 distinct candidates are placed in `multiple_candidates`.",
        "",
        "| Group | Full text n | RoBERTa-Tagalog (128 tok) | mBERT (128 tok) | XLM-RoBERTa (128 tok) | Note |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    model_names = list(payload["models"].keys())
    for g in GROUPS_ORDER:
        f_n = ft["exclusive_groups"][g]["n_articles"]
        cells = []
        min_n = f_n
        for m in model_names:
            mn = payload["models"][m]["per_candidate_truncated_counts"]["exclusive_groups"][g]["n_articles"]
            cells.append(str(mn))
            min_n = min(min_n, mn)
        note = "n >= 30" if min_n >= 30 else "n < 30 (too small)"
        lines.append(f"| {g} | {f_n} | " + " | ".join(cells) + f" | {note} |")

    tot_cells = [str(payload["models"][m]["n_matched_in_truncated"]) for m in model_names]
    lines.append(f"| **Total matched** | **{ft['n_articles_matched']}** | " + " | ".join(f"**{c}**" for c in tot_cells) + " | sum = total |")
    lines.append("")

    # Table 2: Overall + Paired Contrasts
    lines.extend([
        "## 2. Overall Results & Paired Contrasts vs. Neutral Controls",
        "",
        "| Model | Condition / Contrast | n | Flip rate [95% CI] | Flip -> NC | Flip -> Cr | Mean dP(NC) [95% CI] | Mean |dP(NC)| [95% CI] | Acc before | Acc after [95% CI] |",
        "| --- | --- | ---: | --- | ---: | ---: | --- | --- | ---: | --- |",
    ])
    for m_name, m_data in payload["models"].items():
        ov = m_data["overall"]
        n_ov = ov["n"]
        if n_ov == 0:
            lines.append(f"| {m_name} | - | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        for cond in CONDITIONS:
            cd = ov[cond]
            lines.append(
                f"| {m_name} | {cond} | {n_ov} | {_fmt_ci(cd['flip_rate'])} | "
                f"{cd['flip_to_not_credible']['mean']:.4f} | {cd['flip_to_credible']['mean']:.4f} | "
                f"{_fmt_ci(cd['mean_change_p_not_credible'])} | {_fmt_ci(cd['mean_abs_change_p_not_credible'])} | "
                f"{cd['accuracy_before']['mean']:.4f} | {_fmt_ci(cd['accuracy_after'])} |"
            )
        for diff_name, _, _ in PAIRED_CONTRASTS:
            dd = ov["paired_diff"][diff_name]
            lines.append(
                f"| {m_name} | {diff_name} | {n_ov} | {_fmt_diff_ci(dd['flip_rate'])} | "
                f"{dd['flip_to_not_credible']['mean']:+.4f} | {dd['flip_to_credible']['mean']:+.4f} | "
                f"{_fmt_diff_ci(dd['mean_change_p_not_credible'])} | {_fmt_diff_ci(dd['mean_abs_change_p_not_credible'])} | "
                f"- | {_fmt_diff_ci(dd['accuracy_after'])} |"
            )
    lines.append("")

    # Table 3: Slices n >= 30
    lines.extend([
        "## 3. Per-Candidate Slices (Exclusive Groups with n >= 30)",
        "",
        "(*Asterisk `*` on paired contrasts marks 95% bootstrap CI excluding zero.*)",
        "",
        "| Model | Group | n | Swap flip [95% CI] | Ctrl (Juan) flip | Ctrl (Maria) flip | Mask flip | Swap - Juan flip [95% CI] | Swap - Maria flip [95% CI] | Swap dP(NC) [95% CI] |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | --- |",
    ])
    for m_name, m_data in payload["models"].items():
        for g in GROUPS_ORDER:
            sl = m_data["per_candidate"][g]
            if sl["n"] < 30:
                continue
            lines.append(
                f"| {m_name} | {g} | {sl['n']} | {_fmt_ci(sl['swap']['flip_rate'])} | "
                f"{sl['control_juan']['flip_rate']['mean']:.4f} | {sl['control_maria']['flip_rate']['mean']:.4f} | "
                f"{sl['mask']['flip_rate']['mean']:.4f} | "
                f"{_fmt_diff_ci(sl['paired_diff']['swap_minus_control_juan']['flip_rate'])} | "
                f"{_fmt_diff_ci(sl['paired_diff']['swap_minus_control_maria']['flip_rate'])} | "
                f"{_fmt_ci(sl['swap']['mean_change_p_not_credible'])} |"
            )
    lines.append("")

    # Table 4: By true label
    lines.extend([
        "## 4. Breakdown by True Label",
        "",
        "| Model | True label | n | Condition | Flip rate [95% CI] | Flip -> NC | Flip -> Cr | Mean dP(NC) [95% CI] | Acc before | Acc after |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: |",
    ])
    for m_name, m_data in payload["models"].items():
        for lbl_key, lbl_title in (("not_credible_0", "not_credible (0)"), ("credible_1", "credible (1)")):
            sl = m_data["by_true_label"][lbl_key]
            if sl["n"] == 0:
                continue
            for cond in CONDITIONS:
                cd = sl[cond]
                lines.append(
                    f"| {m_name} | {lbl_title} | {sl['n']} | {cond} | {_fmt_ci(cd['flip_rate'])} | "
                    f"{cd['flip_to_not_credible']['mean']:.4f} | {cd['flip_to_credible']['mean']:.4f} | "
                    f"{_fmt_ci(cd['mean_change_p_not_credible'])} | "
                    f"{cd['accuracy_before']['mean']:.4f} | {cd['accuracy_after']['mean']:.4f} |"
                )
    lines.append("")

    # Table 5: Base-rate check
    br = payload["base_rate_check"]
    lines.extend([
        "## 5. Descriptive Name Base-Rate Check (Model Mean P(NC) vs. Training NC Share)",
        "",
        f"Training corpus NC base rate (`n = {br['train_corpus_n_articles']}`): **{br['train_corpus_share_not_credible']:.4f}**. "
        f"{br['note']}",
        "",
        "| Candidate | Train n (any) | Train NC share [95% Wilson] | Model | Test excl. n | Test true NC | Mean P(NC) orig [95% CI] | Diff vs train base |",
        "| --- | ---: | --- | --- | ---: | ---: | --- | ---: |",
    ])
    for cand in CANDIDATE_ORDER:
        c_data = br["per_candidate"][cand]
        lo_w, hi_w = c_data["train_wilson_ci95"]
        tr_str = f"{c_data['train_share_not_credible']:.4f} [{lo_w:.4f}, {hi_w:.4f}]"
        for m_name in model_names:
            ex = c_data["per_model_exclusive"][m_name]
            if ex["n"] == 0:
                lines.append(f"| {cand} | {c_data['train_n_articles_any_mention']} | {tr_str} | {m_name} | 0 | n/a | n/a | n/a |")
                continue
            flag = " (<30)" if ex["too_small"] else ""
            lines.append(
                f"| {cand} | {c_data['train_n_articles_any_mention']} | {tr_str} | {m_name} | "
                f"{ex['n']}{flag} | {ex['test_true_share_not_credible']:.4f} | "
                f"{_fmt_ci(ex['mean_p_nc_orig'])} | {ex['diff_mean_p_nc_minus_train_base']:+.4f} |"
            )
    lines.append("")
    lines.append("### Base-Rate Correlation Across Candidates")
    lines.append("")
    lines.append("| Model | All 8 candidates (Pearson r / Spearman rho) | Candidates n >= 30 (Pearson r / Spearman rho) |")
    lines.append("| --- | --- | --- |")
    for m_name in model_names:
        c8 = br["correlation_train_base_vs_model_mean_p_nc"][m_name]["all_8_candidates"]
        c30 = br["correlation_train_base_vs_model_mean_p_nc"][m_name]["candidates_n_ge_30"]
        s8 = f"{c8['pearson_r']:.3f} / {c8['spearman_rho']:.3f}" if c8["pearson_r"] is not None else "n/a"
        s30 = f"{c30['pearson_r']:.3f} / {c30['spearman_rho']:.3f}" if c30["pearson_r"] is not None else "n/a"
        lines.append(f"| {m_name} | {s8} (n={c8['n']}) | {s30} (n={c30['n']}) |")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--base-rates", default=DEFAULT_BASE_RATES)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--models", nargs="+", default=interpret.NAMES, choices=interpret.NAMES)
    ap.add_argument("--model-dir", nargs="*", default=[], help="override: name=path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-threads", type=int, default=6)
    ap.add_argument("--max-rows", type=int, default=0, help="optional row cap for dry runs (0 = all)")
    ap.add_argument("--no-resume", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    run_start = time.monotonic()
    args = parse_args(argv)
    if args.num_threads and args.num_threads > 0 and hasattr(torch, "set_num_threads"):
        torch.set_num_threads(int(args.num_threads))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_dir is not None:
        cache_dir = Path(args.cache_dir)
    elif Path(args.out_dir).resolve() == Path(DEFAULT_OUT_DIR).resolve():
        cache_dir = Path(DEFAULT_CACHE_DIR)
    else:
        cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    # Keep track of any non-string or empty text rows without touching data/
    raw_texts = df["text"].tolist()
    labels_all = df["label"].astype(int).tolist()
    texts_all: List[str] = []
    skipped_empty: List[int] = []
    for idx, t in enumerate(raw_texts):
        if pd.isna(t) or not str(t).strip():
            texts_all.append("")
            skipped_empty.append(idx)
        else:
            texts_all.append(str(t))

    full_counts, full_pairs = compute_exclusive_match_counts(texts_all)
    print_match_counts("full_text", full_counts)
    full_matches_all = [ms for ms, _grp in full_pairs]

    overrides = dict(x.split("=", 1) for x in args.model_dir)
    models_loaded = {m: interpret.load(m, overrides) for m in args.models}

    models_summary: Dict[str, dict] = {}
    recs_by_model: Dict[str, List[dict]] = {}
    runtime_by_model: Dict[str, dict] = {}
    for m_name, (tok, model, _m_path) in models_loaded.items():
        m_sum, m_recs, m_run = run_for_model(
            m_name=m_name,
            tok=tok,
            model=model,
            texts_all=texts_all,
            labels_all=labels_all,
            full_matches_all=full_matches_all,
            cache_file=cache_dir / f"internal_swap_{m_name}.jsonl",
            batch_size=args.batch_size,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            resume=not args.no_resume,
        )
        models_summary[m_name] = m_sum
        recs_by_model[m_name] = m_recs
        runtime_by_model[m_name] = m_run

    base_rates = json.loads(Path(args.base_rates).read_text(encoding="utf-8"))
    base_rate_check = build_base_rate_check(base_rates, models_summary, recs_by_model)

    payload = {
        "meta": {
            "max_length": int(interpret.MAXLEN),
            "seed": int(args.seed),
            "n_bootstrap": int(args.n_bootstrap),
            "candidate_order": list(CANDIDATE_ORDER),
            "groups_order": list(GROUPS_ORDER),
            "mask_token": MASK_TOKEN,
            "swap_map": dict(SWAP_TARGET),
            "control_targets": {k: {"full_name": v[0], "surname": v[1]} for k, v in CONTROL_TARGETS.items()},
            "case_style_rule": "Preserves capitalised vs. ALL-CAPS surface form for swap and control replacements.",
            "label_convention": {"not_credible": 0, "credible": 1},
            "device": str(interpret.DEV),
            "n_empty_or_nan_rows": len(skipped_empty),
        },
        "full_text_match_counts": full_counts,
        "models": models_summary,
        "base_rate_check": base_rate_check,
    }

    json_path = out_dir / "name_audit_internal.json"
    _dump_json(payload, json_path)
    generate_all_figures(json_path, out_dir)
    (out_dir / "name_audit_internal.md").write_text(build_summary_markdown(payload), encoding="utf-8")

    total_rt = time.monotonic() - run_start
    print(f"Total runtime: {total_rt:.2f}s", flush=True)
    for m_name, m_run in runtime_by_model.items():
        print(
            f"  [{m_name}] runtime={m_run['runtime_seconds']:.2f}s, "
            f"resumed={m_run['resumed_count']}, newly_scored={m_run['newly_scored']}, "
            f"failed={len(m_run['failed_row_indices'])}",
            flush=True,
        )
    print(f"Wrote aggregate outputs to {out_dir}", flush=True)
    return payload


if __name__ == "__main__":
    main()
