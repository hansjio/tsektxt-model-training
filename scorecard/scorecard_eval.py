"""Category-removal predictor scorecard evaluation on Corpus A (Taglish) or Corpus B (internal test).

Runs the frozen 2026-12-01 category-removal test with 5-repeat non-category word control
and paired 1000-resample bootstrap 95% CIs. Stores aggregates only (no per-post predictions
or post text in any output or cache file).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import chi2 as chi2_dist, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scorecard.categories import (  # noqa: E402
    CATEGORY_ORDER,
    FROZEN_DATE,
    apply_text_removals,
    count_category_matches,
    non_category_token_indices,
    normalize_spaces,
    remove_category,
    remove_control_words,
)

DEFAULT_MODELS = ("roberta-tagalog", "mbert", "xlmr")
MIN_N_RANK = 30
DEFAULT_SEED = 42
DEFAULT_REPEATS = 5
DEFAULT_BOOTSTRAP = 1000
DEFAULT_MAXLEN = 128

DISCLAIMER_NOTES = [
    "Category removal measures what drives the frozen MODELS' verdicts, not what is factually true.",
    "Each transformer was fine-tuned once on formal news articles whose labels follow the source (single seed).",
    "Results show model sensitivity and association, not causal truth about misinformation.",
]


def load_corpus_a(
    csv_path: Path,
    removals_csv: Optional[Path] = None,
) -> Tuple[List[str], dict]:
    """Read ONLY post_id and text from Corpus A (never reads label/hint/verdict columns)."""
    rows: List[dict] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({"post_id": r["post_id"], "text": normalize_spaces(r["text"])})

    rem_stats = {
        "removals_in_file": 0,
        "passages_removed": 0,
        "posts_modified": 0,
        "unmatched_removals": 0,
    }
    if removals_csv is None:
        candidate = csv_path.parent / "text_removals.csv"
        if candidate.exists():
            removals_csv = candidate

    if removals_csv is not None and removals_csv.exists():
        # Re-read raw text before space-normalizing so exact substring matches in text_removals.csv succeed.
        raw_rows: List[dict] = []
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                raw_rows.append({"post_id": r["post_id"], "text": str(r["text"])})
        with open(removals_csv, encoding="utf-8-sig", newline="") as f:
            removals = [
                {"post_id": r["post_id"], "remove_text": r["remove_text"]}
                for r in csv.DictReader(f)
            ]
        cleaned_rows, rem_stats = apply_text_removals(raw_rows, removals)
        rows = cleaned_rows

    return [r["text"] for r in rows], rem_stats


def load_corpus_b(csv_path: Path) -> List[str]:
    """Read text column from Corpus B (internal test CSV)."""
    texts: List[str] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            texts.append(normalize_spaces(str(r["text"])))
    return texts


def make_hf_scorer(
    model_name: str,
    model_dir: Optional[str] = None,
    batch_size: int = 32,
    max_length: Optional[int] = None,
) -> Tuple[Callable[[Sequence[str]], np.ndarray], dict]:
    """Load frozen model & tokenizer using the repo's evaluation/interpret loading code.

    Imports src/evaluate_external.py when datasets is installed, otherwise falls back to
    src/interpret.py + src/predict.py (identical hub/local path logic and max_length=128).
    """
    import torch

    try:
        import evaluate_external  # noqa: F401
    except ModuleNotFoundError:
        pass

    import interpret
    import predict

    overrides = {model_name: model_dir} if model_dir else None
    tok, model, resolved_path = interpret.load(model_name, overrides=overrides)
    nc_idx, _ = interpret.label_index(model)
    maxlen = max_length or predict.MAXLEN
    dev = interpret.DEV

    def score_fn(texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float64)
        # Deduplicate and length-sort for faster inference without altering outputs.
        unique_texts = list(dict.fromkeys(texts))
        order = sorted(range(len(unique_texts)), key=lambda i: len(unique_texts[i]))
        probs_unique = np.empty(len(unique_texts), dtype=np.float64)

        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_strs = [unique_texts[i] for i in batch_indices]
            enc = tok(
                batch_strs,
                truncation=True,
                max_length=maxlen,
                padding=True,
                return_tensors="pt",
            ).to(dev)
            with torch.no_grad():
                logits = model(**enc).logits.float()
                p_nc = torch.softmax(logits, dim=-1)[:, nc_idx].cpu().numpy()
            for idx, val in zip(batch_indices, p_nc):
                probs_unique[idx] = float(val)

        lookup = {t: probs_unique[i] for i, t in enumerate(unique_texts)}
        return np.array([lookup[t] for t in texts], dtype=np.float64)

    meta = {"model_path": resolved_path, "device": dev, "max_length": int(maxlen), "nc_idx": int(nc_idx)}
    return score_fn, meta


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, Tuple[float, float]]:
    """Return (mean, (ci_lo, ci_hi)) via percentile bootstrap."""
    n = len(values)
    if n == 0:
        return 0.0, (0.0, 0.0)
    mean_val = float(np.mean(values))
    if n == 1 or n_boot <= 0:
        return mean_val, (mean_val, mean_val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, (float(lo), float(hi))


def evaluate_category_for_model(
    texts: Sequence[str],
    orig_probs: np.ndarray,
    scorer: Callable[[Sequence[str]], np.ndarray],
    category: str,
    n_repeats: int = DEFAULT_REPEATS,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    non_cat_cache: Optional[List[Tuple[List[str], List[int]]]] = None,
) -> dict:
    """Run category removal + 5-repeat non-category control for one (model, category)."""
    n_total = len(texts)
    matched_indices: List[int] = []
    abl_texts_raw: List[str] = []
    n_removed_list: List[int] = []

    n_skipped_empty_category = 0
    n_skipped_empty_control = 0
    n_zero_control_candidates = 0

    for idx, text in enumerate(texts):
        n_matches, _ = count_category_matches(text, category)
        if n_matches == 0:
            continue
        abl_text, n_rem = remove_category(text, category)
        if not abl_text:
            n_skipped_empty_category += 1
            continue
        matched_indices.append(idx)
        abl_texts_raw.append(abl_text)
        n_removed_list.append(n_rem)

    n_matched = len(matched_indices) + n_skipped_empty_category

    # Build control texts across repeats deterministically.
    kept_indices: List[int] = []
    kept_abl_texts: List[str] = []
    kept_ctrl_texts_by_rep: List[List[str]] = [[] for _ in range(n_repeats)]

    rngs = [random.Random(seed + r) for r in range(n_repeats)]
    for pos, idx in enumerate(matched_indices):
        text = texts[idx]
        n_rem = n_removed_list[pos]
        tok_elig = non_cat_cache[idx] if non_cat_cache is not None else non_category_token_indices(text)
        if not tok_elig[1]:
            n_zero_control_candidates += 1
        ctrl_for_post: List[str] = []
        any_empty = False
        for r in range(n_repeats):
            ct, _ = remove_control_words(text, n_rem, rngs[r], tokens_and_eligible=tok_elig)
            if not ct:
                any_empty = True
                break
            ctrl_for_post.append(ct)
        if any_empty:
            n_skipped_empty_control += 1
            continue
        kept_indices.append(idx)
        kept_abl_texts.append(abl_texts_raw[pos])
        for r in range(n_repeats):
            kept_ctrl_texts_by_rep[r].append(ctrl_for_post[r])

    n_eval = len(kept_indices)
    share = float(n_eval / n_total) if n_total else 0.0

    if n_eval == 0:
        return {
            "category": category,
            "n_total_posts": n_total,
            "n_matched": n_matched,
            "n_skipped_empty_category": n_skipped_empty_category,
            "n_skipped_empty_control": n_skipped_empty_control,
            "n_zero_control_candidates": n_zero_control_candidates,
            "n": 0,
            "share": 0.0,
            "cat_mean_abs_change": 0.0,
            "cat_mean_signed_change": 0.0,
            "cat_flip_rate": 0.0,
            "ctrl_mean_abs_change": 0.0,
            "ctrl_mean_signed_change": 0.0,
            "ctrl_flip_rate": 0.0,
            "excess_mean_abs_change": 0.0,
            "excess_abs_ci95": [0.0, 0.0],
            "excess_mean_signed_change": 0.0,
            "excess_signed_ci95": [0.0, 0.0],
            "excess_flip_rate": 0.0,
            "excess_flip_ci95": [0.0, 0.0],
            "share_x_excess": 0.0,
            "ranked": False,
            "rank": None,
        }

    # Score category-removed and control texts in one batch call for deduplication efficiency.
    all_perturbed = kept_abl_texts + [t for rep in kept_ctrl_texts_by_rep for t in rep]
    all_probs = np.asarray(scorer(all_perturbed), dtype=np.float64)

    p_orig = orig_probs[kept_indices]
    p_abl = all_probs[:n_eval]
    p_ctrl = all_probs[n_eval:].reshape(n_repeats, n_eval).T  # (n_eval, n_repeats)

    pred_orig = p_orig > 0.5
    pred_abl = p_abl > 0.5
    pred_ctrl = p_ctrl > 0.5

    cat_abs = np.abs(p_orig - p_abl)
    cat_signed = p_orig - p_abl  # positive = category pushed toward NOT CREDIBLE
    cat_flip = (pred_orig != pred_abl).astype(np.float64)

    ctrl_abs = np.abs(p_orig[:, None] - p_ctrl).mean(axis=1)
    ctrl_signed = (p_orig[:, None] - p_ctrl).mean(axis=1)
    ctrl_flip = (pred_orig[:, None] != pred_ctrl).astype(np.float64).mean(axis=1)

    ex_abs = cat_abs - ctrl_abs
    ex_signed = cat_signed - ctrl_signed
    ex_flip = cat_flip - ctrl_flip

    ex_abs_mean, ex_abs_ci = bootstrap_mean_ci(ex_abs, n_boot=n_boot, seed=seed)
    ex_sig_mean, ex_sig_ci = bootstrap_mean_ci(ex_signed, n_boot=n_boot, seed=seed)
    ex_flp_mean, ex_flp_ci = bootstrap_mean_ci(ex_flip, n_boot=n_boot, seed=seed)
    cat_abs_mean, cat_abs_ci = bootstrap_mean_ci(cat_abs, n_boot=n_boot, seed=seed)
    ctrl_abs_mean, ctrl_abs_ci = bootstrap_mean_ci(ctrl_abs, n_boot=n_boot, seed=seed)

    return {
        "category": category,
        "n_total_posts": int(n_total),
        "n_matched": int(n_matched),
        "n_skipped_empty_category": int(n_skipped_empty_category),
        "n_skipped_empty_control": int(n_skipped_empty_control),
        "n_zero_control_candidates": int(n_zero_control_candidates),
        "n": int(n_eval),
        "share": round(share, 6),
        "cat_mean_abs_change": round(cat_abs_mean, 6),
        "cat_abs_ci95": [round(cat_abs_ci[0], 6), round(cat_abs_ci[1], 6)],
        "cat_mean_signed_change": round(float(np.mean(cat_signed)), 6),
        "cat_flip_rate": round(float(np.mean(cat_flip)), 6),
        "ctrl_mean_abs_change": round(ctrl_abs_mean, 6),
        "ctrl_abs_ci95": [round(ctrl_abs_ci[0], 6), round(ctrl_abs_ci[1], 6)],
        "ctrl_mean_signed_change": round(float(np.mean(ctrl_signed)), 6),
        "ctrl_flip_rate": round(float(np.mean(ctrl_flip)), 6),
        "excess_mean_abs_change": round(ex_abs_mean, 6),
        "excess_abs_ci95": [round(ex_abs_ci[0], 6), round(ex_abs_ci[1], 6)],
        "excess_mean_signed_change": round(ex_sig_mean, 6),
        "excess_signed_ci95": [round(ex_sig_ci[0], 6), round(ex_sig_ci[1], 6)],
        "excess_flip_rate": round(ex_flp_mean, 6),
        "excess_flip_ci95": [round(ex_flp_ci[0], 6), round(ex_flp_ci[1], 6)],
        "share_x_excess": round(share * ex_abs_mean, 6),
        "ranked": False,
        "rank": None,
    }


def assign_ranks(per_category: Dict[str, dict], min_n: int = MIN_N_RANK) -> List[str]:
    """Rank categories with n >= min_n by excess_mean_abs_change descending (in-place)."""
    eligible = [c for c in CATEGORY_ORDER if per_category[c]["n"] >= min_n]
    eligible.sort(key=lambda c: (-per_category[c]["excess_mean_abs_change"], c))
    for cat in CATEGORY_ORDER:
        per_category[cat]["ranked"] = False
        per_category[cat]["rank"] = None
    for rank_idx, cat in enumerate(eligible, start=1):
        per_category[cat]["ranked"] = True
        per_category[cat]["rank"] = rank_idx
    return eligible


def kendalls_w(rank_matrix: np.ndarray) -> dict:
    """Compute Kendall's W coefficient of concordance across m judges (rows) and k items (cols)."""
    m, k = rank_matrix.shape
    if m < 2 or k < 2:
        return {"W": None, "chi2": None, "df": max(0, k - 1), "p_value": None, "m_models": int(m), "k_categories": int(k)}
    # Tie correction per judge
    tie_corr = 0.0
    for i in range(m):
        _, counts = np.unique(rank_matrix[i], return_counts=True)
        tie_corr += float(np.sum(counts**3 - counts))
    col_sums = rank_matrix.sum(axis=0)
    r_bar = m * (k + 1) / 2.0
    s = float(np.sum((col_sums - r_bar) ** 2))
    denom = (m**2) * (k**3 - k) - m * tie_corr
    w = (12.0 * s / denom) if denom > 0 else 0.0
    w = max(0.0, min(1.0, w))
    chi2 = m * (k - 1) * w
    p_val = float(chi2_dist.sf(chi2, df=k - 1))
    return {
        "W": round(float(w), 6),
        "chi2": round(float(chi2), 6),
        "df": int(k - 1),
        "p_value": p_val,
        "m_models": int(m),
        "k_categories": int(k),
    }


def compute_cross_model_agreement(
    per_model: Dict[str, dict],
    models: Sequence[str],
    min_n: int = MIN_N_RANK,
) -> Tuple[dict, dict]:
    """Compute pairwise Spearman, Kendall's W, and consensus median ranks."""
    ranked_cats = [
        cat
        for cat in CATEGORY_ORDER
        if all(per_model[m]["categories"][cat]["n"] >= min_n for m in models)
    ]

    consensus_per_cat: Dict[str, dict] = {}
    for cat in CATEGORY_ORDER:
        ranks = {m: per_model[m]["categories"][cat]["rank"] for m in models}
        valid_ranks = [r for r in ranks.values() if r is not None]
        if cat in ranked_cats and len(valid_ranks) == len(models):
            med = float(statistics.median(valid_ranks))
            mean_r = float(sum(valid_ranks) / len(valid_ranks))
        else:
            med = None
            mean_r = None
        consensus_per_cat[cat] = {
            "ranks_by_model": ranks,
            "median_rank": med,
            "mean_rank": round(mean_r, 4) if mean_r is not None else None,
            "consensus_rank": None,
        }

    ordered_ranked = sorted(
        ranked_cats,
        key=lambda c: (
            consensus_per_cat[c]["median_rank"],
            consensus_per_cat[c]["mean_rank"],
            c,
        ),
    )
    for idx, cat in enumerate(ordered_ranked, start=1):
        consensus_per_cat[cat]["consensus_rank"] = idx

    pairwise: Dict[str, dict] = {}
    if len(ranked_cats) >= 2:
        for m1, m2 in itertools.combinations(models, 2):
            v1 = [per_model[m1]["categories"][c]["excess_mean_abs_change"] for c in ranked_cats]
            v2 = [per_model[m2]["categories"][c]["excess_mean_abs_change"] for c in ranked_cats]
            rho, p_val = spearmanr(v1, v2)
            pairwise[f"{m1}_vs_{m2}"] = {
                "rho": round(float(rho), 6) if not np.isnan(rho) else None,
                "p_value": float(p_val) if not np.isnan(p_val) else None,
                "n_categories": len(ranked_cats),
            }
        rank_mat = np.array(
            [rankdata([-per_model[m]["categories"][c]["excess_mean_abs_change"] for c in ranked_cats]) for m in models],
            dtype=np.float64,
        )
        kw = kendalls_w(rank_mat)
    else:
        kw = {"W": None, "chi2": None, "df": 0, "p_value": None, "m_models": len(models), "k_categories": len(ranked_cats)}

    consensus = {
        "ranked_categories_order": ordered_ranked,
        "per_category": consensus_per_cat,
    }
    agreement = {
        "min_n_for_rank": min_n,
        "n_ranked_categories": len(ranked_cats),
        "ranked_categories": ranked_cats,
        "pairwise_spearman": pairwise,
        "kendall_w": kw,
    }
    return consensus, agreement


def run_evaluation(
    corpus_name: str,
    texts: Sequence[str],
    models: Sequence[str],
    scorer_factory: Callable[[str], Tuple[Callable[[Sequence[str]], np.ndarray], dict]],
    out_path: Path,
    cache_dir: Optional[Path] = None,
    n_repeats: int = DEFAULT_REPEATS,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    min_n: int = MIN_N_RANK,
    extra_meta: Optional[dict] = None,
) -> dict:
    """Evaluate all models and categories on `texts`, resuming from aggregate cache if present."""
    t0 = time.perf_counter()
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # Precompute non-category token indices once per post (shared across models and categories).
    non_cat_cache = [non_category_token_indices(t) for t in texts]

    per_model: Dict[str, dict] = {}
    model_meta: Dict[str, dict] = {}

    for m in models:
        m_t0 = time.perf_counter()
        cats_out: Dict[str, dict] = {}
        missing_cats: List[str] = []
        for cat in CATEGORY_ORDER:
            c_file = (cache_dir / f"{corpus_name}__{m}__{cat}.json") if cache_dir is not None else None
            if c_file is not None and c_file.exists():
                cats_out[cat] = json.loads(c_file.read_text(encoding="utf-8"))
            else:
                missing_cats.append(cat)

        if missing_cats:
            scorer, m_info = scorer_factory(m)
            model_meta[m] = m_info
            orig_probs = np.asarray(scorer(texts), dtype=np.float64)
            for cat in missing_cats:
                res = evaluate_category_for_model(
                    texts=texts,
                    orig_probs=orig_probs,
                    scorer=scorer,
                    category=cat,
                    n_repeats=n_repeats,
                    n_boot=n_boot,
                    seed=seed,
                    non_cat_cache=non_cat_cache,
                )
                cats_out[cat] = res
                print(
                    f"[{m}] {cat}: n={res['n']} excess_abs={res['excess_mean_abs_change']:+.4f}",
                    file=sys.stderr,
                    flush=True,
                )
                if cache_dir is not None:
                    c_file = cache_dir / f"{corpus_name}__{m}__{cat}.json"
                    c_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            model_meta[m] = {"cached": True}

        ranked_order = assign_ranks(cats_out, min_n=min_n)
        per_model[m] = {
            "runtime_seconds": round(time.perf_counter() - m_t0, 3),
            "ranked_order": ranked_order,
            "categories": cats_out,
        }

    consensus, agreement = compute_cross_model_agreement(per_model, models, min_n=min_n)

    summary = {
        "corpus": corpus_name,
        "frozen_date": FROZEN_DATE,
        "n_total_posts": len(texts),
        "models": list(models),
        "model_meta": model_meta,
        "seed": seed,
        "n_control_repeats": n_repeats,
        "n_bootstrap": n_boot,
        "min_n_for_rank": min_n,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "notes": DISCLAIMER_NOTES,
        "per_model": per_model,
        "consensus": consensus,
        "agreement": agreement,
    }
    if extra_meta:
        summary.update(extra_meta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description="Run category-removal predictor scorecard evaluation.")
    ap.add_argument("--corpus", required=True, choices=["a", "b"])
    ap.add_argument("--csv", default=None, help="Input CSV path (defaults to Corpus A batch.csv or Corpus B test.csv)")
    ap.add_argument("--removals-csv", default=None, help="Optional text_removals.csv for Corpus A")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=list(DEFAULT_MODELS))
    ap.add_argument("--model-dir", nargs="*", default=[], help="Optional overrides: name=path")
    ap.add_argument("--out", required=True, help="Output summary JSON path")
    ap.add_argument("--cache-dir", default=None, help="Directory for aggregate-only per-(model, category) cache")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=DEFAULT_MAXLEN)
    ap.add_argument("--n-repeats", type=int, default=DEFAULT_REPEATS)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--min-n", type=int, default=MIN_N_RANK)
    args = ap.parse_args(argv)

    overrides = dict(x.split("=", 1) for x in args.model_dir)
    if args.corpus == "a":
        csv_path = Path(args.csv) if args.csv else Path(r"E:\repos\tsektxt-model-training\data\external\labeling\batch.csv")
        rem_path = Path(args.removals_csv) if args.removals_csv else None
        texts, rem_stats = load_corpus_a(csv_path, rem_path)
        corpus_label = "corpus_a_taglish"
        extra_meta = {"input_csv": str(csv_path), "text_removals": rem_stats}
    else:
        csv_path = Path(args.csv) if args.csv else ROOT / "data" / "processed" / "test.csv"
        texts = load_corpus_b(csv_path)
        corpus_label = "corpus_b_internal_test"
        extra_meta = {"input_csv": str(csv_path)}

    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_path.parent / "cache"

    def factory(name: str):
        return make_hf_scorer(
            name,
            model_dir=overrides.get(name),
            batch_size=args.batch_size,
            max_length=args.max_length,
        )

    summary = run_evaluation(
        corpus_name=corpus_label,
        texts=texts,
        models=args.models,
        scorer_factory=factory,
        out_path=out_path,
        cache_dir=cache_dir,
        n_repeats=args.n_repeats,
        n_boot=args.n_boot,
        seed=args.seed,
        min_n=args.min_n,
        extra_meta=extra_meta,
    )
    print(f"wrote {out_path} in {summary['runtime_seconds']:.1f}s")
    return summary


if __name__ == "__main__":
    main()
