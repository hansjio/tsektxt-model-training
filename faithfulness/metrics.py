"""Pure-NumPy/Pandas metrics, perturbations, bootstrap CIs, and aggregations."""
from __future__ import annotations

import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "name_audit") not in sys.path:
    sys.path.insert(0, str(ROOT / "name_audit"))

from text_ops import CANDIDATE_ORDER  # noqa: E402

from faithfulness.categories import (  # noqa: E402
    ALL_CATEGORIES,
    categorize_ig_words,
    is_mention_or_url,
)

PCT_LEVELS: Tuple[float, ...] = (0.10, 0.20, 0.30)
_MULTI_WS_RE = re.compile(r"\s+")


def normalize_spaces(text: str) -> str:
    return _MULTI_WS_RE.sub(" ", text).strip()


def load_posts(batch_csv: Path, removals_csv: Path | None = None) -> Tuple[pd.DataFrame, dict]:
    """Load posts safely (never reading hint/label/verdict columns), remove passages, order core=1 first."""
    df = pd.read_csv(
        batch_csv,
        usecols=["order", "core", "post_id", "text"],
        dtype={"post_id": str, "text": str},
        keep_default_na=False,
    )
    df["order"] = pd.to_numeric(df["order"], errors="raise").astype(int)
    df["core"] = pd.to_numeric(df["core"], errors="raise").astype(int)
    df["text"] = df["text"].map(normalize_spaces)

    stats = {
        "removals_in_file": 0,
        "passages_removed": 0,
        "posts_modified": 0,
        "unmatched_removals": 0,
    }

    if removals_csv is not None and removals_csv.exists():
        with removals_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            removals = list(csv.DictReader(fh))
        stats["removals_in_file"] = len(removals)
        by_pid: Dict[str, List[int]] = {}
        texts = df["text"].tolist()
        for idx, pid in enumerate(df["post_id"].tolist()):
            by_pid.setdefault(str(pid), []).append(idx)

        modified = set()
        for rem in removals:
            pid = str(rem["post_id"])
            passage = str(rem["remove_text"])
            matched = False
            for idx in by_pid.get(pid, []):
                if passage and passage in texts[idx]:
                    texts[idx] = normalize_spaces(texts[idx].replace(passage, " "))
                    modified.add(idx)
                    stats["passages_removed"] += 1
                    matched = True
                    break
            if not matched:
                stats["unmatched_removals"] += 1
        stats["posts_modified"] = len(modified)
        df["text"] = texts

    df = df.sort_values(by=["core", "order"], ascending=[False, True]).reset_index(drop=True)
    return df, stats


def rank_words_toward_predicted(words: Sequence[dict], pred_label: int) -> List[int]:
    """Return word indices sorted descending by IG attribution toward `pred_label`.

    `interpret.py` attributes toward not_credible (pred_label == 0), so flip sign for credible (1).
    """
    sign = 1.0 if int(pred_label) == 0 else -1.0
    return sorted(range(len(words)), key=lambda i: (-sign * float(words[i]["attr"]), i))


def k_for_pct(n_words: int, pct: float) -> int:
    """Return number of words for percentage `pct`, at least 1 when `n_words > 0`."""
    if n_words <= 0:
        return 0
    return min(n_words, max(1, int(round(pct * n_words))))


def pct_label(pct: float) -> str:
    return f"{int(round(pct * 100))}%"


def build_perturbed_text(words: Sequence[dict], selected_indices: Iterable[int], mode: str) -> str:
    """Build text for comprehensiveness (delete selected) or sufficiency (keep only selected)."""
    sel = set(selected_indices)
    if mode == "comprehensiveness":
        kept = [words[i]["word"] for i in range(len(words)) if i not in sel]
    elif mode == "sufficiency":
        kept = [words[i]["word"] for i in range(len(words)) if i in sel]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return " ".join(kept)


def sample_random_indices(n_words: int, k: int, seed: int, post_id: str, repeat: int) -> List[int]:
    """Deterministically sample `k` unique indices from `[0, n_words)`."""
    if k <= 0 or n_words <= 0:
        return []
    k = min(k, n_words)
    digest = hashlib.sha256(f"{seed}|{post_id}|{k}|{repeat}".encode("utf-8")).digest()
    sub_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(sub_seed)
    chosen = rng.choice(n_words, size=k, replace=False)
    return sorted(int(x) for x in chosen)


def _ci95(samples: np.ndarray) -> List[float]:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def _bootstrap_mean(arr: np.ndarray, idx: np.ndarray) -> dict:
    boot = arr[idx].mean(axis=1)
    return {"mean": float(arr.mean()), "ci95": _ci95(boot)}


def _bootstrap_paired_diff(arr_a: np.ndarray, arr_b: np.ndarray, idx: np.ndarray) -> dict:
    diff = arr_a - arr_b
    boot = arr_a[idx].mean(axis=1) - arr_b[idx].mean(axis=1)
    ci = _ci95(boot)
    return {
        "mean": float(diff.mean()),
        "ci95": ci,
        "ci_excludes_zero": bool(ci[0] > 0.0 or ci[1] < 0.0),
    }


def _summarize_faithfulness_group(
    recs: List[dict],
    pcts: Sequence[float],
    n_bootstrap: int,
    seed: int,
) -> dict:
    n = len(recs)
    if n == 0:
        return {"n": 0, "by_k": {}}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))

    by_k = {}
    for pct in pcts:
        key = pct_label(pct)
        by_k[key] = {}
        for mode in ("comprehensiveness", "sufficiency"):
            top_drop = np.asarray([r["faithfulness"][key][mode]["top_drop"] for r in recs], dtype=float)
            top_flip = np.asarray([r["faithfulness"][key][mode]["top_flip"] for r in recs], dtype=float)
            rand_drop = np.asarray([r["faithfulness"][key][mode]["rand_drop"] for r in recs], dtype=float)
            rand_flip = np.asarray([r["faithfulness"][key][mode]["rand_flip"] for r in recs], dtype=float)
            by_k[key][mode] = {
                "top": {
                    "drop": _bootstrap_mean(top_drop, idx),
                    "flip_rate": _bootstrap_mean(top_flip, idx),
                },
                "random": {
                    "drop": _bootstrap_mean(rand_drop, idx),
                    "flip_rate": _bootstrap_mean(rand_flip, idx),
                },
                "paired_diff_top_minus_random": {
                    "drop": _bootstrap_paired_diff(top_drop, rand_drop, idx),
                    "flip_rate": _bootstrap_paired_diff(top_flip, rand_flip, idx),
                },
            }
    return {"n": n, "by_k": by_k}


def summarize_faithfulness(
    recs: List[dict],
    pcts: Sequence[float] = PCT_LEVELS,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Summarize comprehensiveness and sufficiency separately by predicted class and overall."""
    valid = [r for r in recs if r.get("faithfulness") is not None]
    pred_nc = [r for r in valid if int(r["pred_label"]) == 0]
    pred_cr = [r for r in valid if int(r["pred_label"]) == 1]
    return {
        "n_evaluated": len(valid),
        "n_skipped_empty": len(recs) - len(valid),
        "pred_not_credible": _summarize_faithfulness_group(pred_nc, pcts, n_bootstrap, seed),
        "pred_credible": _summarize_faithfulness_group(pred_cr, pcts, n_bootstrap, seed),
        "overall": _summarize_faithfulness_group(valid, pcts, n_bootstrap, seed),
    }


def top_words_not_credible(recs: List[dict], top_k: int = 20, min_df: int = 5) -> dict:
    """Summed L1-normalized attribution toward not_credible, dropping @mentions and URLs."""
    s = defaultdict(float)
    df = defaultdict(int)
    dropped_mentions_urls = 0
    for r in recs:
        words = r["words"]
        raw_by_norm = defaultdict(float)
        all_norms = defaultdict(float)
        for x in words:
            all_norms[x["norm"]] += float(x["attr"])
        z = sum(abs(v) for v in all_norms.values()) or 1.0
        for x in words:
            if is_mention_or_url(x["word"]):
                dropped_mentions_urls += 1
                continue
            raw_by_norm[x["norm"]] += float(x["attr"])
        for norm, val in raw_by_norm.items():
            s[norm] += val / z
            df[norm] += 1

    rows = [
        {
            "word": k,
            "sum_attr": float(s[k]),
            "mean_attr": float(s[k] / df[k]),
            "doc_freq": int(df[k]),
        }
        for k in s
        if df[k] >= min_df and s[k] > 0.0
    ]
    rows.sort(key=lambda r: (-r["sum_attr"], r["word"]))
    return {
        "n_posts": len(recs),
        "min_df": min_df,
        "top_k": top_k,
        "dropped_mention_or_url_occurrences": dropped_mentions_urls,
        "toward_not_credible": rows[:top_k],
    }


def summarize_category_enrichment(
    recs: List[dict],
    texts_by_id: Dict[str, str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Share of |attr| divided by share of words per T07 category (+ 'other') with bootstrap CI."""
    n_posts = len(recs)
    cat_to_idx = {c: i for i, c in enumerate(ALL_CATEGORIES)}
    a_abs = np.zeros((n_posts, len(ALL_CATEGORIES)), dtype=float)
    a_signed = np.zeros((n_posts, len(ALL_CATEGORIES)), dtype=float)
    w_cnt = np.zeros((n_posts, len(ALL_CATEGORIES)), dtype=float)

    for i, r in enumerate(recs):
        cats = r.get("categories")
        if cats is None:
            if texts_by_id is None or r["post_id"] not in texts_by_id:
                raise ValueError("categories missing and texts_by_id unavailable")
            cats = categorize_ig_words(texts_by_id[r["post_id"]], r["words"])
        for w_obj, cat in zip(r["words"], cats):
            j = cat_to_idx[cat]
            attr = float(w_obj["attr"])
            a_abs[i, j] += abs(attr)
            a_signed[i, j] += attr
            w_cnt[i, j] += 1.0

    tot_abs_per_post = a_abs.sum(axis=1)
    tot_w_per_post = w_cnt.sum(axis=1)
    tot_abs = float(tot_abs_per_post.sum())
    tot_w = int(tot_w_per_post.sum())

    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n_posts, size=(n_bootstrap, n_posts)) if n_posts else np.zeros((1, 0), dtype=int)
    boot_tot_abs = tot_abs_per_post[b_idx].sum(axis=1) if n_posts else np.zeros(1)
    boot_tot_w = tot_w_per_post[b_idx].sum(axis=1) if n_posts else np.zeros(1)

    out = {}
    for j, cat in enumerate(ALL_CATEGORIES):
        c_abs = float(a_abs[:, j].sum())
        c_sig = float(a_signed[:, j].sum())
        c_w = int(w_cnt[:, j].sum())
        share_attr = c_abs / tot_abs if tot_abs > 0 else 0.0
        share_words = c_w / tot_w if tot_w > 0 else 0.0
        enrichment = share_attr / share_words if share_words > 0 else None
        signed_mean = c_sig / c_w if c_w > 0 else None

        if n_posts > 0:
            b_c_abs = a_abs[:, j][b_idx].sum(axis=1)
            b_c_sig = a_signed[:, j][b_idx].sum(axis=1)
            b_c_w = w_cnt[:, j][b_idx].sum(axis=1)

            b_share_attr = np.where(boot_tot_abs > 0, b_c_abs / np.where(boot_tot_abs > 0, boot_tot_abs, 1.0), 0.0)
            b_share_words = np.where(boot_tot_w > 0, b_c_w / np.where(boot_tot_w > 0, boot_tot_w, 1.0), 0.0)
            valid_ratio = b_share_words > 0
            enrichment_ci = _ci95(b_share_attr[valid_ratio] / b_share_words[valid_ratio]) if valid_ratio.any() else None
            valid_w = b_c_w > 0
            signed_ci = _ci95(b_c_sig[valid_w] / b_c_w[valid_w]) if valid_w.any() else None
            share_attr_ci = _ci95(b_share_attr)
            share_words_ci = _ci95(b_share_words)
        else:
            enrichment_ci = signed_ci = share_attr_ci = share_words_ci = None

        out[cat] = {
            "word_count": c_w,
            "post_freq": int((w_cnt[:, j] > 0).sum()),
            "share_of_abs_attr": share_attr,
            "share_of_abs_attr_ci95": share_attr_ci,
            "share_of_words": share_words,
            "share_of_words_ci95": share_words_ci,
            "enrichment": enrichment,
            "enrichment_ci95": enrichment_ci,
            "signed_mean_attr": signed_mean,
            "signed_mean_attr_ci95": signed_ci,
        }
    return out


def _summarize_name_slice(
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

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))

    p_orig = np.asarray([r["p_nc_orig"] for r in recs], dtype=float)
    pred_orig = np.asarray([r["pred_orig"] for r in recs], dtype=int)

    for cond in ("mask", "swap"):
        p_pert = np.asarray([r[f"p_nc_{cond}"] for r in recs], dtype=float)
        pred_pert = np.asarray([r[f"pred_{cond}"] for r in recs], dtype=int)

        flipped = (pred_pert != pred_orig).astype(float)
        flip_to_nc = ((pred_orig == 1) & (pred_pert == 0)).astype(float)
        flip_to_cr = ((pred_orig == 0) & (pred_pert == 1)).astype(float)
        net_flip_nc = flip_to_nc - flip_to_cr
        delta_p_nc = p_pert - p_orig
        abs_delta_p_nc = np.abs(delta_p_nc)

        out[cond] = {
            "flip_rate": _bootstrap_mean(flipped, idx),
            "flip_to_not_credible": _bootstrap_mean(flip_to_nc, idx),
            "flip_to_credible": _bootstrap_mean(flip_to_cr, idx),
            "net_flip_toward_not_credible": _bootstrap_mean(net_flip_nc, idx),
            "mean_change_p_not_credible": _bootstrap_mean(delta_p_nc, idx),
            "mean_abs_change_p_not_credible": _bootstrap_mean(abs_delta_p_nc, idx),
        }
    return out


def summarize_name_swap(
    swap_recs: List[dict],
    n_total_posts: int,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Summarize name mask (5a) and swap (5b) perturbations overall and per candidate."""
    overall = _summarize_name_slice(swap_recs, n_bootstrap, seed, include_too_small=False)
    per_candidate = {}
    for cand in CANDIDATE_ORDER:
        sub = [r for r in swap_recs if cand in r["candidates_in_trunc"]]
        per_candidate[cand] = _summarize_name_slice(sub, n_bootstrap, seed, include_too_small=True)
    return {
        "n_total_posts": n_total_posts,
        "n_matched_in_truncated": len(swap_recs),
        "overall": overall,
        "per_candidate": per_candidate,
    }
