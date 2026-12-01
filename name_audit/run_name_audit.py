"""Name-swap audit and Integrated Gradients word-category analysis on the internal test split.

    python name_audit/run_name_audit.py --csv data/processed/test.csv --out-dir results/name_audit

Reuses `src/interpret.py` model loading, label mapping, max_length, and IG attribution
and matches `src/evaluate_external.py` batched inference preprocessing. No training, no SHAP.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import interpret
from text_ops import (
    CANDIDATE_ALIASES,
    CANDIDATE_ORDER,
    CATEGORIES,
    NEWS_OUTLET_OR_WIRE_TERMS,
    SWAP_TARGET,
    apply_control,
    apply_mask,
    apply_swap,
    categorize_words,
    find_candidate_matches,
    truncated_char_end,
)


def _dump_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _snippet(text: str, start: int, end: int, pad: int = 35) -> str:
    lo = max(0, start - pad)
    hi = min(len(text), end + pad)
    s = text[lo:hi].replace("\n", " ")
    return ("..." if lo > 0 else "") + s + ("..." if hi < len(text) else "")


def compute_match_counts(df: pd.DataFrame, max_samples: int = 20) -> tuple[dict, list]:
    """Count full-text candidate matches and collect up to 20 sample matches per name."""
    per_cand_articles = {c: 0 for c in CANDIDATE_ORDER}
    per_cand_mentions = {c: 0 for c in CANDIDATE_ORDER}
    samples = {c: [] for c in CANDIDATE_ORDER}
    seen_art_for_sample = {c: set() for c in CANDIDATE_ORDER}
    any_match_articles = 0

    all_matches = []
    for pid, text in zip(df["id"].astype(str), df["text"].astype(str)):
        ms = find_candidate_matches(text)
        all_matches.append(ms)
        if ms:
            any_match_articles += 1
        by_c = {c: [m for m in ms if m.candidate == c] for c in CANDIDATE_ORDER}
        for c, cms in by_c.items():
            if not cms:
                continue
            per_cand_articles[c] += 1
            per_cand_mentions[c] += len(cms)
            if len(samples[c]) < max_samples and pid not in seen_art_for_sample[c]:
                m0 = cms[0]
                samples[c].append({"id": pid, "alias": m0.text, "snippet": _snippet(text, m0.start, m0.end)})
                seen_art_for_sample[c].add(pid)

    # Top up sample lists (< 20 articles) with additional mentions from already-seen articles.
    for pid, text, ms in zip(df["id"].astype(str), df["text"].astype(str), all_matches):
        for m in ms:
            c = m.candidate
            if len(samples[c]) >= max_samples:
                continue
            entry = {"id": pid, "alias": m.text, "snippet": _snippet(text, m.start, m.end)}
            if entry not in samples[c]:
                samples[c].append(entry)

    return {
        "n_articles_total": int(len(df)),
        "n_articles_any_match_full_text": int(any_match_articles),
        "per_candidate_full_text": {
            c: {
                "aliases": list(CANDIDATE_ALIASES[c]) + (["sara (before Duterte)"] if c == "duterte" else []),
                "n_articles": int(per_cand_articles[c]),
                "n_mentions": int(per_cand_mentions[c]),
            }
            for c in CANDIDATE_ORDER
        },
        "samples_per_candidate": samples,
        "news_outlet_or_wire_terms": list(NEWS_OUTLET_OR_WIRE_TERMS),
    }, all_matches


def score_texts(tok, model, texts: list[str], nc: int, cr: int, max_length: int, batch_size: int = 32) -> tuple[list[float], list[int]]:
    """Batched evaluation matching src/evaluate_external.py preprocessing (truncation=True, max_length=128)."""
    p_nc_out, pred_out = [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(
                texts[i : i + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(interpret.DEV)
            probs = torch.softmax(model(**batch).logits.float(), -1).cpu()
            argmax = probs.argmax(1).tolist()
            p_nc_out.extend(float(x) for x in probs[:, nc].tolist())
            # Canonical label convention: 0 = not_credible, 1 = credible.
            pred_out.extend(0 if a == nc else 1 for a in argmax)
    return p_nc_out, pred_out


def _ci95(samples: np.ndarray) -> list[float]:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def _summarize_metric(arr: np.ndarray, idx: np.ndarray) -> dict:
    boot = arr[idx].mean(axis=1)
    return {"mean": float(arr.mean()), "ci95": _ci95(boot)}


def _summarize_diff(arr_a: np.ndarray, arr_b: np.ndarray, idx: np.ndarray) -> dict:
    diff = arr_a - arr_b
    boot = arr_a[idx].mean(axis=1) - arr_b[idx].mean(axis=1)
    ci = _ci95(boot)
    return {"mean": float(diff.mean()), "ci95": ci, "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}


def _per_article_arrays(
    y_true: np.ndarray,
    p_orig: np.ndarray,
    pred_orig: np.ndarray,
    p_cond_list: list[np.ndarray],
    pred_cond_list: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Build per-article metric arrays (averaged across repeats when len > 1, e.g. control x5)."""
    r = len(p_cond_list)
    flipped = np.mean([(pc != pred_orig).astype(float) for pc in pred_cond_list], axis=0)
    flip_to_nc = np.mean([((pred_orig == 1) & (pc == 0)).astype(float) for pc in pred_cond_list], axis=0)
    flip_to_cr = np.mean([((pred_orig == 0) & (pc == 1)).astype(float) for pc in pred_cond_list], axis=0)
    abs_dp = np.mean([np.abs(pp - p_orig) for pp in p_cond_list], axis=0)
    signed_dp = np.mean([pp - p_orig for pp in p_cond_list], axis=0)
    acc_before = (pred_orig == y_true).astype(float)
    acc_after = np.mean([(pc == y_true).astype(float) for pc in pred_cond_list], axis=0)
    acc_delta = acc_after - acc_before
    assert r >= 1
    return {
        "share_flipped": flipped,
        "share_flipped_to_not_credible": flip_to_nc,
        "share_flipped_to_credible": flip_to_cr,
        "net_flip_toward_not_credible": flip_to_nc - flip_to_cr,
        "mean_abs_delta_p_nc": abs_dp,
        "mean_signed_delta_p_nc": signed_dp,
        "accuracy_before": acc_before,
        "accuracy_after": acc_after,
        "accuracy_delta": acc_delta,
    }


def _summarize_subset(
    mask_slice: np.ndarray,
    arrays_by_cond: dict[str, dict[str, np.ndarray]],
    n_bootstrap: int,
    seed: int,
    include_too_small: bool = False,
) -> dict:
    n = int(mask_slice.sum())
    out = {"n": n}
    if include_too_small:
        out["too_small"] = bool(n < 30)
    if n == 0:
        return out
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))

    sub = {cond: {k: v[mask_slice] for k, v in arrs.items()} for cond, arrs in arrays_by_cond.items()}
    for cond, arrs in sub.items():
        out[cond] = {k: _summarize_metric(v, idx) for k, v in arrs.items()}

    diff_keys = [
        "share_flipped",
        "share_flipped_to_not_credible",
        "share_flipped_to_credible",
        "net_flip_toward_not_credible",
        "mean_abs_delta_p_nc",
        "mean_signed_delta_p_nc",
        "accuracy_after",
        "accuracy_delta",
    ]
    out["paired_diff"] = {}
    for cond in ("mask", "swap"):
        out["paired_diff"][f"{cond}_minus_control"] = {
            k: _summarize_diff(sub[cond][k], sub["control"][k], idx) for k in diff_keys
        }
    return out


def _load_or_score_condition(
    cache_path: Path,
    model_name: str,
    cond_name: str,
    ids: list[str],
    texts: list[str],
    tok,
    model,
    nc: int,
    cr: int,
    batch_size: int,
    resume: bool,
    extra_meta: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if resume and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("model") == model_name
            and cached.get("condition") == cond_name
            and cached.get("max_length") == interpret.MAXLEN
            and cached.get("ids") == ids
        ):
            print(f"[{model_name}] resumed {cond_name} from {cache_path.name}", file=sys.stderr)
            return np.asarray(cached["p_nc"], dtype=float), np.asarray(cached["pred_label"], dtype=int)

    p_nc, pred = score_texts(tok, model, texts, nc, cr, max_length=interpret.MAXLEN, batch_size=batch_size)
    payload = {
        "model": model_name,
        "condition": cond_name,
        "max_length": interpret.MAXLEN,
        "n": len(ids),
        "ids": ids,
        "p_nc": p_nc,
        "pred_label": pred,
    }
    if extra_meta:
        payload.update(extra_meta)
    _dump_json(payload, cache_path)
    return np.asarray(p_nc, dtype=float), np.asarray(pred, dtype=int)


def run_perturb_audit(
    df: pd.DataFrame,
    all_full_matches: list,
    models_loaded: dict,
    out_dir: Path,
    seed: int,
    control_repeats: int,
    n_bootstrap: int,
    batch_size: int,
    resume: bool,
) -> dict:
    """Run mask, swap, and 5x control perturbation conditions per model."""
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "max_length": interpret.MAXLEN,
            "seed": seed,
            "control_repeats": control_repeats,
            "n_bootstrap": n_bootstrap,
            "candidate_order": CANDIDATE_ORDER,
            "swap_map": SWAP_TARGET,
            "label_convention": {"not_credible": 0, "credible": 1},
            "device": interpret.DEV,
        },
        "models": {},
    }

    texts_all = df["text"].astype(str).tolist()
    ids_all = df["id"].astype(str).tolist()
    labels_all = df["label"].astype(int).tolist()

    for m_name, (tok, model, m_path) in models_loaded.items():
        nc, cr = interpret.label_index(model)
        trunc_ends = [truncated_char_end(tok, t, interpret.MAXLEN) for t in texts_all]
        trunc_matches = [
            [m for m in ms if m.start < tend] for ms, tend in zip(all_full_matches, trunc_ends)
        ]

        keep_indices = [i for i, tms in enumerate(trunc_matches) if len(tms) > 0]
        per_cand_trunc = {
            c: {
                "n_articles": int(sum(any(m.candidate == c for m in trunc_matches[i]) for i in keep_indices)),
                "n_mentions": int(sum(sum(m.candidate == c for m in trunc_matches[i]) for i in keep_indices)),
            }
            for c in CANDIDATE_ORDER
        }

        if not keep_indices:
            result["models"][m_name] = {
                "model_path": m_path,
                "n_matched_in_truncated": 0,
                "per_candidate_truncated_counts": per_cand_trunc,
                "overall": {"n": 0},
                "per_candidate": {c: {"n": 0, "too_small": True} for c in CANDIDATE_ORDER},
            }
            continue

        sub_ids = [ids_all[i] for i in keep_indices]
        sub_y = np.asarray([labels_all[i] for i in keep_indices], dtype=int)
        sub_texts = [texts_all[i] for i in keep_indices]
        sub_full_ms = [all_full_matches[i] for i in keep_indices]
        sub_trunc_ms = [trunc_matches[i] for i in keep_indices]
        sub_tends = [trunc_ends[i] for i in keep_indices]

        mask_texts = [apply_mask(t, ms) for t, ms in zip(sub_texts, sub_full_ms)]
        swap_texts = [apply_swap(t, ms) for t, ms in zip(sub_texts, sub_full_ms)]

        p_orig, pred_orig = _load_or_score_condition(
            cache_dir / f"perturb_{m_name}_orig.json", m_name, "orig", sub_ids, sub_texts, tok, model, nc, cr, batch_size, resume
        )
        p_mask, pred_mask = _load_or_score_condition(
            cache_dir / f"perturb_{m_name}_mask.json", m_name, "mask", sub_ids, mask_texts, tok, model, nc, cr, batch_size, resume
        )
        p_swap, pred_swap = _load_or_score_condition(
            cache_dir / f"perturb_{m_name}_swap.json", m_name, "swap", sub_ids, swap_texts, tok, model, nc, cr, batch_size, resume
        )

        p_ctrls, pred_ctrls = [], []
        shortage_counts = []
        for rep in range(control_repeats):
            rng = np.random.default_rng(seed + rep)
            ctrl_texts, reqs, reps = [], [], []
            for t, tms, fms, tend in zip(sub_texts, sub_trunc_ms, sub_full_ms, sub_tends):
                ct, k_req, k_rep = apply_control(t, tms, fms, rng, max_char_end=tend)
                ctrl_texts.append(ct)
                reqs.append(k_req)
                reps.append(k_rep)
            shortages = int(sum(rp < rq for rq, rp in zip(reqs, reps)))
            shortage_counts.append(shortages)
            p_c, pred_c = _load_or_score_condition(
                cache_dir / f"perturb_{m_name}_control_{rep}.json",
                m_name,
                f"control_{rep}",
                sub_ids,
                ctrl_texts,
                tok,
                model,
                nc,
                cr,
                batch_size,
                resume,
                extra_meta={"seed": seed + rep, "shortage_articles": shortages},
            )
            p_ctrls.append(p_c)
            pred_ctrls.append(pred_c)

        arrays_by_cond = {
            "mask": _per_article_arrays(sub_y, p_orig, pred_orig, [p_mask], [pred_mask]),
            "swap": _per_article_arrays(sub_y, p_orig, pred_orig, [p_swap], [pred_swap]),
            "control": _per_article_arrays(sub_y, p_orig, pred_orig, p_ctrls, pred_ctrls),
        }

        all_true_mask = np.ones(len(keep_indices), dtype=bool)
        overall = _summarize_subset(all_true_mask, arrays_by_cond, n_bootstrap, seed, include_too_small=False)
        per_cand = {}
        for c in CANDIDATE_ORDER:
            cmask = np.asarray([any(m.candidate == c for m in tms) for tms in sub_trunc_ms], dtype=bool)
            per_cand[c] = _summarize_subset(cmask, arrays_by_cond, n_bootstrap, seed, include_too_small=True)

        result["models"][m_name] = {
            "model_path": m_path,
            "n_matched_in_truncated": len(keep_indices),
            "control_shortage_articles_per_repeat": shortage_counts,
            "per_candidate_truncated_counts": per_cand_trunc,
            "overall": overall,
            "per_candidate": per_cand,
        }
        print(f"[{m_name}] perturbation audit done (n={len(keep_indices)})", file=sys.stderr)
    return result


def stratified_ig_sample(df: pd.DataFrame, per_label: int, seed: int) -> pd.DataFrame:
    """Stratified sample of `per_label` rows per label (0 and 1) with deterministic order."""
    parts = []
    for lbl in (0, 1):
        grp = df[df["label"] == lbl]
        take = min(per_label, len(grp))
        parts.append(grp.sample(n=take, random_state=seed))
    return pd.concat(parts).sort_index().reset_index(drop=True)


def run_ig_categories(
    df: pd.DataFrame,
    models_loaded: dict,
    out_dir: Path,
    seed: int,
    ig_per_label: int,
    n_bootstrap: int,
    n_steps: int,
    max_steps: int,
    tol: float,
    internal_batch_size: int,
    resume: bool,
) -> dict:
    """Compute IG category shares, ratio, signed mean, and completeness across 600 stratified articles."""
    sample_df = stratified_ig_sample(df, ig_per_label, seed)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = sample_df["id"].astype(str).tolist()
    sample_texts = sample_df["text"].astype(str).tolist()
    sample_labels = sample_df["label"].astype(int).tolist()

    out = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_sample": len(sample_df),
            "label_counts": {str(k): int(v) for k, v in sample_df["label"].value_counts().to_dict().items()},
            "ig_per_label_requested": ig_per_label,
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "max_length": interpret.MAXLEN,
            "n_steps": n_steps,
            "max_steps": max_steps,
            "tol": tol,
            "categories": list(CATEGORIES),
            "news_outlet_or_wire_terms": list(NEWS_OUTLET_OR_WIRE_TERMS),
            "device": interpret.DEV,
        },
        "models": {},
    }

    for m_name, (tok, model, m_path) in models_loaded.items():
        cache_file = cache_dir / f"ig_{m_name}.jsonl"
        cached_by_id = {}
        if resume and cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    cached_by_id[str(rec["id"])] = rec
            print(f"[{m_name}] IG resumed {len(cached_by_id)}/{len(sample_df)} from {cache_file.name}", file=sys.stderr)
        elif cache_file.exists() and not resume:
            cache_file.unlink()

        recs = []
        with cache_file.open("a", encoding="utf-8") as fh:
            for idx_row, (pid, text, y) in enumerate(zip(sample_ids, sample_texts, sample_labels)):
                if pid in cached_by_id:
                    recs.append(cached_by_id[pid])
                    continue
                r = interpret.explain(
                    tok,
                    model,
                    text,
                    n_steps=n_steps,
                    internal_batch_size=internal_batch_size,
                    tol=tol,
                    max_steps=max_steps,
                )
                cats = categorize_words(text, r["words"])
                entry = {
                    "id": pid,
                    "label": y,
                    "pred_label": r["pred_label"],
                    "completeness": r["completeness"],
                    "words": r["words"],
                    "categories": cats,
                }
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()
                recs.append(entry)
                if (idx_row + 1) % 50 == 0:
                    print(f"[{m_name}] IG {idx_row + 1}/{len(sample_df)}", file=sys.stderr)

        n_art = len(recs)
        cat_to_idx = {c: i for i, c in enumerate(CATEGORIES)}
        a_abs = np.zeros((n_art, len(CATEGORIES)), dtype=float)
        a_signed = np.zeros((n_art, len(CATEGORIES)), dtype=float)
        w_cnt = np.zeros((n_art, len(CATEGORIES)), dtype=float)

        for i, rec in enumerate(recs):
            for w_obj, cat in zip(rec["words"], rec["categories"]):
                j = cat_to_idx[cat]
                attr = float(w_obj["attr"])
                a_abs[i, j] += abs(attr)
                a_signed[i, j] += attr
                w_cnt[i, j] += 1.0

        tot_abs_per_art = a_abs.sum(axis=1)
        tot_w_per_art = w_cnt.sum(axis=1)

        rng = np.random.default_rng(seed)
        b_idx = rng.integers(0, n_art, size=(n_bootstrap, n_art)) if n_art else np.zeros((1, 0), dtype=int)

        boot_tot_abs = tot_abs_per_art[b_idx].sum(axis=1) if n_art else np.zeros(1)
        boot_tot_w = tot_w_per_art[b_idx].sum(axis=1) if n_art else np.zeros(1)

        cat_summary = {}
        for j, c in enumerate(CATEGORIES):
            c_abs = float(a_abs[:, j].sum())
            c_signed = float(a_signed[:, j].sum())
            c_w = int(w_cnt[:, j].sum())
            tot_abs = float(tot_abs_per_art.sum())
            tot_w = int(tot_w_per_art.sum())

            share_attr = c_abs / tot_abs if tot_abs > 0 else 0.0
            share_words = c_w / tot_w if tot_w > 0 else 0.0
            ratio = share_attr / share_words if share_words > 0 else None
            signed_mean = c_signed / c_w if c_w > 0 else None

            if n_art > 0:
                b_c_abs = a_abs[:, j][b_idx].sum(axis=1)
                b_c_sig = a_signed[:, j][b_idx].sum(axis=1)
                b_c_w = w_cnt[:, j][b_idx].sum(axis=1)

                b_share_attr = np.where(boot_tot_abs > 0, b_c_abs / np.where(boot_tot_abs > 0, boot_tot_abs, 1.0), 0.0)
                b_share_words = np.where(boot_tot_w > 0, b_c_w / np.where(boot_tot_w > 0, boot_tot_w, 1.0), 0.0)

                valid_ratio = b_share_words > 0
                ratio_ci = _ci95(b_share_attr[valid_ratio] / b_share_words[valid_ratio]) if valid_ratio.any() else None

                valid_w = b_c_w > 0
                signed_ci = _ci95(b_c_sig[valid_w] / b_c_w[valid_w]) if valid_w.any() else None

                share_attr_ci = _ci95(b_share_attr)
                share_words_ci = _ci95(b_share_words)
            else:
                share_attr_ci = share_words_ci = ratio_ci = signed_ci = None

            cat_summary[c] = {
                "word_count": c_w,
                "article_freq": int((w_cnt[:, j] > 0).sum()),
                "share_of_abs_attr": share_attr,
                "share_of_abs_attr_ci95": share_attr_ci,
                "share_of_words": share_words,
                "share_of_words_ci95": share_words_ci,
                "ratio": ratio,
                "ratio_ci95": ratio_ci,
                "signed_mean_attr": signed_mean,
                "signed_mean_attr_ci95": signed_ci,
            }

        comp = interpret.completeness_summary(recs, tol=tol)
        comp["unconverged_count"] = int(sum(1 for r in recs if not r["completeness"]["converged"]))
        out["models"][m_name] = {
            "model_path": m_path,
            "completeness": comp,
            "categories": cat_summary,
        }
        print(
            f"[{m_name}] IG categories done (unconverged={comp['unconverged_count']}/{comp['n']})",
            file=sys.stderr,
        )
    return out


def _fmt_ci(stat: dict | None, digits: int = 4) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    lo, hi = stat["ci95"]
    return f"{stat['mean']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_val_ci(val: float | None, ci: list[float] | None, digits: int = 4) -> str:
    if val is None or ci is None:
        return "n/a"
    return f"{val:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def build_summary_markdown(match_counts: dict | None, perturb: dict | None, ig_cats: dict | None) -> str:
    """Build concise Markdown summary tables covering all completed audit parts."""
    lines = ["# Name-Swap Audit & IG Word Categories (Internal Test Set)", ""]

    if match_counts:
        lines.extend([
            "## 1. Candidate Name Matches (Full Text)",
            "",
            f"Total articles: {match_counts['n_articles_total']}; articles with >=1 candidate match: {match_counts['n_articles_any_match_full_text']}.",
            "",
            "| Candidate | Aliases | Articles matched | Total mentions |",
            "|---|---|---:|---:|",
        ])
        for c in CANDIDATE_ORDER:
            info = match_counts["per_candidate_full_text"][c]
            lines.append(f"| {c} | {', '.join(info['aliases'])} | {info['n_articles']} | {info['n_mentions']} |")
        lines.append("")

    if perturb:
        lines.extend(["## 2. Name Perturbation Audit (Articles Matched Inside 128-Token Input)", ""])
        lines.extend([
            "| Model | Condition | n | Flip share [95% CI] | Flip -> NC | Flip -> Cred | Mean |dP(NC)| [95% CI] | Mean dP(NC) [95% CI] | Acc before | Acc after [95% CI] |",
            "|---|---|---:|---|---:|---:|---|---|---:|---|",
        ])
        for m_name, m_data in perturb["models"].items():
            ov = m_data["overall"]
            if ov["n"] == 0:
                lines.append(f"| {m_name} | - | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            for cond in ("mask", "swap", "control"):
                cd = ov[cond]
                lines.append(
                    f"| {m_name} | {cond} | {ov['n']} | {_fmt_ci(cd['share_flipped'])} | "
                    f"{cd['share_flipped_to_not_credible']['mean']:.4f} | {cd['share_flipped_to_credible']['mean']:.4f} | "
                    f"{_fmt_ci(cd['mean_abs_delta_p_nc'])} | {_fmt_ci(cd['mean_signed_delta_p_nc'])} | "
                    f"{cd['accuracy_before']['mean']:.4f} | {_fmt_ci(cd['accuracy_after'])} |"
                )
            for diff_key in ("mask_minus_control", "swap_minus_control"):
                dd = ov["paired_diff"][diff_key]
                lines.append(
                    f"| {m_name} | {diff_key} | {ov['n']} | {_fmt_ci(dd['share_flipped'])} | "
                    f"{dd['share_flipped_to_not_credible']['mean']:+.4f} | {dd['share_flipped_to_credible']['mean']:+.4f} | "
                    f"{_fmt_ci(dd['mean_abs_delta_p_nc'])} | {_fmt_ci(dd['mean_signed_delta_p_nc'])} | "
                    f"- | {_fmt_ci(dd['accuracy_after'])} |"
                )
        lines.extend(["", "### Per-Candidate Breakdown (Mask vs Control & Swap vs Control)", ""])
        lines.extend([
            "| Model | Candidate | n | Note | Mask flip | Swap flip | Ctrl flip | Mask-Ctrl |dP| [95% CI] | Swap-Ctrl |dP| [95% CI] |",
            "|---|---|---:|---|---:|---:|---:|---|---|",
        ])
        for m_name, m_data in perturb["models"].items():
            for c in CANDIDATE_ORDER:
                cd = m_data["per_candidate"][c]
                if cd["n"] == 0:
                    lines.append(f"| {m_name} | {c} | 0 | n < 30 (too small) | n/a | n/a | n/a | n/a | n/a |")
                    continue
                note = "n < 30 (too small)" if cd["too_small"] else "ok"
                lines.append(
                    f"| {m_name} | {c} | {cd['n']} | {note} | "
                    f"{cd['mask']['share_flipped']['mean']:.4f} | {cd['swap']['share_flipped']['mean']:.4f} | "
                    f"{cd['control']['share_flipped']['mean']:.4f} | "
                    f"{_fmt_ci(cd['paired_diff']['mask_minus_control']['mean_abs_delta_p_nc'])} | "
                    f"{_fmt_ci(cd['paired_diff']['swap_minus_control']['mean_abs_delta_p_nc'])} |"
                )
        lines.append("")

    if ig_cats:
        meta = ig_cats["meta"]
        lines.extend([
            "## 3. Integrated Gradients Word Categories (Stratified Sample)",
            "",
            f"Sample size: {meta['n_sample']} (label counts: {meta['label_counts']}), bootstrap resamples: {meta['n_bootstrap']}.",
            "",
            f"`news_outlet_or_wire` list ({len(meta['news_outlet_or_wire_terms'])} terms): {', '.join(meta['news_outlet_or_wire_terms'])}.",
            "",
            "| Model | Category | Words | Share of |attr| [95% CI] | Share of words [95% CI] | Ratio [95% CI] | Signed mean attr [95% CI] |",
            "|---|---|---:|---|---|---|---|",
        ])
        for m_name, m_data in ig_cats["models"].items():
            for c in CATEGORIES:
                d = m_data["categories"][c]
                lines.append(
                    f"| {m_name} | {c} | {d['word_count']} | "
                    f"{_fmt_val_ci(d['share_of_abs_attr'], d['share_of_abs_attr_ci95'])} | "
                    f"{_fmt_val_ci(d['share_of_words'], d['share_of_words_ci95'])} | "
                    f"{_fmt_val_ci(d['ratio'], d['ratio_ci95'], digits=3)} | "
                    f"{_fmt_val_ci(d['signed_mean_attr'], d['signed_mean_attr_ci95'], digits=5)} |"
                )
        lines.extend(["", "### IG Completeness Check", ""])
        lines.extend(["| Model | n | Mean rel error | Median rel error | Max rel error | Share within tol | Unconverged |", "|---|---:|---:|---:|---:|---:|---:|"])
        for m_name, m_data in ig_cats["models"].items():
            cp = m_data["completeness"]
            tol_key = f"share_within_{cp.get('tolerance', 0.05)}"
            lines.append(
                f"| {m_name} | {cp['n']} | {cp.get('rel_error_mean', 0.0):.5f} | {cp.get('rel_error_median', 0.0):.5f} | "
                f"{cp.get('rel_error_max', 0.0):.5f} | {cp.get(tol_key, 0.0):.4f} | {cp['unconverged_count']} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(ROOT / "data" / "processed" / "test.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "name_audit"))
    ap.add_argument("--models", nargs="+", default=interpret.NAMES, choices=interpret.NAMES)
    ap.add_argument("--model-dir", nargs="*", default=[], help="override: name=path")
    ap.add_argument("--mode", default="all", choices=["all", "perturb", "ig"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--control-repeats", type=int, default=5)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--ig-per-label", type=int, default=300)
    ap.add_argument("--n-steps", type=int, default=interpret.DEFAULT_STEPS)
    ap.add_argument("--max-steps", type=int, default=interpret.MAX_STEPS)
    ap.add_argument("--tol", type=float, default=interpret.TOL)
    ap.add_argument("--internal-batch-size", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-rows", type=int, default=0, help="optional row cap for dry runs (0 = all)")
    ap.add_argument("--no-resume", action="store_true", help="ignore cached per-model/condition files")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = not args.no_resume

    df = pd.read_csv(args.csv)
    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    overrides = dict(x.split("=", 1) for x in args.model_dir)
    models_loaded = {m: interpret.load(m, overrides) for m in args.models}

    match_counts, all_full_matches = compute_match_counts(df)
    _dump_json(match_counts, out_dir / "match_counts.json")

    perturb_res = None
    perturb_path = out_dir / "perturbation_audit.json"
    if args.mode in ("all", "perturb"):
        perturb_res = run_perturb_audit(
            df,
            all_full_matches,
            models_loaded,
            out_dir,
            seed=args.seed,
            control_repeats=args.control_repeats,
            n_bootstrap=args.n_bootstrap,
            batch_size=args.batch_size,
            resume=resume,
        )
        _dump_json(perturb_res, perturb_path)
    elif perturb_path.exists():
        perturb_res = json.loads(perturb_path.read_text(encoding="utf-8"))

    ig_res = None
    ig_path = out_dir / "ig_categories.json"
    if args.mode in ("all", "ig"):
        ig_res = run_ig_categories(
            df,
            models_loaded,
            out_dir,
            seed=args.seed,
            ig_per_label=args.ig_per_label,
            n_bootstrap=args.n_bootstrap,
            n_steps=args.n_steps,
            max_steps=args.max_steps,
            tol=args.tol,
            internal_batch_size=args.internal_batch_size,
            resume=resume,
        )
        _dump_json(ig_res, ig_path)
    elif ig_path.exists():
        ig_res = json.loads(ig_path.read_text(encoding="utf-8"))

    summary_md = build_summary_markdown(match_counts, perturb_res, ig_res)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(f"wrote outputs to {out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
