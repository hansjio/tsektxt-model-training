"""Run IG faithfulness, category enrichment, and name-swap checks on Taglish posts.

    python faithfulness/run_faithfulness.py
    python faithfulness/run_faithfulness.py --scope core --out-dir .tmp/faithfulness

Reuses `src/interpret.py` (model loading, adaptive IG, word scores) and
`name_audit/text_ops.py` (candidate matching, mask, swap) by import.
Never touches hint/label/verdict columns and never saves per-post text or
predictions outside the git-ignored cache directory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src"), str(ROOT / "name_audit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interpret  # noqa: E402
from text_ops import (  # noqa: E402
    CANDIDATE_ORDER,
    SWAP_TARGET,
    apply_mask,
    apply_swap,
    find_candidate_matches,
    truncated_char_end,
)

from faithfulness.categories import ALL_CATEGORIES  # noqa: E402
from faithfulness.make_figures import generate_all_figures  # noqa: E402
from faithfulness.metrics import (  # noqa: E402
    PCT_LEVELS,
    build_perturbed_text,
    k_for_pct,
    load_posts,
    pct_label,
    rank_words_toward_predicted,
    sample_random_indices,
    summarize_category_enrichment,
    summarize_faithfulness,
    summarize_name_swap,
    top_words_not_credible,
)

DEFAULT_CSV = r"E:\repos\tsektxt-model-training\data\external\labeling\batch.csv"
ERASER_CITATION = {
    "authors": "DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C.",
    "year": 2020,
    "title": "ERASER: A Benchmark to Evaluate Rationalized NLP Models",
    "venue": "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)",
    "pages": "4443-4458",
    "doi": "10.18653/v1/2020.acl-main.408",
    "url": "https://aclanthology.org/2020.acl-main.408/",
}


def _dump_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def score_texts(
    tok,
    model,
    texts: Sequence[str],
    nc: int,
    cr: int,
    max_length: int,
    batch_size: int = 32,
) -> Tuple[List[float], List[float], List[int]]:
    """Score texts in batches, returning (p_not_credible, p_credible, pred_labels)."""
    if not texts:
        return [], [], []
    p_nc_out: List[float] = []
    p_cr_out: List[float] = []
    pred_out: List[int] = []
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
            p_cr_out.extend(float(x) for x in probs[:, cr].tolist())
            pred_out.extend(0 if a == nc else 1 for a in argmax)
    return p_nc_out, p_cr_out, pred_out


def evaluate_post_faithfulness(
    tok,
    model,
    nc: int,
    cr: int,
    post_id: str,
    core_flag: int,
    text: str,
    *,
    n_steps: int,
    max_steps: int,
    tol: float,
    internal_batch_size: int,
    eval_batch_size: int,
    random_repeats: int,
    seed: int,
) -> dict:
    """Compute adaptive IG and comprehensiveness/sufficiency perturbations for one post."""
    from faithfulness.categories import categorize_ig_words

    ig_rec = interpret.explain(
        tok,
        model,
        text,
        n_steps=n_steps,
        internal_batch_size=internal_batch_size,
        tol=tol,
        max_steps=max_steps,
    )
    pred_label = int(ig_rec["pred_label"])
    words = ig_rec["words"]
    cats = categorize_ig_words(text, words)

    if not words:
        faithfulness = None
    else:
        ranked_idx = rank_words_toward_predicted(words, pred_label)
        p_orig = float(ig_rec["prob_not_credible"] if pred_label == 0 else ig_rec["prob_credible"])

        pert_texts: List[str] = []
        pert_meta: List[Tuple[str, str, str]] = []
        for pct in PCT_LEVELS:
            k_lbl = pct_label(pct)
            k = k_for_pct(len(words), pct)
            top_idx = ranked_idx[:k]
            for mode in ("comprehensiveness", "sufficiency"):
                pert_texts.append(build_perturbed_text(words, top_idx, mode))
                pert_meta.append((k_lbl, mode, "top"))
                for rep in range(random_repeats):
                    r_idx = sample_random_indices(len(words), k, seed, post_id, rep)
                    pert_texts.append(build_perturbed_text(words, r_idx, mode))
                    pert_meta.append((k_lbl, mode, "random"))

        p_nc_list, p_cr_list, pred_list = score_texts(
            tok,
            model,
            pert_texts,
            nc,
            cr,
            max_length=interpret.MAXLEN,
            batch_size=eval_batch_size,
        )

        rand_drops: Dict[Tuple[str, str], List[float]] = {}
        rand_flips: Dict[Tuple[str, str], List[float]] = {}
        faithfulness = {pct_label(pct): {} for pct in PCT_LEVELS}

        for (k_lbl, mode, kind), p_nc, p_cr, pred_pert in zip(
            pert_meta, p_nc_list, p_cr_list, pred_list
        ):
            p_pert = p_nc if pred_label == 0 else p_cr
            drop = p_orig - p_pert
            flip = 1.0 if int(pred_pert) != pred_label else 0.0
            if kind == "top":
                faithfulness[k_lbl].setdefault(mode, {})
                faithfulness[k_lbl][mode]["top_drop"] = float(drop)
                faithfulness[k_lbl][mode]["top_flip"] = float(flip)
            else:
                rand_drops.setdefault((k_lbl, mode), []).append(float(drop))
                rand_flips.setdefault((k_lbl, mode), []).append(float(flip))

        for pct in PCT_LEVELS:
            k_lbl = pct_label(pct)
            for mode in ("comprehensiveness", "sufficiency"):
                faithfulness[k_lbl][mode]["rand_drop"] = float(np.mean(rand_drops[(k_lbl, mode)]))
                faithfulness[k_lbl][mode]["rand_flip"] = float(np.mean(rand_flips[(k_lbl, mode)]))

    return {
        "post_id": str(post_id),
        "core": int(core_flag),
        "pred_label": pred_label,
        "prob_not_credible": float(ig_rec["prob_not_credible"]),
        "prob_credible": float(ig_rec["prob_credible"]),
        "words": words,
        "categories": cats,
        "completeness": ig_rec["completeness"],
        "faithfulness": faithfulness,
    }


def _read_jsonl_by_id(path: Path) -> Dict[str, dict]:
    cached: Dict[str, dict] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cached[str(rec["post_id"])] = rec
    return cached


def run_ig_phase_for_model(
    model_name: str,
    tok,
    model,
    nc: int,
    cr: int,
    df_slice: pd.DataFrame,
    cache_file: Path,
    args: argparse.Namespace,
    deadline: float | None = None,
) -> Tuple[List[dict], bool]:
    """Run (or resume) IG + faithfulness on `df_slice`. Returns (records_for_slice, timed_out)."""
    cached_by_id = _read_jsonl_by_id(cache_file)
    recs: List[dict] = []
    timed_out = False
    n_resumed = 0

    t_phase = time.monotonic()
    with cache_file.open("a", encoding="utf-8") as fh:
        for row in df_slice.itertuples(index=False):
            pid = str(row.post_id)
            if pid in cached_by_id:
                recs.append(cached_by_id[pid])
                n_resumed += 1
                continue
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            rec = evaluate_post_faithfulness(
                tok,
                model,
                nc,
                cr,
                pid,
                int(row.core),
                str(row.text),
                n_steps=args.n_steps,
                max_steps=args.max_steps,
                tol=args.tol,
                internal_batch_size=args.internal_batch_size,
                eval_batch_size=args.eval_batch_size,
                random_repeats=args.random_repeats,
                seed=args.seed,
            )
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            cached_by_id[pid] = rec
            recs.append(rec)
            if len(recs) % 10 == 0:
                print(
                    f"[{model_name}] IG+faithfulness {len(recs)}/{len(df_slice)} "
                    f"(resumed={n_resumed}, elapsed={time.monotonic() - t_phase:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )

    print(
        f"[{model_name}] slice done: {len(recs)}/{len(df_slice)} (resumed={n_resumed}, timed_out={timed_out})",
        file=sys.stderr,
    )
    return recs, timed_out


def run_name_swap_for_model(
    model_name: str,
    tok,
    model,
    nc: int,
    cr: int,
    df_slice: pd.DataFrame,
    cache_file: Path,
    batch_size: int,
) -> List[dict]:
    """Run (or resume) mask (5a) and swap (5b) on posts with a candidate match inside MAXLEN."""
    cached_by_id = _read_jsonl_by_id(cache_file)

    matched_rows: List[Tuple[str, str, List[str], str, str]] = []
    recs: List[dict] = []
    for row in df_slice.itertuples(index=False):
        pid = str(row.post_id)
        text = str(row.text)
        tend = truncated_char_end(tok, text, interpret.MAXLEN)
        trunc_ms = find_candidate_matches(text, max_char_end=tend)
        if not trunc_ms:
            continue
        if pid in cached_by_id:
            recs.append(cached_by_id[pid])
            continue
        full_ms = find_candidate_matches(text)
        cands_in_trunc = sorted({m.candidate for m in trunc_ms})
        matched_rows.append(
            (pid, text, cands_in_trunc, apply_mask(text, full_ms), apply_swap(text, full_ms))
        )

    if matched_rows:
        orig_texts = [r[1] for r in matched_rows]
        mask_texts = [r[3] for r in matched_rows]
        swap_texts = [r[4] for r in matched_rows]
        p_orig, _, pred_orig = score_texts(
            tok, model, orig_texts, nc, cr, max_length=interpret.MAXLEN, batch_size=batch_size
        )
        p_mask, _, pred_mask = score_texts(
            tok, model, mask_texts, nc, cr, max_length=interpret.MAXLEN, batch_size=batch_size
        )
        p_swap, _, pred_swap = score_texts(
            tok, model, swap_texts, nc, cr, max_length=interpret.MAXLEN, batch_size=batch_size
        )
        with cache_file.open("a", encoding="utf-8") as fh:
            for i, (pid, _t, cands, _m, _s) in enumerate(matched_rows):
                rec = {
                    "post_id": pid,
                    "candidates_in_trunc": cands,
                    "p_nc_orig": float(p_orig[i]),
                    "pred_orig": int(pred_orig[i]),
                    "p_nc_mask": float(p_mask[i]),
                    "pred_mask": int(pred_mask[i]),
                    "p_nc_swap": float(p_swap[i]),
                    "pred_swap": int(pred_swap[i]),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cached_by_id[pid] = rec
                recs.append(rec)

    by_pid = {r["post_id"]: r for r in recs}
    ordered = [by_pid[str(pid)] for pid in df_slice["post_id"].tolist() if str(pid) in by_pid]
    print(f"[{model_name}] name swap matched {len(ordered)}/{len(df_slice)} posts", file=sys.stderr)
    return ordered


def _fmt_stat(stat: dict, digits: int = 3) -> str:
    lo, hi = stat["ci95"]
    return f"{stat['mean']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def build_summary_markdown(payload: dict) -> str:
    """Render concise Markdown summary from aggregate-only payload (no post text or IDs)."""
    meta = payload["meta"]
    ds = meta["dataset_stats"]
    lines: List[str] = [
        "# T10 Faithfulness, IG Categories, and Name Swap on Taglish Posts",
        "",
        f"- **Scope**: `{meta['scope']}` ({ds['n_evaluated_posts']} posts evaluated; "
        f"core={ds['n_core']}, rest={ds['n_rest']}, total_csv={ds['n_total_csv']})",
        f"- **Stopped after core (CPU budget)**: `{meta['stopped_after_core']}` "
        f"(runtime: {meta['runtime_seconds']:.1f}s / budget {meta['max_hours']:.2f}h)",
        f"- **Text removals**: {ds['removals']['passages_removed']}/{ds['removals']['removals_in_file']} "
        f"passages removed across {ds['removals']['posts_modified']} posts "
        f"(unmatched: {ds['removals']['unmatched_removals']})",
        f"- **Settings**: `max_length={meta['max_length']}`, IG adaptive steps "
        f"`{meta['ig_n_steps']}..{meta['ig_max_steps']}` (tol={meta['ig_tol']}), "
        f"random baseline repeats={meta['random_repeats']} (seed={meta['seed']}), "
        f"bootstrap={meta['n_bootstrap']}",
        "",
        "## 1. IG Completeness & Model Predictions",
        "",
        "| Model | n | Pred NC | Pred Cr | Mean Rel Err | Median Rel Err | Max Rel Err | Share <= tol | Unconverged | Runtime (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    share_key = f"share_within_{meta['ig_tol']}"
    for m_name, m_data in payload["models"].items():
        c = m_data["completeness"]
        lines.append(
            f"| {m_name} | {m_data['n_posts']} | {m_data['n_pred_not_credible']} | "
            f"{m_data['n_pred_credible']} | {c['rel_error_mean']:.4f} | {c['rel_error_median']:.4f} | "
            f"{c['rel_error_max']:.4f} | {c[share_key]:.3f} | "
            f"{c['unconverged_count']} | {m_data['runtime_seconds']:.1f} |"
        )

    lines.extend(["", "## 2. Faithfulness (Comprehensiveness & Sufficiency)", ""])
    for grp_key, grp_label in (
        ("pred_not_credible", "Predicted: Not Credible"),
        ("pred_credible", "Predicted: Credible"),
    ):
        lines.extend([f"### {grp_label}", ""])
        lines.append(
            "| Model | k | n | Mode | Top Drop [95% CI] | Random Drop [95% CI] | "
            "Paired Diff (Top - Rand) | Top Flip | Rand Flip |"
        )
        lines.append("| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |")
        for m_name, m_data in payload["models"].items():
            grp = m_data["faithfulness"][grp_key]
            n_g = grp["n"]
            if n_g == 0:
                lines.append(f"| {m_name} | - | 0 | - | - | - | - | - | - |")
                continue
            for k_lbl in ("10%", "20%", "30%"):
                for mode in ("comprehensiveness", "sufficiency"):
                    cell = grp["by_k"][k_lbl][mode]
                    diff = cell["paired_diff_top_minus_random"]["drop"]
                    star = " *" if diff["ci_excludes_zero"] else ""
                    lines.append(
                        f"| {m_name} | {k_lbl} | {n_g} | {mode[:4]}. | "
                        f"{_fmt_stat(cell['top']['drop'])} | {_fmt_stat(cell['random']['drop'])} | "
                        f"{_fmt_stat(diff)}{star} | "
                        f"{cell['top']['flip_rate']['mean']:.3f} | "
                        f"{cell['random']['flip_rate']['mean']:.3f} |"
                    )
        lines.append("")

    lines.extend(["## 3. IG Category Enrichment (Share of |attr| / Share of Words)", ""])
    lines.append("| Category | " + " | ".join(f"{m} Enrich [95% CI] (Signed)" for m in payload["models"]) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in payload["models"]) + " |")
    for cat in ALL_CATEGORIES:
        cells = []
        for m_name in payload["models"]:
            e = payload["models"][m_name]["category_enrichment"][cat]
            if e["enrichment"] is None:
                cells.append("n/a (0)")
            else:
                lo, hi = e["enrichment_ci95"]
                cells.append(f"{e['enrichment']:.2f} [{lo:.2f}, {hi:.2f}] ({e['signed_mean_attr']:+.4f})")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")

    lines.extend(["", "## 4. Top 20 Words Toward Not Credible (df >= 5, @mentions & URLs dropped)", ""])
    for m_name, m_data in payload["models"].items():
        tw = m_data["top_words_not_credible"]
        words_str = ", ".join(
            f"{w['word']} ({w['sum_attr']:.2f}, df={w['doc_freq']})"
            for w in tw["toward_not_credible"]
        )
        lines.append(f"- **{m_name}** (dropped {tw['dropped_mention_or_url_occurrences']} @mention/URL tokens): {words_str or 'none'}")

    lines.extend(["", "## 5. Name Swap (5b) and Mask (5a)", ""])
    for m_name, m_data in payload["models"].items():
        ns = m_data["name_swap"]
        lines.append(f"### {m_name} (matched in truncated={ns['n_matched_in_truncated']}/{ns['n_total_posts']})")
        lines.append("")
        lines.append("| Slice | n | Cond | Flip Rate [95% CI] | To NC | To Cr | Mean dP(NC) [95% CI] |")
        lines.append("| --- | ---: | --- | --- | ---: | ---: | --- |")
        slices = [("overall", ns["overall"])] + [
            (cand, ns["per_candidate"][cand]) for cand in CANDIDATE_ORDER
        ]
        for s_name, s_data in slices:
            n_s = s_data["n"]
            tag = f"{s_name} [too small]" if s_data.get("too_small") else s_name
            if n_s == 0:
                lines.append(f"| {tag} | 0 | - | - | - | - | - |")
                continue
            for cond in ("mask", "swap"):
                c = s_data[cond]
                lines.append(
                    f"| {tag} | {n_s} | {cond} | {_fmt_stat(c['flip_rate'])} | "
                    f"{c['flip_to_not_credible']['mean']:.3f} | {c['flip_to_credible']['mean']:.3f} | "
                    f"{_fmt_stat(c['mean_change_p_not_credible'])} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Notes & Reference",
            "",
            f"- Comprehensiveness and sufficiency definitions follow {ERASER_CITATION['authors']} "
            f"({ERASER_CITATION['year']}), *{ERASER_CITATION['title']}*, {ERASER_CITATION['venue']}, "
            f"pp. {ERASER_CITATION['pages']} (DOI: `{ERASER_CITATION['doi']}`).",
            "- Integrated Gradients explains what each single-seed frozen model relies on, not ground truth.",
            "- No human labels, hints, or verdict columns were read or used.",
        ]
    )
    return "\n".join(lines) + "\n"


def _aggregate_and_write(
    *,
    models_loaded: dict,
    model_paths: Dict[str, str],
    ig_recs_by_model: Dict[str, List[dict]],
    swap_recs_by_model: Dict[str, List[dict]],
    model_runtimes: Dict[str, float],
    texts_by_id: Dict[str, str],
    n_evaluated: int,
    n_total_csv: int,
    n_core: int,
    n_rest: int,
    removal_stats: dict,
    scope: str,
    stopped_after_core: bool,
    run_start: float,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict:
    models_out = {}
    for m_name in models_loaded:
        recs = ig_recs_by_model[m_name]
        comp = interpret.completeness_summary(recs, tol=args.tol)
        unconverged = int(sum(1 for r in recs if not r["completeness"]["converged"]))
        comp["converged_count"] = int(len(recs) - unconverged)
        comp["unconverged_count"] = unconverged

        models_out[m_name] = {
            "model_path": model_paths[m_name],
            "runtime_seconds": float(model_runtimes.get(m_name, 0.0)),
            "n_posts": len(recs),
            "n_pred_not_credible": int(sum(1 for r in recs if int(r["pred_label"]) == 0)),
            "n_pred_credible": int(sum(1 for r in recs if int(r["pred_label"]) == 1)),
            "completeness": comp,
            "faithfulness": summarize_faithfulness(
                recs, pcts=PCT_LEVELS, n_bootstrap=args.n_bootstrap, seed=args.seed
            ),
            "category_enrichment": summarize_category_enrichment(
                recs, texts_by_id=texts_by_id, n_bootstrap=args.n_bootstrap, seed=args.seed
            ),
            "top_words_not_credible": top_words_not_credible(
                recs, top_k=args.top_k_words, min_df=args.min_df
            ),
            "name_swap": summarize_name_swap(
                swap_recs_by_model[m_name],
                n_total_posts=n_evaluated,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            ),
        }

    payload = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "scope": scope,
            "stopped_after_core": stopped_after_core,
            "max_hours": float(args.max_hours),
            "runtime_seconds": float(time.monotonic() - run_start),
            "dataset_stats": {
                "n_total_csv": int(n_total_csv),
                "n_core": int(n_core),
                "n_rest": int(n_rest),
                "n_evaluated_posts": int(n_evaluated),
                "removals": removal_stats,
            },
            "max_length": int(interpret.MAXLEN),
            "pct_levels": list(PCT_LEVELS),
            "random_repeats": int(args.random_repeats),
            "n_bootstrap": int(args.n_bootstrap),
            "seed": int(args.seed),
            "ig_n_steps": int(args.n_steps),
            "ig_max_steps": int(args.max_steps),
            "ig_tol": float(args.tol),
            "min_df_top_words": int(args.min_df),
            "top_k_words": int(args.top_k_words),
            "categories": list(ALL_CATEGORIES),
            "candidate_order": list(CANDIDATE_ORDER),
            "swap_map": dict(SWAP_TARGET),
            "device": str(interpret.DEV),
            "citation": ERASER_CITATION,
            "notes": list(interpret.NOTES),
        },
        "models": models_out,
    }

    json_path = out_dir / "faithfulness.json"
    _dump_json(payload, json_path)
    figs = generate_all_figures(json_path, out_dir)
    payload["figures"] = figs
    _dump_json(payload, json_path)
    (out_dir / "summary.md").write_text(build_summary_markdown(payload), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--removals", default=None, help="Optional removals CSV (defaults to sibling text_removals.csv if present; pass '' to disable)")
    ap.add_argument("--out-dir", default=".tmp/faithfulness")
    ap.add_argument("--models", nargs="+", default=interpret.NAMES, choices=interpret.NAMES)
    ap.add_argument("--model-dir", nargs="*", default=[], help="Override: name=path")
    ap.add_argument("--scope", choices=("core", "all"), default="all")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--n-steps", type=int, default=interpret.DEFAULT_STEPS)
    ap.add_argument("--max-steps", type=int, default=interpret.MAX_STEPS)
    ap.add_argument("--tol", type=float, default=interpret.TOL)
    ap.add_argument("--internal-batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--random-repeats", type=int, default=5)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k-words", type=int, default=20)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--no-resume", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    args = parse_args(argv)
    run_start = time.monotonic()
    deadline = run_start + args.max_hours * 3600.0 if args.max_hours > 0 else None

    csv_path = Path(args.csv)
    if args.removals is None:
        cand_rem = csv_path.parent / "text_removals.csv"
        removals_path = cand_rem if cand_rem.exists() else None
    elif args.removals == "":
        removals_path = None
    else:
        removals_path = Path(args.removals)

    df, removal_stats = load_posts(csv_path, removals_path)
    core_df = df[df["core"] == 1].reset_index(drop=True)
    rest_df = df[df["core"] != 1].reset_index(drop=True)
    texts_by_id = dict(zip(df["post_id"].astype(str), df["text"].astype(str)))

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.no_resume:
        for m_name in args.models:
            for p in (cache_dir / f"ig_faith_{m_name}.jsonl", cache_dir / f"nameswap_{m_name}.jsonl"):
                if p.exists():
                    p.unlink()

    overrides = dict(x.split("=", 1) for x in args.model_dir)
    models_loaded = {m: interpret.load(m, overrides) for m in args.models}
    model_paths = {m: v[2] for m, v in models_loaded.items()}
    model_runtimes = {m: 0.0 for m in args.models}

    # Phase 1: finish all three models on the core posts first (Decision 8).
    core_ig_recs: Dict[str, List[dict]] = {}
    core_swap_recs: Dict[str, List[dict]] = {}
    for m_name, (tok, model, _mp) in models_loaded.items():
        t0 = time.monotonic()
        nc, cr = interpret.label_index(model)
        ig_recs, _ = run_ig_phase_for_model(
            m_name,
            tok,
            model,
            nc,
            cr,
            core_df,
            cache_dir / f"ig_faith_{m_name}.jsonl",
            args,
            deadline=None,  # Always complete core posts across all models first.
        )
        swap_recs = run_name_swap_for_model(
            m_name,
            tok,
            model,
            nc,
            cr,
            core_df,
            cache_dir / f"nameswap_{m_name}.jsonl",
            args.eval_batch_size,
        )
        model_runtimes[m_name] += time.monotonic() - t0
        core_ig_recs[m_name] = ig_recs
        core_swap_recs[m_name] = swap_recs

    stopped_after_core = bool(
        args.scope == "all"
        and len(rest_df) > 0
        and deadline is not None
        and time.monotonic() >= deadline
    )

    payload = _aggregate_and_write(
        models_loaded=models_loaded,
        model_paths=model_paths,
        ig_recs_by_model=core_ig_recs,
        swap_recs_by_model=core_swap_recs,
        model_runtimes=model_runtimes,
        texts_by_id=texts_by_id,
        n_evaluated=len(core_df),
        n_total_csv=len(df),
        n_core=len(core_df),
        n_rest=len(rest_df),
        removal_stats=removal_stats,
        scope="core",
        stopped_after_core=stopped_after_core,
        run_start=run_start,
        out_dir=out_dir,
        args=args,
    )

    if args.scope == "core" or len(rest_df) == 0 or stopped_after_core:
        if stopped_after_core:
            print("CPU time budget reached after core posts; stopping after core.", file=sys.stderr)
        return payload

    # Phase 2: remaining non-core posts, checking CPU time limit.
    all_ig_recs: Dict[str, List[dict]] = {}
    all_swap_recs: Dict[str, List[dict]] = {}
    phase2_timed_out = False
    for m_name, (tok, model, _mp) in models_loaded.items():
        if deadline is not None and time.monotonic() >= deadline:
            phase2_timed_out = True
            break
        t0 = time.monotonic()
        nc, cr = interpret.label_index(model)
        rest_ig, timed_out = run_ig_phase_for_model(
            m_name,
            tok,
            model,
            nc,
            cr,
            rest_df,
            cache_dir / f"ig_faith_{m_name}.jsonl",
            args,
            deadline=deadline,
        )
        if timed_out:
            phase2_timed_out = True
            model_runtimes[m_name] += time.monotonic() - t0
            break
        rest_swap = run_name_swap_for_model(
            m_name,
            tok,
            model,
            nc,
            cr,
            rest_df,
            cache_dir / f"nameswap_{m_name}.jsonl",
            args.eval_batch_size,
        )
        model_runtimes[m_name] += time.monotonic() - t0
        all_ig_recs[m_name] = core_ig_recs[m_name] + rest_ig
        all_swap_recs[m_name] = core_swap_recs[m_name] + rest_swap

    if phase2_timed_out:
        print(
            "CPU time budget reached during non-core posts; keeping complete core-only outputs.",
            file=sys.stderr,
        )
        payload["meta"]["stopped_after_core"] = True
        payload["meta"]["runtime_seconds"] = float(time.monotonic() - run_start)
        _dump_json(payload, out_dir / "faithfulness.json")
        (out_dir / "summary.md").write_text(build_summary_markdown(payload), encoding="utf-8")
        return payload

    return _aggregate_and_write(
        models_loaded=models_loaded,
        model_paths=model_paths,
        ig_recs_by_model=all_ig_recs,
        swap_recs_by_model=all_swap_recs,
        model_runtimes=model_runtimes,
        texts_by_id=texts_by_id,
        n_evaluated=len(df),
        n_total_csv=len(df),
        n_core=len(core_df),
        n_rest=len(rest_df),
        removal_stats=removal_stats,
        scope="all",
        stopped_after_core=False,
        run_start=run_start,
        out_dir=out_dir,
        args=args,
    )


if __name__ == "__main__":
    main()
