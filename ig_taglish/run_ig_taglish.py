"""Run adaptive Integrated Gradients on the 152-post Taglish test set with per-post caching.

Reuses `src/interpret.py` without modifying it. Enforces Decision 11 (predicted
not-credible counts must match FP+TP in `results/taglish/<model>/external_metrics.json`).
Caches per-post attributions under `.tmp/ig_taglish/` (git-ignored) so reruns resume.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import interpret  # noqa: E402

DEFAULT_CSV = Path(r"E:\repos\tsektxt-model-training\data\external\taglish_final\taglish_test.csv")
DEFAULT_CACHE_DIR = ROOT / ".tmp" / "ig_taglish"
DEFAULT_METRICS_ROOT = ROOT / "results" / "taglish"
MODELS: tuple[str, ...] = tuple(interpret.NAMES)


def expected_pred_not_credible(model_name: str, metrics_root: Path = DEFAULT_METRICS_ROOT) -> int:
    """Return FP + TP from `results/taglish/<model>/external_metrics.json`."""
    metrics_path = metrics_root / model_name / "external_metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    cm = data["confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible"]
    return int(cm[0][1]) + int(cm[1][1])


def read_cache_jsonl(path: Path) -> Dict[str, dict]:
    """Load cached per-post IG records keyed by string post `id`."""
    cached: Dict[str, dict] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cached[str(rec["id"])] = rec
    return cached


def run_ig_for_all_models(
    csv_path: Path = DEFAULT_CSV,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    metrics_root: Path = DEFAULT_METRICS_ROOT,
    models: Sequence[str] = MODELS,
    n_steps: int = interpret.DEFAULT_STEPS,
    max_steps: int = interpret.MAX_STEPS,
    tol: float = interpret.TOL,
    internal_batch_size: int = 16,
    num_threads: int = 6,
    model_overrides: dict[str, str] | None = None,
    check_external_metrics: bool = True,
) -> Dict[str, List[dict]]:
    """Run (or resume from cache) adaptive IG for each model on `csv_path`.

    Returns dict mapping model_name -> ordered list of per-post records.
    """
    torch.set_num_threads(int(num_threads))
    if "HF_HUB_OFFLINE" not in os.environ and not model_overrides:
        os.environ["HF_HUB_OFFLINE"] = "1"

    df = pd.read_csv(csv_path, dtype={"id": str, "text": str}, keep_default_na=False)
    ids = df["id"].astype(str).tolist() if "id" in df.columns else [str(i) for i in range(len(df))]
    texts = df["text"].astype(str).tolist()
    labels = [int(float(y)) if str(y).strip() != "" else None for y in df["label"].tolist()]
    platforms = df["platform"].astype(str).tolist() if "platform" in df.columns else [""] * len(df)

    cache_dir.mkdir(parents=True, exist_ok=True)
    results_by_model: Dict[str, List[dict]] = {}

    for m_name in models:
        cache_path = cache_dir / f"ig_cache_{m_name}.jsonl"
        cached = read_cache_jsonl(cache_path)
        missing_count = sum(1 for pid in ids if pid not in cached)

        tok = model = None
        if missing_count > 0:
            print(
                f"[{m_name}] {missing_count}/{len(ids)} posts missing from cache; loading model on {interpret.DEV}",
                file=sys.stderr,
                flush=True,
            )
            tok, model, _ = interpret.load(m_name, model_overrides)
        else:
            print(
                f"[{m_name}] all {len(ids)} posts loaded from cache {cache_path}",
                file=sys.stderr,
                flush=True,
            )

        t0 = time.monotonic()
        with cache_path.open("a", encoding="utf-8") as fh:
            for idx, (pid, text, lbl, plat) in enumerate(zip(ids, texts, labels, platforms), start=1):
                if pid in cached:
                    continue
                rec = interpret.explain(
                    tok,
                    model,
                    text,
                    n_steps=n_steps,
                    internal_batch_size=internal_batch_size,
                    tol=tol,
                    max_steps=max_steps,
                )
                # Store only fields needed for aggregation/completeness; omit subword `tokens` to keep cache compact.
                entry = {
                    "id": pid,
                    "label": lbl,
                    "platform": plat,
                    "pred_label": int(rec["pred_label"]),
                    "pred_name": rec["pred_name"],
                    "prob_credible": float(rec["prob_credible"]),
                    "prob_not_credible": float(rec["prob_not_credible"]),
                    "truncated": bool(rec["truncated"]),
                    "words": rec["words"],
                    "completeness": rec["completeness"],
                }
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()
                cached[pid] = entry
                if idx % 25 == 0 or idx == len(ids):
                    print(
                        f"[{m_name}] IG {idx}/{len(ids)} (elapsed={time.monotonic() - t0:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

        ordered = [cached[pid] for pid in ids]
        n_pred_nc = sum(1 for r in ordered if int(r["pred_label"]) == 0)
        if check_external_metrics:
            expected = expected_pred_not_credible(m_name, metrics_root)
            if n_pred_nc != expected:
                raise RuntimeError(
                    f"[{m_name}] Predicted not_credible count mismatch: "
                    f"IG got {n_pred_nc}, external_metrics.json FP+TP is {expected}."
                )
        results_by_model[m_name] = ordered

    return results_by_model


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--metrics-root", type=Path, default=DEFAULT_METRICS_ROOT)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--n-steps", type=int, default=interpret.DEFAULT_STEPS)
    ap.add_argument("--max-steps", type=int, default=interpret.MAX_STEPS)
    ap.add_argument("--tol", type=float, default=interpret.TOL)
    ap.add_argument("--internal-batch-size", type=int, default=16)
    ap.add_argument("--num-threads", type=int, default=6)
    args = ap.parse_args(argv)

    res = run_ig_for_all_models(
        csv_path=args.csv,
        cache_dir=args.cache_dir,
        metrics_root=args.metrics_root,
        models=args.models,
        n_steps=args.n_steps,
        max_steps=args.max_steps,
        tol=args.tol,
        internal_batch_size=args.internal_batch_size,
        num_threads=args.num_threads,
    )
    for m_name, recs in res.items():
        comp = interpret.completeness_summary(recs, tol=args.tol)
        n_nc = sum(1 for r in recs if r["pred_label"] == 0)
        n_unconv = sum(1 for r in recs if not r["completeness"]["converged"])
        print(
            f"{m_name}: n={len(recs)}, pred_nc={n_nc}, pred_cr={len(recs)-n_nc}, "
            f"mean_rel_err={comp['rel_error_mean']:.4f}, max_rel_err={comp['rel_error_max']:.4f}, "
            f"unconverged={n_unconv}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
