"""Evaluate the three already-published TsekTxt checkpoints on a frozen,
researcher-adjudicated supplementary CSV. This script does not train, tune,
calibrate, or select thresholds for any model.

Required input columns default to: post_id, text, human_final_label.
Label convention is fixed by configs/config.yaml: 0 = not_credible, 1 = credible.
Only post text is sent to the transformer. Evidence, source type, citations,
engagement, AI labels, and annotations are not model inputs.

Run from the repository after the researcher CSV is frozen:
  python src/evaluate_frozen_human_benchmark.py
    --csv PRIVATE_FROZEN_CSV
    --out-dir PRIVATE_OUTPUT_DIR
    --id-col post_id --text-col text --label-col human_final_label

First run with --validate-only to check schema and counts without downloading
or running any model. Never run on annotator worksheets before reconciliation.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


MODEL_KEYS = ("roberta-tagalog", "mbert", "xlmr")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, help="Frozen, adjudicated rows; never use AI labels as final labels")
    ap.add_argument("--out-dir", required=True, help="Private output directory; must not be a public repository")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--id-col", default="post_id")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="human_final_label")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--validate-only", action="store_true", help="Validate labels/schema and stop before model loading")
    return ap.parse_args()


def load_input(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    p = Path(args.csv)
    if not p.is_file():
        raise SystemExit(f"Input CSV not found: {p}")
    frame = pd.read_csv(p, dtype={args.id_col: "string", args.text_col: "string"}, keep_default_na=False)
    required = (args.id_col, args.text_col, args.label_col)
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}. Found: {list(frame.columns)}")
    d = frame[[args.id_col, args.text_col, args.label_col]].copy()
    d.columns = ["post_id", "text", "label"]
    if d.empty:
        raise SystemExit("Input has no rows")
    if d.isna().any().any():
        raise SystemExit("Required ID/text/label fields contain blanks; resolve these before evaluation")
    d["post_id"] = d["post_id"].astype(str).str.strip()
    comparable_text = d["text"].str.strip()
    if (d["post_id"] == "").any() or (comparable_text == "").any():
        raise SystemExit("Blank post IDs or post text are not allowed")
    if d["post_id"].duplicated().any():
        examples = d.loc[d["post_id"].duplicated(keep=False), "post_id"].head(8).tolist()
        raise SystemExit(f"Duplicate post IDs found; reconcile before scoring: {examples}")
    if comparable_text.duplicated().any():
        examples = d.loc[comparable_text.duplicated(keep=False), "post_id"].head(8).tolist()
        raise SystemExit(f"Identical post text appears under multiple IDs; reconcile/flag before scoring: {examples}")
    labels = pd.to_numeric(d["label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise SystemExit("Final labels must all be numeric 0=not_credible or 1=credible; exclude unresolved labels first")
    d["label"] = labels.astype(int)
    counts = {str(k): int(v) for k, v in d["label"].value_counts().sort_index().items()}
    if set(d["label"].unique()) != {0, 1}:
        raise SystemExit(f"Both classes are required for the planned comparative benchmark; found counts {counts}")
    report = {
        "input_path": str(p.resolve()),
        "input_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "n": int(len(d)),
        "label_counts": {"0_not_credible": int((d.label == 0).sum()), "1_credible": int((d.label == 1).sum())},
        "duplicate_ids": 0,
        "duplicate_texts": 0,
        "model_input": "post text only",
        "excluded_from_model_input": [c for c in frame.columns if c not in (args.id_col, args.text_col, args.label_col)],
        "warning": "Labels must be independently researcher-adjudicated; AI suggestions are not ground truth.",
    }
    return d, report


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    revisions = cfg.get("hub", {}).get("revisions", {})
    names = cfg.get("hub", {}).get("repo_names", {})
    user = cfg.get("hub", {}).get("user", "")
    absent = [k for k in MODEL_KEYS if not names.get(k) or not revisions.get(k)]
    if absent:
        raise SystemExit(f"Config is missing pinned Hub repo/revision for: {absent}")
    cfg["_benchmark_models"] = {
        k: {"repo_id": f"{user}/{names[k]}", "revision": revisions[k]} for k in MODEL_KEYS
    }
    return cfg


def model_class_indices(model: Any) -> tuple[int, int]:
    """Return (not-credible index, credible index), requiring explicit model labels."""
    i2l = getattr(model.config, "id2label", {}) or {}
    normalized = {int(k): str(v).lower().replace("-", "_").replace(" ", "_") for k, v in i2l.items()}
    nc = [i for i, v in normalized.items() if "not_credible" in v or "notcredible" in v]
    cr = [i for i, v in normalized.items() if v == "credible" or v.endswith("_credible") and "not_" not in v]
    if len(nc) != 1 or len(cr) != 1 or nc[0] == cr[0]:
        raise RuntimeError(f"Checkpoint label map is ambiguous: {i2l!r}; stop rather than guessing class order")
    return nc[0], cr[0]


def predict_one_model(model_key: str, spec: dict[str, str], texts: list[str], cfg: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(spec["repo_id"], revision=spec["revision"])
    model.eval().to(device)
    nc_idx, cr_idx = model_class_indices(model)
    rows = []
    max_len = int(cfg["training"]["max_length"])
    for start in range(0, len(texts), args.batch_size):
        batch = tokenizer(texts[start:start + args.batch_size], truncation=True, max_length=max_len,
                          padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**batch).logits
            p = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        for k, probs in enumerate(p):
            nc_prob, cr_prob = float(probs[nc_idx]), float(probs[cr_idx])
            pred = 0 if nc_prob >= cr_prob else 1
            rows.append({"row_index": start + k, "prob_not_credible": nc_prob,
                         "prob_credible": cr_prob, "predicted_label": pred})
    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def f1_for_class(y: np.ndarray, p: np.ndarray, klass: int) -> float:
    tp = int(np.sum((y == klass) & (p == klass)))
    fp = int(np.sum((y != klass) & (p == klass)))
    fn = int(np.sum((y == klass) & (p != klass)))
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else (2 * tp / denom)


def metrics(y: np.ndarray, p: np.ndarray, prob_nc: np.ndarray, prob_cr: np.ndarray) -> dict[str, Any]:
    n = len(y)
    cm = [[int(np.sum((y == 1) & (p == 1))), int(np.sum((y == 1) & (p == 0)))],
          [int(np.sum((y == 0) & (p == 1))), int(np.sum((y == 0) & (p == 0)))]]
    f0, f1 = f1_for_class(y, p, 0), f1_for_class(y, p, 1)
    support0, support1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    return {
        "n": n,
        "accuracy": float(np.mean(y == p)),
        "precision_not_credible": float(np.sum((y == 0) & (p == 0)) / max(1, np.sum(p == 0))),
        "recall_not_credible": float(np.sum((y == 0) & (p == 0)) / max(1, support0)),
        "f1_not_credible": f0,
        "macro_f1": (f0 + f1) / 2,
        "weighted_f1": (f0 * support0 + f1 * support1) / n,
        "brier_binary_not_credible": float(np.mean((prob_nc - (y == 0).astype(float)) ** 2)),
        "log_loss_binary_not_credible": float(-np.mean((y == 0) * np.log(np.clip(prob_nc, 1e-12, 1)) + (y == 1) * np.log(np.clip(1 - prob_nc, 1e-12, 1)))),
        "confusion_matrix_rows_true_1_then_0_cols_pred_1_then_0": cm,
        "class_counts": {"0_not_credible": support0, "1_credible": support1},
    }


def mcnemar_exact(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    # b = A correct/B wrong; c = B correct/A wrong
    ba = int(np.sum((a == y) & (b != y)))
    cb = int(np.sum((a != y) & (b == y)))
    n = ba + cb
    if n == 0:
        return ba, cb, 1.0
    k = min(ba, cb)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return ba, cb, min(1.0, 2 * tail)


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[int(idx)] = float(running)
    return adjusted


def paired_bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], B: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = rng.integers(0, n, size=(B, n))
    output: dict[str, Any] = {"resamples": B, "seed": seed, "unit": "post-level paired bootstrap", "per_model": {}, "paired_accuracy_difference": {}}
    boot_acc = {}
    for name, p in preds.items():
        acc = np.mean(y[samples] == p[samples], axis=1)
        boot_acc[name] = acc
        output["per_model"][name] = {
            "accuracy_ci95_percentile": [float(x) for x in np.quantile(acc, [0.025, 0.975])],
            "accuracy": float(np.mean(y == p)),
        }
    for a, b in itertools.combinations(preds, 2):
        diffs = boot_acc[a] - boot_acc[b]
        output["paired_accuracy_difference"][f"{a} minus {b}"] = {
            "estimate": float(np.mean(y == preds[a]) - np.mean(y == preds[b])),
            "ci95_percentile": [float(x) for x in np.quantile(diffs, [0.025, 0.975])],
        }
    return output


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.resamples < 100:
        raise SystemExit("batch size must be positive and resamples must be at least 100")
    d, input_report = load_input(args)
    cfg = load_config(args.config)
    run_info = {
        "status": "input_validated_only" if args.validate_only else "model_evaluation",
        "models": cfg["_benchmark_models"],
        "transformer_input": "only the exact social-media post text in the supplied row",
        "labels": {"0": "not credible", "1": "credible"},
        "max_length": int(cfg["training"]["max_length"]),
        "threshold": "argmax of the pinned checkpoint's two class probabilities; no threshold tuning",
        "no_retraining": True,
        "no_fitting_or_calibration_on_supplementary_set": True,
        "input": input_report,
    }
    if args.validate_only:
        print(json.dumps(run_info, indent=2))
        return

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    y = d.label.to_numpy(dtype=int)
    predictions: dict[str, np.ndarray] = {}
    all_metrics: dict[str, Any] = {}
    for key, spec in cfg["_benchmark_models"].items():
        result = predict_one_model(key, spec, d.text.tolist(), cfg, args)
        result.insert(0, "post_id", d.post_id.to_numpy())
        result["human_label"] = y
        predictions[key] = result.predicted_label.to_numpy(dtype=int)
        all_metrics[key] = metrics(y, predictions[key], result.prob_not_credible.to_numpy(), result.prob_credible.to_numpy())
        result.to_csv(outdir / f"{key}_predictions.csv", index=False)

    run_info["status"] = "completed"
    run_info["metrics"] = all_metrics
    run_info["paired_bootstrap"] = paired_bootstrap(y, predictions, args.resamples, args.seed)
    comparisons = []
    for a, b in itertools.combinations(MODEL_KEYS, 2):
        ba, cb, pval = mcnemar_exact(y, predictions[a], predictions[b])
        comparisons.append({"model_a": a, "model_b": b, "a_correct_b_wrong": ba,
                            "a_wrong_b_correct": cb, "p_exact": pval})
    adj = holm([r["p_exact"] for r in comparisons])
    for r, p_adj in zip(comparisons, adj):
        r["p_holm_three_transformer_pairs"] = p_adj
        r["significant_holm_0_05"] = bool(p_adj < 0.05)
    run_info["mcnemar_exact_holm"] = comparisons
    with open(outdir / "frozen_human_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)
    print(json.dumps({"out_dir": str(outdir.resolve()), "n": len(d), "metrics": all_metrics,
                      "mcnemar_exact_holm": comparisons}, indent=2))


if __name__ == "__main__":
    main()
