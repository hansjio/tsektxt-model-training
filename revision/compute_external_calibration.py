"""Compute out-of-domain external calibration metrics (ECE-15, NLL, Brier, high-confidence errors)
before and after internal-validation temperature scaling on saved external_predictions.csv files.

Never fits or tunes temperatures on external data; evaluates the frozen internal T from calibration.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = TRAIN_ROOT / "results" / "revision_v2_2026-12-07"
MODELS = ["roberta-tagalog", "mbert", "xlmr"]
N_BINS = 15


def eval_probs(p_credible: np.ndarray, y_true: np.ndarray) -> dict:
    p_cr = np.clip(np.asarray(p_credible, dtype=float), 1e-12, 1.0 - 1e-12)
    p_nc = 1.0 - p_cr
    y = np.asarray(y_true, dtype=int)
    pred = (p_cr >= 0.5).astype(int)
    conf = np.maximum(p_cr, p_nc)
    right = pred == y

    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    ece = 0.0
    bins = []
    for k in range(N_BINS):
        mask = (conf > edges[k]) & (conf <= edges[k + 1]) if k else (conf >= edges[0]) & (conf <= edges[1])
        if mask.any():
            acc = float(right[mask].mean())
            mc = float(conf[mask].mean())
            ece += float(mask.mean()) * abs(acc - mc)
        else:
            acc, mc = None, None
        bins.append({
            "lo": round(float(edges[k]), 4),
            "hi": round(float(edges[k + 1]), 4),
            "n": int(mask.sum()),
            "accuracy": acc,
            "mean_confidence": mc,
        })

    nll = float(-np.mean(np.where(y == 1, np.log(p_cr), np.log(p_nc))))
    brier = float(np.mean((p_cr - (y == 1)) ** 2))
    return {
        "n": int(len(y)),
        "accuracy": float(right.mean()),
        "ece_15_bins": float(ece),
        "nll": nll,
        "brier_p_credible": brier,
        "median_confidence_when_wrong": float(np.median(conf[~right])) if (~right).any() else None,
        "median_confidence_when_right": float(np.median(conf[right])) if right.any() else None,
        "share_predictions_conf_at_least_0.99": float((conf >= 0.99).mean()),
        "errors_conf_at_least_0.90": int((conf[~right] >= 0.90).sum()),
        "errors_conf_at_least_0.99": int((conf[~right] >= 0.99).sum()),
        "reliability_bins": bins,
    }


def main() -> None:
    cal = json.loads((RES_DIR / "calibration.json").read_text(encoding="utf-8"))
    temps = cal["temperatures"]
    out: dict[str, dict] = {
        "note": "Evaluates frozen internal-validation temperatures T on test-only external cohorts (Taglish-245 and Full-300).",
        "ece_bins": N_BINS,
        "temperatures": temps,
        "cohorts": {"taglish_245": {}, "full_300": {}},
    }

    for model in MODELS:
        df = pd.read_csv(RES_DIR / model / "external_predictions.csv")
        tag = df[df["is_taglish"] == True]  # noqa: E712

        for cohort_key, sub in [("taglish_245", tag), ("full_300", df)]:
            y = sub["y_true"].astype(int).to_numpy()
            p_raw = sub["prob_credible"].astype(float).to_numpy()
            p_cal = sub["prob_credible_calibrated"].astype(float).to_numpy()
            before = eval_probs(p_raw, y)
            after = eval_probs(p_cal, y)
            out["cohorts"][cohort_key][model] = {
                "T": float(temps[model]),
                "before": before,
                "after": after,
            }
            if cohort_key == "taglish_245":
                print(
                    f"[{model} | Taglish-245 | T={temps[model]:.4f}] "
                    f"ECE {before['ece_15_bins']:.4f} -> {after['ece_15_bins']:.4f} | "
                    f"NLL {before['nll']:.4f} -> {after['nll']:.4f} | "
                    f"err>=0.90: {before['errors_conf_at_least_0.90']} -> {after['errors_conf_at_least_0.90']} | "
                    f"err>=0.99: {before['errors_conf_at_least_0.99']} -> {after['errors_conf_at_least_0.99']}"
                )

    dest = RES_DIR / "external_calibration_report.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Wrote", dest)


if __name__ == "__main__":
    main()
