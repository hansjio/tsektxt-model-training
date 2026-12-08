"""Validation-only class-weight prior & decision-threshold check on Revision v2 logits.

    python src/check_val_threshold.py

Strictly reads val_logits.csv (and test_logits.csv only to report frozen val-selected
thresholds on internal test.csv). Never reads or touches taglish_test_v2.csv.
Outputs results/revision_v2_2026-12-07/val_threshold_check.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibrate import fit_temperature, softmax_T  # noqa: E402
from eval_metrics import metrics_from  # noqa: E402

MODELS = ["roberta-tagalog", "mbert", "xlmr"]
DEFAULT_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DEFAULT_RES_DIR = ROOT / "results" / "revision_v2_2026-12-07"


def _eval_threshold(probs: np.ndarray, y_true: np.ndarray, tau_not_cred: float) -> dict:
    y_pred = np.where(probs[:, 0] >= tau_not_cred, 0, 1)
    m = metrics_from(y_true, y_pred, pos=0)
    m["balanced_accuracy"] = float(0.5 * (m["recall_not_credible"] + m["recall_credible"]))
    m["tau_not_credible"] = float(tau_not_cred)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RES_DIR)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tr = pd.read_csv(args.data_dir / "train.csv")
    n0 = int((tr["label"] == 0).sum())
    n1 = int((tr["label"] == 1).sum())
    n_tot = len(tr)
    w0 = n_tot / (2.0 * n0)
    w1 = n_tot / (2.0 * n1)
    # Balanced class weights shift log-odds by +log(w0 / w1) toward class 0 (not_credible).
    # Restoring the training empirical prior sets P(y=0) >= w0 / (w0 + w1) = n1 / (n0 + n1).
    tau_prior = float(w0 / (w0 + w1))

    report = {
        "note": "Validation-only threshold and class-weight prior analysis; taglish_test_v2.csv is never touched.",
        "train_class_counts": {"0_not_credible": n0, "1_credible": n1, "total": n_tot},
        "balanced_class_weights": {
            "w0_not_credible": float(w0),
            "w1_credible": float(w1),
            "ratio_w0_over_w1": float(w0 / w1),
            "prior_log_odds_shift": float(math.log(w0 / w1)),
            "analytical_prior_restoring_tau": tau_prior,
        },
        "sqrt_class_weights": {
            "w0_not_credible": float(math.sqrt(w0)),
            "w1_credible": float(math.sqrt(w1)),
            "ratio_w0_over_w1": float(math.sqrt(w0 / w1)),
        },
        "models": {},
    }

    taus = np.round(np.linspace(0.10, 0.90, 81), 2)
    for name in MODELS:
        va = pd.read_csv(args.results_dir / name / "val_logits.csv")
        te = pd.read_csv(args.results_dir / name / "test_logits.csv")
        yv = va["y_true"].astype(int).to_numpy()
        yt = te["y_true"].astype(int).to_numpy()
        lv = va[["logit_not_credible", "logit_credible"]].to_numpy(dtype=float)
        lt = te[["logit_not_credible", "logit_credible"]].to_numpy(dtype=float)

        T = float(fit_temperature(lv, yv))
        pv_cal = softmax_T(lv, T)
        pt_cal = softmax_T(lt, T)

        sweep_val = [_eval_threshold(pv_cal, yv, float(t)) for t in taus]
        best_macro = max(sweep_val, key=lambda r: (r["macro_f1"], r["accuracy"]))
        best_bacc = max(sweep_val, key=lambda r: (r["balanced_accuracy"], r["macro_f1"]))
        best_acc = max(sweep_val, key=lambda r: (r["accuracy"], r["macro_f1"]))

        candidates = {
            "default_0.50": 0.50,
            "val_best_macro_f1": best_macro["tau_not_credible"],
            "val_best_balanced_acc": best_bacc["tau_not_credible"],
            "val_best_accuracy": best_acc["tau_not_credible"],
            "analytical_prior_restored": round(tau_prior, 4),
        }
        report["models"][name] = {
            "fitted_temperature": T,
            "val_n": int(len(yv)),
            "test_n": int(len(yt)),
            "strategies": {
                k: {
                    "tau_not_credible": float(tau),
                    "val": _eval_threshold(pv_cal, yv, float(tau)),
                    "internal_test": _eval_threshold(pt_cal, yt, float(tau)),
                }
                for k, tau in candidates.items()
            },
        }

    out_path = args.out or (args.results_dir / "val_threshold_check.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for name, info in report["models"].items():
        s0 = info["strategies"]["default_0.50"]
        sm = info["strategies"]["val_best_macro_f1"]
        sp = info["strategies"]["analytical_prior_restored"]
        print(
            f"[{name}] T={info['fitted_temperature']:.4f} | "
            f"default(0.50) val_f1={s0['val']['macro_f1']:.4f} test_f1={s0['internal_test']['macro_f1']:.4f} | "
            f"val_best({sm['tau_not_credible']:.2f}) val_f1={sm['val']['macro_f1']:.4f} test_f1={sm['internal_test']['macro_f1']:.4f} | "
            f"prior({sp['tau_not_credible']:.4f}) test_r0={sp['internal_test']['recall_not_credible']:.4f} test_r1={sp['internal_test']['recall_credible']:.4f}"
        )


if __name__ == "__main__":
    main()
