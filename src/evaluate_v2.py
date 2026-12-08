"""Stage 4 fair comparison: defended HF checkpoints vs revised v2 models on internal & external test sets.

    python src/evaluate_v2.py --external data/external/revision_v2_2026-12-07/taglish_test_v2.csv

Evaluates:
  (a) Defended Hugging Face checkpoints (pinned revisions) on v2 internal test.csv (full & mutually held-out)
      and on the cleaned supplementary benchmark (full 300 & 245 Taglish cohort).
  (b) Freshly trained v2 models (models/revision_v2_2026-12-07/<model>) on v2 internal test.csv (full & mutually held-out)
      and on the cleaned supplementary benchmark (full 300 & 245 Taglish cohort).
  (c) Paired bootstrap 95% CIs (2,000 resamples) and Holm-adjusted McNemar tests across the models.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import binomtest
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibrate import calibrate_p_credible, load_temperature  # noqa: E402
from eval_metrics import metrics_from  # noqa: E402
from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DEFAULT_RESULTS_DIR = ROOT / "results" / "revision_v2_2026-12-07"
DEFAULT_MODELS_DIR = ROOT / "models" / "revision_v2_2026-12-07"


def score_model(
    model_path: str,
    texts: list[str],
    max_length: int,
    revision: str | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(model_path, **kw)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, **kw).eval().to(dev)
    id2 = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
    nc_idx = next((i for i, v in id2.items() if "not" in v), 0)
    cr_idx = next((i for i, v in id2.items() if "not" not in v and "credible" in v), 1)

    all_logits = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(
                texts[i : i + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(dev)
            logits = model(**batch).logits.float().cpu().numpy()
            # Reorder columns strictly to [not_credible (0), credible (1)]
            all_logits.append(logits[:, [nc_idx, cr_idx]])
    logits_arr = np.vstack(all_logits)
    probs = torch.softmax(torch.tensor(logits_arr), -1).numpy()
    return logits_arr, probs


def paired_bootstrap_ci(y_true: np.ndarray, preds_by_model: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx_boot = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for name, y_pred in preds_by_model.items():
        base = metrics_from(y_true, y_pred, pos=0)
        accs, macs, f0s, f1s = [], [], [], []
        for idx in idx_boot:
            yt, yp = y_true[idx], y_pred[idx]
            m = metrics_from(yt, yp, pos=0)
            accs.append(m["accuracy"])
            macs.append(m["macro_f1"])
            f0s.append(m["f1_not_credible"])
            f1s.append(m["f1_credible"])
        out[name] = {
            "accuracy": base["accuracy"],
            "accuracy_ci95": [float(np.quantile(accs, 0.025)), float(np.quantile(accs, 0.975))],
            "macro_f1": base["macro_f1"],
            "macro_f1_ci95": [float(np.quantile(macs, 0.025)), float(np.quantile(macs, 0.975))],
            "f1_not_credible": base["f1_not_credible"],
            "f1_not_credible_ci95": [float(np.quantile(f0s, 0.025)), float(np.quantile(f0s, 0.975))],
            "f1_credible": base["f1_credible"],
            "f1_credible_ci95": [float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))],
        }
    return out


def mcnemar_holm(y_true: np.ndarray, preds_by_model: dict[str, np.ndarray], model_names: list[str]) -> list[dict]:
    rows = []
    for a, b in combinations(model_names, 2):
        ca = preds_by_model[a] == y_true
        cb = preds_by_model[b] == y_true
        n01 = int((~ca & cb).sum())
        n10 = int((ca & ~cb).sum())
        p = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        rows.append({"model_a": a, "model_b": b, "a_only_correct": n10, "b_only_correct": n01, "p_raw": p})
    # Holm-Bonferroni adjustment
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_raw"])
    m = len(rows)
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev, rows[idx]["p_raw"] * (m - rank)))
        rows[idx]["p_holm"] = float(adj)
        prev = adj
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--external", type=Path, required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    maxlen = int(cfg["training"]["max_length"])
    model_names = list(cfg["models"])

    te = pd.read_csv(args.data_dir / "test.csv")
    exp = pd.read_csv(args.data_dir / "defended_test_exposure.csv")
    te = te.merge(exp, on="id", how="left")
    mho_mask = te["mutually_held_out"].astype(bool).values

    ext = pd.read_csv(args.external)
    # Clean defensively with the shared cleaner (idempotent on taglish_test_v2.csv)
    ext_texts = [clean_text(t) for t in ext["text"].astype(str).tolist()]
    ext_y = ext["label"].astype(int).values
    taglish_mask = ext["is_taglish"].astype(bool).values

    cal_path = args.results_dir / "calibration.json"

    summary = {
        "cleaner_version": CLEANER_VERSION,
        "internal_test_n": int(len(te)),
        "internal_mutually_held_out_n": int(mho_mask.sum()),
        "external_full_n": int(len(ext)),
        "external_taglish_n": int(taglish_mask.sum()),
        "external_non_taglish_n": int((~taglish_mask).sum()),
        "defended_checkpoints": {
            "internal_full": {},
            "internal_mutually_held_out": {},
            "external_raw_full": {},
            "external_raw_taglish": {},
            "external_full": {},
            "external_taglish": {},
            "external_non_taglish": {},
        },
        "v2_models": {
            "internal_full": {},
            "internal_mutually_held_out": {},
            "external_full": {},
            "external_taglish": {},
            "external_non_taglish": {},
            "external_truncation_rates": {},
        },
    }

    v2_int_preds, v2_ext_preds = {}, {}

    # 1. Evaluate old defended HF checkpoints (pinned revisions)
    def_dir = args.results_dir / "defended_baselines"
    def_dir.mkdir(parents=True, exist_ok=True)
    ext_raw_texts = ext["raw_text"].astype(str).tolist() if "raw_text" in ext.columns else ext_texts
    for name in model_names:
        repo = f"{cfg['hub']['user']}/{cfg['hub']['repo_names'][name]}"
        rev = cfg.get("hub", {}).get("revisions", {}).get(name)
        _, p_int = score_model(repo, te["text"].astype(str).tolist(), maxlen, revision=rev)
        y_int_pred = p_int.argmax(1)
        summary["defended_checkpoints"]["internal_full"][name] = metrics_from(te["label"].values, y_int_pred, pos=0)
        summary["defended_checkpoints"]["internal_mutually_held_out"][name] = metrics_from(
            te["label"].values[mho_mask], y_int_pred[mho_mask], pos=0
        )

        _, p_raw = score_model(repo, ext_raw_texts, maxlen, revision=rev)
        y_raw_pred = p_raw.argmax(1)
        summary["defended_checkpoints"]["external_raw_full"][name] = metrics_from(ext_y, y_raw_pred, pos=0)
        summary["defended_checkpoints"]["external_raw_taglish"][name] = metrics_from(
            ext_y[taglish_mask], y_raw_pred[taglish_mask], pos=0
        )

        _, p_ext = score_model(repo, ext_texts, maxlen, revision=rev)
        y_ext_pred = p_ext.argmax(1)
        summary["defended_checkpoints"]["external_full"][name] = metrics_from(ext_y, y_ext_pred, pos=0)
        summary["defended_checkpoints"]["external_taglish"][name] = metrics_from(
            ext_y[taglish_mask], y_ext_pred[taglish_mask], pos=0
        )
        summary["defended_checkpoints"]["external_non_taglish"][name] = metrics_from(
            ext_y[~taglish_mask], y_ext_pred[~taglish_mask], pos=0
        )
        pd.DataFrame(
            {"id": ext["id"], "y_true": ext_y, "y_pred": y_ext_pred, "y_pred_raw": y_raw_pred, "prob_credible": p_ext[:, 1]}
        ).to_csv(def_dir / f"{name}_external_predictions.csv", index=False)

    # 2. Evaluate newly trained v2 models
    for name in model_names:
        mdir = args.models_dir / name
        assert mdir.exists(), f"Missing trained v2 model at {mdir}; run train_v2.py first."
        _, p_int = score_model(str(mdir), te["text"].astype(str).tolist(), maxlen)
        y_int_pred = p_int.argmax(1)
        v2_int_preds[name] = y_int_pred
        summary["v2_models"]["internal_full"][name] = metrics_from(te["label"].values, y_int_pred, pos=0)
        summary["v2_models"]["internal_mutually_held_out"][name] = metrics_from(
            te["label"].values[mho_mask], y_int_pred[mho_mask], pos=0
        )

        _, p_ext = score_model(str(mdir), ext_texts, maxlen)
        tok_ext = AutoTokenizer.from_pretrained(str(mdir))
        ext_full_ids = tok_ext(ext_texts, truncation=False, add_special_tokens=True)["input_ids"]
        summary["v2_models"]["external_truncation_rates"][name] = {
            "full_300": float(sum(len(i) > maxlen for i in ext_full_ids) / len(ext_texts)),
            "taglish_245": float(sum(len(i) > maxlen for i, m in zip(ext_full_ids, taglish_mask) if m) / max(1, int(taglish_mask.sum()))),
        }
        y_ext_pred = p_ext.argmax(1)
        v2_ext_preds[name] = y_ext_pred
        T, calibrated = load_temperature(name, path=cal_path)

        m_full = metrics_from(ext_y, y_ext_pred, pos=0)
        m_full.update(model=name, cohort="external_full_300", cleaner_version=CLEANER_VERSION, fitted_temperature=T if calibrated else 1.0)
        m_tag = metrics_from(ext_y[taglish_mask], y_ext_pred[taglish_mask], pos=0)
        m_tag.update(model=name, cohort="external_taglish_245", cleaner_version=CLEANER_VERSION, fitted_temperature=T if calibrated else 1.0)
        m_nontag = metrics_from(ext_y[~taglish_mask], y_ext_pred[~taglish_mask], pos=0)
        m_nontag.update(model=name, cohort="external_non_taglish_55", cleaner_version=CLEANER_VERSION, fitted_temperature=T if calibrated else 1.0)

        summary["v2_models"]["external_full"][name] = m_full
        summary["v2_models"]["external_taglish"][name] = m_tag
        summary["v2_models"]["external_non_taglish"][name] = m_nontag

        out_m = args.results_dir / name
        out_m.mkdir(parents=True, exist_ok=True)
        (out_m / "external_metrics_full300.json").write_text(json.dumps(m_full, indent=2), encoding="utf-8")
        (out_m / "external_metrics_taglish245.json").write_text(json.dumps(m_tag, indent=2), encoding="utf-8")
        (out_m / "external_metrics_nontaglish55.json").write_text(json.dumps(m_nontag, indent=2), encoding="utf-8")
        pred_df = pd.DataFrame(
            {
                "id": ext["id"],
                "is_taglish": ext["is_taglish"],
                "y_true": ext_y,
                "y_pred": y_ext_pred,
                "prob_not_credible": p_ext[:, 0],
                "prob_credible": p_ext[:, 1],
            }
        )
        if calibrated:
            pred_df["prob_credible_calibrated"] = [calibrate_p_credible(p, T) for p in p_ext[:, 1]]
        pred_df.to_csv(out_m / "external_predictions.csv", index=False)

    # Include baseline-tfidf-v2 if present
    comp_models = list(model_names)
    base_dir = args.results_dir / "baseline-tfidf"
    if (base_dir / "test_predictions.csv").exists() and (base_dir / "external_predictions.csv").exists():
        b_int = pd.read_csv(base_dir / "test_predictions.csv")
        b_ext = pd.read_csv(base_dir / "external_predictions.csv")
        v2_int_preds["baseline-tfidf-v2"] = b_int["y_pred"].astype(int).values
        v2_ext_preds["baseline-tfidf-v2"] = b_ext["y_pred"].astype(int).values
        comp_models.append("baseline-tfidf-v2")
        summary["baseline_tfidf"] = {
            "internal_full": json.loads((base_dir / "metrics.json").read_text(encoding="utf-8")),
            "external_full": json.loads((base_dir / "external_metrics.json").read_text(encoding="utf-8")),
            "external_taglish": json.loads((base_dir / "external_metrics_taglish245.json").read_text(encoding="utf-8")),
        }

    # 3. Bootstrap CIs & McNemar-Holm across the models
    summary["stats"] = {
        "internal_full_ci95": paired_bootstrap_ci(te["label"].values, v2_int_preds),
        "internal_full_mcnemar_holm": mcnemar_holm(te["label"].values, v2_int_preds, comp_models),
        "external_full_ci95": paired_bootstrap_ci(ext_y, v2_ext_preds),
        "external_full_mcnemar_holm": mcnemar_holm(ext_y, v2_ext_preds, comp_models),
        "external_taglish_ci95": paired_bootstrap_ci(ext_y[taglish_mask], {k: v[taglish_mask] for k, v in v2_ext_preds.items()}),
        "external_taglish_mcnemar_holm": mcnemar_holm(ext_y[taglish_mask], {k: v[taglish_mask] for k, v in v2_ext_preds.items()}, comp_models),
    }

    (args.results_dir / "comparison_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "v2_internal_acc": {k: round(v["accuracy"], 4) for k, v in summary["v2_models"]["internal_full"].items()},
        "v2_taglish245_acc": {k: round(v["accuracy"], 4) for k, v in summary["v2_models"]["external_taglish"].items()},
        "v2_taglish245_macro_f1": {k: round(v["macro_f1"], 4) for k, v in summary["v2_models"]["external_taglish"].items()},
        "defended_mho_acc": {k: round(v["accuracy"], 4) for k, v in summary["defended_checkpoints"]["internal_mutually_held_out"].items()},
        "v2_mho_acc": {k: round(v["accuracy"], 4) for k, v in summary["v2_models"]["internal_mutually_held_out"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
