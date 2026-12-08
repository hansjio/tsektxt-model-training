"""Fine-tune RoBERTa-Tagalog, mBERT, or XLM-RoBERTa on the frozen v2 primary splits.

    python src/train_v2.py --model all
    python src/train_v2.py --model all --max-length 256 --no-save-weights --eval-external data/external/revision_v2_2026-12-07/taglish_test_v2.csv

Reads {train,val,test}.csv (ONLY 'text' and 'label').
Fits temperature scaling strictly on val.csv. Never touches the supplementary test set during training.
Never pushes to Hugging Face.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibrate import calibrate_p_credible, fit_temperature, report as cal_report, write_logits  # noqa: E402
from eval_metrics import metrics_from  # noqa: E402
from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

DEFAULT_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DEFAULT_RESULTS_DIR = ROOT / "results" / "revision_v2_2026-12-07"
DEFAULT_MODELS_DIR = ROOT / "models" / "revision_v2_2026-12-07"


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        w = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = nn.CrossEntropyLoss(weight=w)(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def truncation_rate(tok, texts: list[str], max_length: int) -> float:
    truncated = 0
    for i in range(0, len(texts), 256):
        batch = texts[i : i + 256]
        full = tok(batch, truncation=False, add_special_tokens=True)["input_ids"]
        truncated += sum(len(ids) > max_length for ids in full)
    return float(truncated / max(1, len(texts)))


def build_model_card(name: str, cfg: dict, base: str, m: dict, n_total: int, T: float, maxlen: int, seed: int) -> str:
    t = cfg["training"]
    return f"""---
license: cc-by-nc-4.0
base_model: {base}
language: [tl, en]
pipeline_tag: text-classification
tags: [misinformation-detection, filipino, taglish, credibility-classification]
---
# TsekTxt (Revision v2) - {name} credibility classifier

Binary classifier for Filipino/English news-style text fine-tuned from `{base}` on the audited,
deduplicated v2 primary corpus (`n = {n_total}`, corrected Cruz labels, grouped 70/15/15 splits, cleaner `{CLEANER_VERSION}`).

**Label mapping:** `0 = not_credible`, `1 = credible`.
**Fitted validation temperature:** `T = {T:.4f}` (post-hoc scaling on `val.csv`; Hub checkpoint emits raw logits).

## Hyperparameters
lr `{t['learning_rate']}`, batch `{t['train_batch_size']}`, max `{t['max_epochs']}` epochs (early stopping patience `{t['early_stopping_patience']}` on validation loss), max length `{maxlen}`, weight decay `{t['weight_decay']}`, warmup `{t['warmup_ratio']}`, class-weighted CE `{t['class_weighted_loss']}`, seed `{seed}`.

## Internal test results (n={m['n']}; positive class = not_credible)
| Accuracy | P(not_cred) | R(not_cred) | F1(not_cred) | P(cred) | R(cred) | F1(cred) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| {m['accuracy']:.4f} | {m['precision_not_credible']:.4f} | {m['recall_not_credible']:.4f} | {m['f1_not_credible']:.4f} | {m['precision_credible']:.4f} | {m['recall_credible']:.4f} | {m['f1_credible']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |
"""


def train_one(
    name: str,
    cfg: dict,
    data_dir: Path,
    results_dir: Path,
    models_dir: Path,
    max_length: int,
    seed: int,
    save_weights: bool,
    eval_external: Path | None,
    skip_existing: bool,
) -> dict:
    t = cfg["training"]
    pos = int(cfg["labels"]["positive_label"])
    id2label = {int(k): v for k, v in cfg["labels"]["id2label"].items()}
    label2id = {v: k for k, v in id2label.items()}
    base = cfg["models"][name]

    out = results_dir / name
    out.mkdir(parents=True, exist_ok=True)
    mdir = models_dir / name

    if skip_existing and (out / "metrics.json").exists() and (not save_weights or mdir.exists()):
        existing_m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        print(f"[{name}] skipping existing run in {out}")
        return {
            "temperature": existing_m.get("fitted_temperature", 1.0),
            "metrics": existing_m,
            "cal_before": existing_m.get("calibration_before", {}),
            "cal_after": existing_m.get("calibration_after", {}),
        }

    set_seed(seed)

    tr = pd.read_csv(data_dir / "train.csv")
    va = pd.read_csv(data_dir / "val.csv")
    te = pd.read_csv(data_dir / "test.csv")

    tok = AutoTokenizer.from_pretrained(base)

    def enc(df: pd.DataFrame) -> Dataset:
        clean_df = df[["text", "label"]].copy()
        clean_df["text"] = clean_df["text"].fillna("").astype(str)
        ds = Dataset.from_pandas(clean_df.reset_index(drop=True))
        return ds.map(
            lambda b: tok(b["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )

    ds_tr, ds_va, ds_te = enc(tr), enc(va), enc(te)
    counts = tr["label"].value_counts().to_dict()
    weights = (
        torch.tensor([len(tr) / (2.0 * counts[0]), len(tr) / (2.0 * counts[1])], dtype=torch.float)
        if t["class_weighted_loss"]
        else None
    )

    trunc_rates = {
        "train": truncation_rate(tok, tr["text"].astype(str).tolist(), max_length),
        "val": truncation_rate(tok, va["text"].astype(str).tolist(), max_length),
        "test": truncation_rate(tok, te["text"].astype(str).tolist(), max_length),
    }

    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, id2label=id2label, label2id=label2id
    )
    ckpt_dir = out / "checkpoints"
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=float(t["learning_rate"]),
        per_device_train_batch_size=int(t["train_batch_size"]),
        per_device_eval_batch_size=int(t["eval_batch_size"]),
        num_train_epochs=int(t["max_epochs"]),
        weight_decay=float(t["weight_decay"]),
        warmup_ratio=float(t["warmup_ratio"]),
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        seed=seed,
        report_to="none",
        logging_strategy="epoch",
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        data_collator=DataCollatorWithPadding(tok),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=int(t["early_stopping_patience"]))],
        class_weights=weights,
    )
    trainer.train()
    (out / "training_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")

    # Logits on val & test
    va_pred = trainer.predict(ds_va)
    te_pred = trainer.predict(ds_te)
    va_logits = np.asarray(va_pred.predictions, dtype=float)
    te_logits = np.asarray(te_pred.predictions, dtype=float)
    write_logits(out / "val_logits.csv", va["id"].tolist(), va["label"].tolist(), va_logits)
    write_logits(out / "test_logits.csv", te["id"].tolist(), te["label"].tolist(), te_logits)

    # Temperature scaling fitted ONLY on validation logits
    T = float(fit_temperature(va_logits, va["label"].values))
    cal_before, _ = cal_report(te_logits, te["label"].values, 1.0)
    cal_after, y_pred = cal_report(te_logits, te["label"].values, T)

    probs_raw = torch.softmax(torch.tensor(te_logits), -1).numpy()
    probs_cal = torch.softmax(torch.tensor(te_logits / T), -1).numpy()

    m = metrics_from(te["label"].values, y_pred, pos)
    m.update(
        model=name,
        base_model=base,
        cleaner_version=CLEANER_VERSION,
        max_length=max_length,
        seed=seed,
        tokenizer_name_or_path=getattr(tok, "name_or_path", base),
        class_weights=[float(x) for x in weights.tolist()] if weights is not None else None,
        truncation_rates=trunc_rates,
        fitted_temperature=T,
        calibration_before=cal_before,
        calibration_after=cal_after,
    )
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "id": te["id"],
            "y_true": te["label"],
            "y_pred": y_pred,
            "prob_not_credible": probs_raw[:, 0],
            "prob_credible": probs_raw[:, 1],
            "prob_credible_calibrated": probs_cal[:, 1],
        }
    ).to_csv(out / "test_predictions.csv", index=False)

    (out / "MODEL_CARD.md").write_text(
        build_model_card(name, cfg, base, m, len(tr) + len(va) + len(te), T, max_length, seed),
        encoding="utf-8",
    )

    if eval_external and eval_external.exists():
        ext_df = pd.read_csv(eval_external)
        ext_texts = [clean_text(s) for s in ext_df["text"].astype(str).tolist()]
        ext_ds = Dataset.from_dict({"text": ext_texts}).map(
            lambda b: tok(b["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )
        ext_out = trainer.predict(ext_ds)
        ext_logits = np.asarray(ext_out.predictions, dtype=float)
        ext_probs = torch.softmax(torch.tensor(ext_logits), -1).numpy()
        ext_y_pred = ext_probs.argmax(1)
        ext_y_true = ext_df["label"].astype(int).values
        m_ext_300 = metrics_from(ext_y_true, ext_y_pred, pos)
        m_ext_300.update(model=name, cohort="external_full_300", max_length=max_length, seed=seed)
        (out / "external_metrics_full300.json").write_text(json.dumps(m_ext_300, indent=2), encoding="utf-8")
        if "is_taglish" in ext_df.columns:
            tm = ext_df["is_taglish"].astype(bool).values
            m_tag = metrics_from(ext_y_true[tm], ext_y_pred[tm], pos)
            m_tag.update(model=name, cohort="external_taglish_245", max_length=max_length, seed=seed)
            (out / "external_metrics_taglish245.json").write_text(json.dumps(m_tag, indent=2), encoding="utf-8")
            m_nontag = metrics_from(ext_y_true[~tm], ext_y_pred[~tm], pos)
            m_nontag.update(model=name, cohort="external_non_taglish_55", max_length=max_length, seed=seed)
            (out / "external_metrics_nontaglish55.json").write_text(json.dumps(m_nontag, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "id": ext_df["id"],
                "is_taglish": ext_df["is_taglish"] if "is_taglish" in ext_df.columns else True,
                "y_true": ext_y_true,
                "y_pred": ext_y_pred,
                "prob_not_credible": ext_probs[:, 0],
                "prob_credible": ext_probs[:, 1],
                "prob_credible_calibrated": [calibrate_p_credible(p, T) for p in ext_probs[:, 1]],
            }
        ).to_csv(out / "external_predictions.csv", index=False)

    if save_weights:
        mdir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(mdir))
        tok.save_pretrained(str(mdir))

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"temperature": T, "metrics": m, "cal_before": cal_before, "cal_after": cal_after}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["roberta-tagalog", "mbert", "xlmr", "all"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-save-weights", action="store_true")
    ap.add_argument("--eval-external", type=Path, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    max_length = int(args.max_length or cfg["training"]["max_length"])
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    save_weights = not args.no_save_weights

    names = list(cfg["models"]) if args.model == "all" else [args.model]
    args.results_dir.mkdir(parents=True, exist_ok=True)

    import datasets
    import transformers

    env = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cleaner_version": CLEANER_VERSION,
        "max_length": max_length,
        "seed": seed,
    }
    (args.results_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    cal_file = args.results_dir / "calibration.json"
    cal_data = (
        json.loads(cal_file.read_text(encoding="utf-8"))
        if cal_file.exists()
        else {"temperatures": {}, "seed": seed, "max_length": max_length, "fitted_on": "val.csv"}
    )
    cal_rep_file = args.results_dir / "calibration_report.json"
    cal_rep = json.loads(cal_rep_file.read_text(encoding="utf-8")) if cal_rep_file.exists() else {}

    for name in names:
        res = train_one(
            name, cfg, args.data_dir, args.results_dir, args.models_dir,
            max_length=max_length, seed=seed, save_weights=save_weights,
            eval_external=args.eval_external, skip_existing=args.skip_existing,
        )
        cal_data["temperatures"][name] = res["temperature"]
        cal_data["date_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cal_rep[name] = {"before": res["cal_before"], "after": res["cal_after"]}
        print(f"[{name}] test accuracy={res['metrics']['accuracy']:.4f} macro_f1={res['metrics']['macro_f1']:.4f} T={res['temperature']:.4f}")

    cal_file.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")
    cal_rep_file.write_text(json.dumps(cal_rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
