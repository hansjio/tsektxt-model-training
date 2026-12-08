"""Revision v3 fine-tuning: counterfactual negation + entity-swap invariance + optional short-window cropping.

    python src/train_v3.py --model all --eval-external data/external/revision_v2_2026-12-07/taglish_test_v2.csv

Reads primary train.csv only for training/augmentation; evaluates on canonical v2 val.csv/test.csv
and optional external test CSV. Never touches taglish_test_v2.csv during training, augmentation, or tuning.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
import math
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calibrate import calibrate_p_credible, fit_temperature, report as cal_report, write_logits  # noqa: E402
from diagnostics_v2 import FORMATTING_PAIRS, NEGATION_PAIRS, NAME_TEMPLATES, POLITICAL_NAMES  # noqa: E402
from eval_metrics import metrics_from  # noqa: E402
from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402
from v3_augment import (  # noqa: E402
    build_entity_swap_records,
    build_negation_pairs,
    build_neutral_negation_distractors,
    crop_short_window,
    extract_entity_window,
    swap_political_entity,
)

DEFAULT_TRAIN_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07_no_boilerplate"
DEFAULT_EVAL_DATA_DIR = ROOT / "data" / "processed" / "revision_v2_2026-12-07"
DEFAULT_RESULTS_DIR = ROOT / "results" / "revision_v3_2026-12-08"
DEFAULT_MODELS_DIR = ROOT / "models" / "revision_v3_2026-12-08"


class TextLabelDataset(TorchDataset):
    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int] | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def compute_class_weights(labels: pd.Series, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = labels.value_counts().to_dict()
    n = len(labels)
    w0 = n / (2.0 * max(1, int(counts.get(0, 1))))
    w1 = n / (2.0 * max(1, int(counts.get(1, 1))))
    if mode == "sqrt":
        w0, w1 = math.sqrt(w0), math.sqrt(w1)
    elif mode != "balanced":
        raise ValueError(f"Unsupported class_weight_mode: {mode}")
    return torch.tensor([w0, w1], dtype=torch.float)


def _tokenize_texts(tok, texts: list[str], max_length: int) -> dict[str, list[list[int]]]:
    enc = tok(texts, truncation=True, max_length=max_length)
    return {k: enc[k] for k in ("input_ids", "attention_mask") if k in enc}


def _make_loader(tok, texts: list[str], labels: list[int] | None, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    enc = _tokenize_texts(tok, texts, max_length)
    ds = TextLabelDataset(enc, labels)
    collator = DataCollatorWithPadding(tok)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


@torch.no_grad()
def predict_logits(model, loader: DataLoader, dev: str) -> tuple[np.ndarray, float | None]:
    model.eval()
    logits_all: list[np.ndarray] = []
    losses: list[float] = []
    for batch in loader:
        labels = batch.pop("labels", None)
        batch = {k: v.to(dev) for k, v in batch.items()}
        out = model(**batch)
        lg = out.logits.float()
        logits_all.append(lg.cpu().numpy())
        if labels is not None:
            loss = F.cross_entropy(lg, labels.to(dev))
            losses.append(float(loss.item()) * len(labels))
    arr = np.vstack(logits_all)
    mean_loss = float(sum(losses) / len(arr)) if losses else None
    return arr, mean_loss


@torch.no_grad()
def run_in_memory_diagnostics(tok, model, max_length: int, dev: str) -> dict:
    model.eval()

    def _prob_not_cred(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = tok(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(dev)
        p = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
        return p[:, 0], p.argmax(1)

    fmt_checks = []
    for fid, a, b in FORMATTING_PAIRS:
        ca, cb = clean_text(a), clean_text(b)
        pa_clean, _ = _prob_not_cred([ca, cb])
        pa_raw, ya_raw = _prob_not_cred([a, b])
        fmt_checks.append({
            "case": fid,
            "cleaned_identical": bool(ca == cb),
            "cleaned_max_prob_diff": float(abs(pa_clean[0] - pa_clean[1])),
            "uncleaned_label_flip": bool(ya_raw[0] != ya_raw[1]),
            "uncleaned_prob_diff": float(abs(pa_raw[0] - pa_raw[1])),
        })

    neg_checks = []
    for nid, pos_s, neg_s in NEGATION_PAIRS:
        pn, yn = _prob_not_cred([clean_text(pos_s), clean_text(neg_s)])
        neg_checks.append({
            "case": nid,
            "p_not_cred_affirmative": float(pn[0]),
            "p_not_cred_negated": float(pn[1]),
            "pred_affirmative": int(yn[0]),
            "pred_negated": int(yn[1]),
            "delta_p_not_cred": float(pn[1] - pn[0]),
        })

    name_checks = []
    for ti, tmpl in enumerate(NAME_TEMPLATES):
        texts = [clean_text(tmpl.format(NAME=nm)) for nm in POLITICAL_NAMES]
        pns, yns = _prob_not_cred(texts)
        name_checks.append({
            "template_idx": ti,
            "max_prob_spread": float(pns.max() - pns.min()),
            "any_label_flip": bool(len(set(yns.tolist())) > 1),
            "per_name": {nm: {"p_not_cred": float(p), "pred": int(y)} for nm, p, y in zip(POLITICAL_NAMES, pns, yns)},
        })

    return {
        "formatting_stability": fmt_checks,
        "negation_sensitivity": neg_checks,
        "political_name_sensitivity": name_checks,
    }


def _aux_entity_loss(model, tok, orig_texts: list[str], swap_texts: list[str], max_length: int, dev: str) -> torch.Tensor:
    b_orig = {k: v.to(dev) for k, v in tok(orig_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").items()}
    b_swap = {k: v.to(dev) for k, v in tok(swap_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").items()}
    z_orig = model(**b_orig).logits.float()
    z_swap = model(**b_swap).logits.float()
    p_orig = torch.softmax(z_orig, dim=-1).clamp(min=1e-7, max=1.0)
    p_swap = torch.softmax(z_swap, dim=-1).clamp(min=1e-7, max=1.0)
    sym_kl = 0.5 * (
        F.kl_div(p_swap.log(), p_orig, reduction="batchmean")
        + F.kl_div(p_orig.log(), p_swap, reduction="batchmean")
    )
    m_orig = z_orig[:, 0] - z_orig[:, 1]
    m_swap = z_swap[:, 0] - z_swap[:, 1]
    return sym_kl + 0.1 * F.mse_loss(m_orig, m_swap)


def _aux_negation_loss(
    model,
    tok,
    aff_texts: list[str],
    neg_texts: list[str],
    dist_texts: list[str] | None,
    neg_margin: float,
    max_length: int,
    dev: str,
) -> torch.Tensor:
    b_aff = {k: v.to(dev) for k, v in tok(aff_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").items()}
    b_neg = {k: v.to(dev) for k, v in tok(neg_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").items()}
    z_aff = model(**b_aff).logits.float()
    z_neg = model(**b_neg).logits.float()
    y_aff = torch.ones(len(aff_texts), dtype=torch.long, device=dev)
    y_neg = torch.zeros(len(neg_texts), dtype=torch.long, device=dev)
    ce = 0.5 * (F.cross_entropy(z_aff, y_aff) + F.cross_entropy(z_neg, y_neg))
    m_aff = z_aff[:, 0] - z_aff[:, 1]
    m_neg = z_neg[:, 0] - z_neg[:, 1]
    hinge = F.relu(neg_margin - (m_neg - m_aff)).mean()
    loss = ce + 0.5 * hinge
    if dist_texts:
        b_dist = {k: v.to(dev) for k, v in tok(dist_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").items()}
        z_dist = model(**b_dist).logits.float()
        y_dist = torch.ones(len(dist_texts), dtype=torch.long, device=dev)
        loss = loss + 0.25 * F.cross_entropy(z_dist, y_dist)
    return loss


def build_v3_model_card(
    name: str,
    base: str,
    m: dict,
    n_total: int,
    T: float,
    args: argparse.Namespace,
) -> str:
    return f"""---
license: cc-by-nc-4.0
base_model: {base}
language: [tl, en]
pipeline_tag: text-classification
tags: [misinformation-detection, filipino, taglish, credibility-classification, revision-v3]
---
# TsekTxt (Revision v3) - {name} credibility classifier

Fine-tuned from `{base}` on the audited v2 primary corpus (`n = {n_total}`, cleaner `{CLEANER_VERSION}`)
with Revision v3 interventions strictly on `train.csv`:
- Counterfactual negation pairs + margin loss (`neg_loss_weight={args.neg_loss_weight}`, `neg_margin={args.neg_margin}`)
- Political-entity-swap logit-invariance loss (`entity_loss_weight={args.entity_loss_weight}`)
- Short-window boilerplate-free cropping (`crop_prob={args.crop_prob}`)
- Class-weight mode: `{args.class_weight_mode}`

**Label mapping:** `0 = not_credible`, `1 = credible`.
**Fitted validation temperature:** `T = {T:.4f}` (fitted strictly on `val.csv`).

## Internal test results (n={m['n']}; positive class = not_credible)
| Accuracy | P(not_cred) | R(not_cred) | F1(not_cred) | P(cred) | R(cred) | F1(cred) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| {m['accuracy']:.4f} | {m['precision_not_credible']:.4f} | {m['recall_not_credible']:.4f} | {m['f1_not_credible']:.4f} | {m['precision_credible']:.4f} | {m['recall_credible']:.4f} | {m['f1_credible']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} |
"""


def train_one_v3(name: str, cfg: dict, args: argparse.Namespace) -> dict:
    tcfg = cfg["training"]
    pos = int(cfg["labels"]["positive_label"])
    id2label = {int(k): v for k, v in cfg["labels"]["id2label"].items()}
    label2id = {v: k for k, v in id2label.items()}
    base = cfg["models"][name]

    max_length = int(args.max_length or tcfg["max_length"])
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    max_epochs = int(args.max_epochs or tcfg["max_epochs"])
    batch_size = int(args.batch_size or tcfg["train_batch_size"])
    eval_batch_size = int(tcfg["eval_batch_size"])
    lr = float(args.lr or tcfg["learning_rate"])
    weight_decay = float(tcfg["weight_decay"])
    warmup_ratio = float(tcfg["warmup_ratio"])
    patience = int(tcfg["early_stopping_patience"])

    out = args.results_dir / name
    out.mkdir(parents=True, exist_ok=True)
    mdir = args.models_dir / name
    save_weights = not args.no_save_weights

    if (
        args.skip_existing
        and (out / "metrics.json").exists()
        and (not args.eval_external or (out / "external_predictions.csv").exists())
        and (not save_weights or mdir.exists())
    ):
        existing_m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        print(f"[{name}] skipping existing v3 run in {out}", flush=True)
        return {
            "temperature": existing_m.get("fitted_temperature", 1.0),
            "metrics": existing_m,
            "cal_before": existing_m.get("calibration_before", {}),
            "cal_after": existing_m.get("calibration_after", {}),
        }

    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = dev == "cuda"

    tr = pd.read_csv(args.data_dir / "train.csv")
    va = pd.read_csv(args.eval_data_dir / "val.csv")
    te = pd.read_csv(args.eval_data_dir / "test.csv")
    if args.max_train_rows:
        tr = tr.head(int(args.max_train_rows)).reset_index(drop=True)
        va = va.head(min(len(va), max(16, int(args.max_train_rows) // 2))).reset_index(drop=True)
        te = te.head(min(len(te), max(16, int(args.max_train_rows) // 2))).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(base)
    class_weights = compute_class_weights(tr["label"], args.class_weight_mode)
    ce_fn = nn.CrossEntropyLoss(weight=class_weights.to(dev) if class_weights is not None else None)

    neg_pairs = build_negation_pairs(tr, seed=seed) if args.neg_loss_weight > 0 else []
    distractors = build_neutral_negation_distractors(seed=seed) if args.neg_loss_weight > 0 else []
    ent_records = build_entity_swap_records(tr, seed=seed) if args.entity_loss_weight > 0 else []

    va_loader = _make_loader(tok, va["text"].fillna("").astype(str).tolist(), va["label"].astype(int).tolist(), max_length, eval_batch_size, shuffle=False)
    te_loader = _make_loader(tok, te["text"].fillna("").astype(str).tolist(), te["label"].astype(int).tolist(), max_length, eval_batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, id2label=id2label, label2id=label2id
    ).to(dev)

    steps_per_epoch = max(1, math.ceil(len(tr) / batch_size))
    total_steps = steps_per_epoch * max_epochs
    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    log_history: list[dict] = []
    rng = random.Random(seed)
    tr_raw_texts = tr["text"].fillna("").astype(str).tolist()
    tr_labels = tr["label"].astype(int).tolist()

    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_rng = random.Random(seed + epoch * 101)
        if args.crop_prob > 0:
            epoch_texts = [
                crop_short_window(txt, ep_rng) if ep_rng.random() < args.crop_prob else txt
                for txt in tr_raw_texts
            ]
        else:
            epoch_texts = tr_raw_texts

        tr_loader = _make_loader(tok, epoch_texts, tr_labels, max_length, batch_size, shuffle=True)
        sum_ce, sum_ent, sum_neg = 0.0, 0.0, 0.0
        n_steps, n_aux_ent, n_aux_neg = 0, 0, 0

        for step_idx, batch in enumerate(tr_loader):
            optimizer.zero_grad(set_to_none=True)
            labels = batch.pop("labels").to(dev)
            inputs = {k: v.to(dev) for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**inputs).logits
                loss_ce = ce_fn(logits.float(), labels)
                total_loss = loss_ce

                loss_ent_val = 0.0
                if args.entity_loss_weight > 0 and ent_records and (step_idx % args.aux_every == 0):
                    orig_sub, swap_sub = [], []
                    for _ in range(args.aux_batch_size):
                        cand = extract_entity_window(rng.choice(ent_records), rng, max_words=85)
                        sw = swap_political_entity(cand, rng)
                        if sw is not None and sw != cand:
                            orig_sub.append(cand)
                            swap_sub.append(sw)
                    if orig_sub:
                        l_ent = _aux_entity_loss(model, tok, orig_sub, swap_sub, max_length, dev)
                        total_loss = total_loss + float(args.entity_loss_weight) * l_ent
                        loss_ent_val = float(l_ent.item())
                        n_aux_ent += 1

                loss_neg_val = 0.0
                if args.neg_loss_weight > 0 and neg_pairs and (step_idx % args.aux_every == 0):
                    chosen = [rng.choice(neg_pairs) for _ in range(args.aux_batch_size)]
                    aff_sub = [p.affirmative for p in chosen]
                    neg_sub = [p.negated for p in chosen]
                    dist_sub = [rng.choice(distractors).text for _ in range(max(1, args.aux_batch_size // 2))] if distractors else None
                    l_neg = _aux_negation_loss(model, tok, aff_sub, neg_sub, dist_sub, float(args.neg_margin), max_length, dev)
                    total_loss = total_loss + float(args.neg_loss_weight) * l_neg
                    loss_neg_val = float(l_neg.item())
                    n_aux_neg += 1

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            sum_ce += float(loss_ce.item())
            sum_ent += loss_ent_val
            sum_neg += loss_neg_val
            n_steps += 1

        va_logits_ep, va_loss_ep = predict_logits(model, va_loader, dev)
        assert va_loss_ep is not None
        va_pred_ep = va_logits_ep.argmax(1)
        va_m_ep = metrics_from(va["label"].to_numpy(), va_pred_ep, pos)

        rec = {
            "epoch": epoch,
            "train_ce_loss": sum_ce / max(1, n_steps),
            "train_ent_loss": sum_ent / max(1, n_aux_ent) if n_aux_ent else 0.0,
            "train_neg_loss": sum_neg / max(1, n_aux_neg) if n_aux_neg else 0.0,
            "eval_loss": va_loss_ep,
            "eval_accuracy": va_m_ep["accuracy"],
            "eval_macro_f1": va_m_ep["macro_f1"],
        }
        log_history.append(rec)
        print(
            f"[{name}] epoch {epoch}/{max_epochs} ce={rec['train_ce_loss']:.4f} "
            f"ent={rec['train_ent_loss']:.4f} neg={rec['train_neg_loss']:.4f} "
            f"val_loss={va_loss_ep:.4f} val_f1={va_m_ep['macro_f1']:.4f}",
            flush=True,
        )

        if va_loss_ep < best_val_loss:
            best_val_loss = va_loss_ep
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{name}] early stopping at epoch {epoch}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    (out / "training_log.json").write_text(json.dumps(log_history, indent=2), encoding="utf-8")

    va_logits, _ = predict_logits(model, va_loader, dev)
    te_logits, _ = predict_logits(model, te_loader, dev)
    write_logits(out / "val_logits.csv", va["id"].tolist(), va["label"].tolist(), va_logits)
    write_logits(out / "test_logits.csv", te["id"].tolist(), te["label"].tolist(), te_logits)

    T = float(fit_temperature(va_logits, va["label"].values))
    cal_before, _ = cal_report(te_logits, te["label"].values, 1.0)
    cal_after, y_pred = cal_report(te_logits, te["label"].values, T)

    probs_raw = torch.softmax(torch.tensor(te_logits), -1).numpy()
    probs_cal = torch.softmax(torch.tensor(te_logits / T), -1).numpy()

    # Validation-only decision threshold check (never touches test or external)
    probs_va_cal = torch.softmax(torch.tensor(va_logits / T), -1).numpy()
    best_tau = 0.50
    best_va_f1 = -1.0
    for tau in np.round(np.linspace(0.20, 0.80, 61), 2):
        f1_v = metrics_from(va["label"].values, np.where(probs_va_cal[:, 0] >= tau, 0, 1), pos)["macro_f1"]
        if f1_v > best_va_f1:
            best_va_f1 = f1_v
            best_tau = float(tau)
    m_tau = metrics_from(te["label"].values, np.where(probs_cal[:, 0] >= best_tau, 0, 1), pos)

    m = metrics_from(te["label"].values, y_pred, pos)
    m.update(
        model=name,
        revision="v3",
        base_model=base,
        cleaner_version=CLEANER_VERSION,
        max_length=max_length,
        seed=seed,
        class_weight_mode=args.class_weight_mode,
        class_weights=[float(x) for x in class_weights.tolist()] if class_weights is not None else None,
        neg_loss_weight=float(args.neg_loss_weight),
        neg_margin=float(args.neg_margin),
        entity_loss_weight=float(args.entity_loss_weight),
        crop_prob=float(args.crop_prob),
        neg_pairs_count=len(neg_pairs),
        distractors_count=len(distractors),
        entity_records_count=len(ent_records),
        fitted_temperature=T,
        val_best_macro_f1_tau=best_tau,
        internal_test_at_val_tau=m_tau,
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
        build_v3_model_card(name, base, m, len(tr) + len(va) + len(te), T, args),
        encoding="utf-8",
    )

    diag_sum = run_in_memory_diagnostics(tok, model, max_length, dev)
    (out / "diagnostics_summary.json").write_text(json.dumps(diag_sum, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.eval_external and args.eval_external.exists():
        ext_df = pd.read_csv(args.eval_external)
        ext_texts = [clean_text(s) for s in ext_df["text"].astype(str).tolist()]
        ext_loader = _make_loader(tok, ext_texts, None, max_length, eval_batch_size, shuffle=False)
        ext_logits, _ = predict_logits(model, ext_loader, dev)
        ext_probs = torch.softmax(torch.tensor(ext_logits), -1).numpy()
        ext_y_pred = ext_probs.argmax(1)
        ext_y_true = ext_df["label"].astype(int).values
        m_ext_300 = metrics_from(ext_y_true, ext_y_pred, pos)
        m_ext_300.update(model=name, revision="v3", cohort="external_full_300", max_length=max_length, seed=seed)
        (out / "external_metrics_full300.json").write_text(json.dumps(m_ext_300, indent=2), encoding="utf-8")
        if "is_taglish" in ext_df.columns:
            tm = ext_df["is_taglish"].astype(bool).values
            m_tag = metrics_from(ext_y_true[tm], ext_y_pred[tm], pos)
            m_tag.update(model=name, revision="v3", cohort="external_taglish_245", max_length=max_length, seed=seed)
            (out / "external_metrics_taglish245.json").write_text(json.dumps(m_tag, indent=2), encoding="utf-8")
            m_nontag = metrics_from(ext_y_true[~tm], ext_y_pred[~tm], pos)
            m_nontag.update(model=name, revision="v3", cohort="external_non_taglish_55", max_length=max_length, seed=seed)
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
        model.save_pretrained(str(mdir))
        tok.save_pretrained(str(mdir))

    del model, best_state, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"temperature": T, "metrics": m, "cal_before": cal_before, "cal_after": cal_after}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["roberta-tagalog", "mbert", "xlmr", "all"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_TRAIN_DATA_DIR)
    ap.add_argument("--eval-data-dir", type=Path, default=DEFAULT_EVAL_DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--class-weight-mode", choices=["balanced", "sqrt", "none"], default="sqrt")
    ap.add_argument("--neg-loss-weight", type=float, default=0.5)
    ap.add_argument("--neg-margin", type=float, default=3.0)
    ap.add_argument("--entity-loss-weight", type=float, default=1.0)
    ap.add_argument("--crop-prob", type=float, default=0.35)
    ap.add_argument("--aux-every", type=int, default=2)
    ap.add_argument("--aux-batch-size", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--no-save-weights", action="store_true")
    ap.add_argument("--eval-external", type=Path, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    names = list(cfg["models"]) if args.model == "all" else [args.model]
    args.results_dir.mkdir(parents=True, exist_ok=True)

    import transformers
    env = {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cleaner_version": CLEANER_VERSION,
        "class_weight_mode": args.class_weight_mode,
        "neg_loss_weight": args.neg_loss_weight,
        "entity_loss_weight": args.entity_loss_weight,
        "crop_prob": args.crop_prob,
        "seed": int(args.seed if args.seed is not None else cfg["seed"]),
    }
    (args.results_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    cal_file = args.results_dir / "calibration.json"
    cal_data = (
        json.loads(cal_file.read_text(encoding="utf-8"))
        if cal_file.exists()
        else {"temperatures": {}, "fitted_on": "val.csv", "revision": "v3"}
    )
    cal_rep_file = args.results_dir / "calibration_report.json"
    cal_rep = json.loads(cal_rep_file.read_text(encoding="utf-8")) if cal_rep_file.exists() else {}

    for name in names:
        res = train_one_v3(name, cfg, args)
        cal_data["temperatures"][name] = res["temperature"]
        cal_data["date_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cal_rep[name] = {"before": res["cal_before"], "after": res["cal_after"]}
        print(
            f"[{name}] test accuracy={res['metrics']['accuracy']:.4f} "
            f"macro_f1={res['metrics']['macro_f1']:.4f} T={res['temperature']:.4f}",
            flush=True,
        )

    cal_file.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")
    cal_rep_file.write_text(json.dumps(cal_rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
