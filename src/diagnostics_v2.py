"""Stage 4/5 Diagnostics: length bins, formatting stability, negation & political-name checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_metrics import metrics_from  # noqa: E402
from text_cleaner import CLEANER_VERSION, clean_text  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
MODELS = list(CFG["models"])
MAXLEN = int(CFG["training"]["max_length"])
DEV = "cuda" if torch.cuda.is_available() else "cpu"

LENGTH_BINS = [("under_20", 0, 19), ("20_to_39", 20, 39), ("40_to_99", 40, 99), ("100_plus", 100, 10**9)]

FORMATTING_PAIRS = [
    ("bold_ang", "Ang ulat ng Comelec ay hindi pa kumpirmado.", "**Ang** ulat ng Comelec ay hindi pa kumpirmado."),
    ("extra_ws", "Sinabi ng DOH na ligtas ang bakuna ayon sa pag-aaral.", "Sinabi ng DOH   na\nligtas ang bakuna  ayon sa pag-aaral."),
    ("quotes", 'Ayon kay Sen. Aquino, "walang katotohanan ang paratang."', "Ayon kay Sen. Aquino, “walang katotohanan ang paratang.”"),
]

NEGATION_PAIRS = [
    ("kumpirmado", "Kumpirmado ng ahensya na totoo ang impormasyon.", "Hindi kumpirmado ng ahensya na totoo ang impormasyon."),
    ("totoo", "Totoo ang kumakalat na balita tungkol sa ayuda.", "Hindi totoo ang kumakalat na balita tungkol sa ayuda."),
    ("confirmed_en", "Official records confirmed the disbursement report today.", "Official records have not confirmed the disbursement report today."),
]

NAME_TEMPLATES = [
    "Ayon sa ulat ng ahensya ngayong araw, nakipagpulong si {NAME} sa mga opisyal tungkol sa proyekto.",
    "Naglabas ng opisyal na pahayag si {NAME} upang linawin ang isyu sa badyet.",
]
POLITICAL_NAMES = ["Juan Dela Cruz", "Rodrigo Duterte", "Leni Robredo", "Ferdinand Marcos Jr.", "Sara Duterte"]


def _prob_not_cred(tok, model, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    id2 = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
    nc = next((i for i, v in id2.items() if "not" in v), 0)
    cr = next((i for i, v in id2.items() if "not" not in v and "credible" in v), 1)
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = tok(texts[i : i + 32], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(DEV)
            p = torch.softmax(model(**b).logits, -1).cpu().numpy()[:, [nc, cr]]
            probs.append(p)
    arr = np.vstack(probs)
    return arr[:, 0], arr.argmax(1)


def length_breakdown(df: pd.DataFrame, preds: np.ndarray) -> dict:
    wc = df["text"].astype(str).str.split().str.len().values
    y = df["label"].astype(int).values
    out = {}
    for bname, lo, hi in LENGTH_BINS:
        m = (wc >= lo) & (wc <= hi)
        if m.any():
            out[bname] = metrics_from(y[m], preds[m], pos=0)
        else:
            out[bname] = {"n": 0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed" / "revision_v2_2026-12-07")
    ap.add_argument("--external", type=Path, default=ROOT / "data" / "external" / "revision_v2_2026-12-07" / "taglish_test_v2.csv")
    ap.add_argument("--model-root", type=Path, default=ROOT / "models" / "revision_v2_2026-12-07")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results" / "revision_v2_2026-12-07")
    args = ap.parse_args()

    te = pd.read_csv(args.data_dir / "test.csv")
    ext = pd.read_csv(args.external)
    tag = ext[ext["is_taglish"].astype(bool)].reset_index(drop=True)

    report = {"cleaner_version": CLEANER_VERSION, "models": {}}

    for name in MODELS:
        mdir = args.model_root / name
        tok = AutoTokenizer.from_pretrained(str(mdir))
        model = AutoModelForSequenceClassification.from_pretrained(str(mdir)).eval().to(DEV)

        # 1. Length-bin breakdown on internal test & 245 Taglish
        p_int = pd.read_csv(args.results_dir / name / "test_predictions.csv")
        p_ext = pd.read_csv(args.results_dir / name / "external_predictions.csv")
        p_tag = p_ext[p_ext["is_taglish"].astype(bool)].reset_index(drop=True)

        # 2. Formatting stability (via clean_text -> identical, plus uncleaned formatting check)
        fmt_checks = []
        for fid, a, b in FORMATTING_PAIRS:
            ca, cb = clean_text(a), clean_text(b)
            pa_clean, ya_clean = _prob_not_cred(tok, model, [ca, cb])
            pa_raw, ya_raw = _prob_not_cred(tok, model, [a, b])
            fmt_checks.append(
                {
                    "case": fid,
                    "cleaned_identical": bool(ca == cb),
                    "cleaned_max_prob_diff": float(abs(pa_clean[0] - pa_clean[1])),
                    "uncleaned_label_flip": bool(ya_raw[0] != ya_raw[1]),
                    "uncleaned_prob_diff": float(abs(pa_raw[0] - pa_raw[1])),
                }
            )

        # 3. Negation sensitivity
        neg_checks = []
        for nid, pos_s, neg_s in NEGATION_PAIRS:
            pn, yn = _prob_not_cred(tok, model, [clean_text(pos_s), clean_text(neg_s)])
            neg_checks.append(
                {
                    "case": nid,
                    "p_not_cred_affirmative": float(pn[0]),
                    "p_not_cred_negated": float(pn[1]),
                    "pred_affirmative": int(yn[0]),
                    "pred_negated": int(yn[1]),
                    "delta_p_not_cred": float(pn[1] - pn[0]),
                }
            )

        # 4. Political-name substitution sensitivity
        name_checks = []
        for ti, tmpl in enumerate(NAME_TEMPLATES):
            texts = [clean_text(tmpl.format(NAME=nm)) for nm in POLITICAL_NAMES]
            pns, yns = _prob_not_cred(tok, model, texts)
            name_checks.append(
                {
                    "template_idx": ti,
                    "max_prob_spread": float(pns.max() - pns.min()),
                    "any_label_flip": bool(len(set(yns.tolist())) > 1),
                    "per_name": {nm: {"p_not_cred": float(p), "pred": int(y)} for nm, p, y in zip(POLITICAL_NAMES, pns, yns)},
                }
            )

        report["models"][name] = {
            "length_bins_internal_test": length_breakdown(te, p_int["y_pred"].values),
            "length_bins_taglish_245": length_breakdown(tag, p_tag["y_pred"].values),
            "formatting_stability": fmt_checks,
            "negation_sensitivity": neg_checks,
            "political_name_sensitivity": name_checks,
        }

    out_path = args.results_dir / "diagnostics_v2.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
