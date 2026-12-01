"""Evaluate a trained model on the external Taglish election test set (never used in training).

    python src/evaluate_external.py --model xlmr --csv data/external/taglish_test.csv
CSV needs columns: id, text, label  (1 = credible, 0 = not credible).
external_predictions.csv keeps the raw softmax prob_credible and, when results/calibration.json exists (src/calibrate.py,
fitted on the internal validation split), adds prob_credible_calibrated. Predictions and metrics use the raw argmax, which
temperature scaling never changes. The Taglish set is never used to fit anything.
"""
import argparse, json
from pathlib import Path
import pandas as pd, torch, yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from eval_metrics import metrics_from
from calibrate import calibrate_p_credible, load_temperature


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["roberta-tagalog", "mbert", "xlmr"])
    ap.add_argument("--csv", required=True); ap.add_argument("--model-dir", default=None, help="override model folder (tests)"); ap.add_argument("--out-dir", default="results"); ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    df = pd.read_csv(a.csv)
    local = Path("models") / a.model
    mdir = a.model_dir or (local if local.exists() else f"{cfg['hub']['user']}/{cfg['hub']['repo_names'][a.model]}")  # fall back to Hugging Face
    tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForSequenceClassification.from_pretrained(mdir).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev); probs = []
    for i in range(0, len(df), 32):
        b = tok(df.text.iloc[i:i + 32].tolist(), truncation=True, max_length=cfg["training"]["max_length"], padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(): probs.append(torch.softmax(model(**b).logits, -1).cpu())
    probs = torch.cat(probs).numpy(); y_pred = probs.argmax(1)
    m = metrics_from(df.label.values, y_pred, cfg["labels"]["positive_label"]); m["model"] = a.model
    out = Path(a.out_dir) / a.model; out.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(out / "external_metrics.json", "w"), indent=2)
    pred = pd.DataFrame({"id": df.id, "y_true": df.label, "y_pred": y_pred, "prob_credible": probs[:, 1]})
    T, calibrated = load_temperature(a.model)
    if calibrated:
        pred["prob_credible_calibrated"] = [calibrate_p_credible(p, T) for p in probs[:, 1]]
        print(f"[{a.model}] added prob_credible_calibrated (T = {T})")
    else:
        print(f"[{a.model}] no results/calibration.json: raw probabilities only (run src/calibrate.py first)")
    pred.to_csv(out / "external_predictions.csv", index=False)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
