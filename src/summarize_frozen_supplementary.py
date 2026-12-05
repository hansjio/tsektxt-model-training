"""Reconcile pinned prediction files and report final-cohort sensitivities."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_frozen_human_benchmark import MODEL_KEYS, holm, mcnemar_exact, metrics


def metric_intervals(y, predicted, indices):
    actual, guess = y[indices], predicted[indices]
    support_0 = (actual == 0).sum(axis=1)
    correct_0 = ((actual == 0) & (guess == 0)).sum(axis=1)
    support_1 = len(y) - support_0
    correct_1 = ((actual == 1) & (guess == 1)).sum(axis=1)
    denom_0 = support_0 + (guess == 0).sum(axis=1)
    denom_1 = support_1 + (guess == 1).sum(axis=1)
    f0 = 2 * correct_0 / np.maximum(1, denom_0)
    f1 = 2 * correct_1 / np.maximum(1, denom_1)
    series = {
        "accuracy": (correct_0 + correct_1) / len(y),
        "f1_not_credible": f0,
        "weighted_f1": (f0 * support_0 + f1 * support_1) / len(y),
    }
    return {key: np.quantile(values, [0.025, 0.975]).tolist() for key, values in series.items()}


def get_predictions(frame, directory):
    predictions = {}
    for name in MODEL_KEYS:
        filename = directory / f"{name}_predictions.csv"
        scored = pd.read_csv(filename, dtype={"post_id": str}, keep_default_na=False)
        if (len(scored) != len(frame) or not scored["post_id"].is_unique
                or not scored["row_index"].eq(np.arange(len(frame))).all()
                or not scored["post_id"].eq(frame["post_id"]).all()
                or not scored["human_label"].eq(frame["human_final_label"]).all()):
            raise ValueError(f"{name} prediction rows do not reconcile with the frozen corpus")
        probabilities = scored[["prob_not_credible", "prob_credible"]].to_numpy(dtype=float)
        if (not np.isfinite(probabilities).all() or not np.all((0 <= probabilities) & (probabilities <= 1))
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
                or not np.array_equal(probabilities.argmax(axis=1), scored["predicted_label"])):
            raise ValueError(f"{name} contains invalid predicted probabilities or labels")
        predictions[name] = (scored["predicted_label"].to_numpy(), probabilities)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, dtype={"post_id": str}, keep_default_na=False)
    if not frame["post_id"].is_unique or set(frame["human_final_label"]) != {0, 1}:
        raise ValueError("Frozen corpus must have unique IDs and both binary labels")
    all_y = frame["human_final_label"].to_numpy()
    predictions = get_predictions(frame, args.predictions)
    definitions = {
        "workbook_final": np.ones(len(frame), dtype=bool),
        "taglish_only": frame["is_taglish"].eq(1).to_numpy(),
        "taglish_date_claim_parseable_evidence": frame["strict_taglish_metadata_pass"].eq(1).to_numpy(),
        "exclude_all_repeated_original_urls": ~(
            frame["original_post_url_resolved"].ne("") & frame["original_post_url_resolved"].duplicated(keep=False)
        ).to_numpy(),
    }
    output = {
        "resamples": args.resamples, "seed": args.seed, "bootstrap_unit": "post",
        "constant_baseline": "Always 0 (not credible) on every cohort. Descriptive only.",
        "subsets": {},
    }
    for subset, mask in definitions.items():
        y = all_y[mask]
        if len(y) == 0:
            raise ValueError(f"{subset} is empty")
        sampled = np.random.default_rng(args.seed).integers(0, len(y), size=(args.resamples, len(y)))
        stats = {"n": len(y), "results": {}}
        for name, (pred, prob) in predictions.items():
            p = pred[mask]
            stats["results"][name] = {
                "metrics": metrics(y, p, prob[mask, 0], prob[mask, 1]),
                "post_bootstrap_ci95": metric_intervals(y, p, sampled),
            }
        p = np.zeros(len(y), dtype=int)
        constant = metrics(y, p, np.ones(len(y)), np.zeros(len(y)))
        del constant["log_loss_binary_not_credible"], constant["brier_binary_not_credible"]
        stats["results"]["constant_not_credible"] = {
            "metrics": constant,
            "post_bootstrap_ci95": metric_intervals(y, p, sampled),
        }
        pairs = []
        for a, b in itertools.combinations(MODEL_KEYS, 2):
            ba, cb, p_value = mcnemar_exact(y, predictions[a][0][mask], predictions[b][0][mask])
            pairs.append({"model_a": a, "model_b": b, "a_correct_b_wrong": ba,
                          "b_correct_a_wrong": cb, "p_exact": p_value})
        for pair, adjusted in zip(pairs, holm([pair["p_exact"] for pair in pairs])):
            pair["p_holm"] = adjusted
        stats["mcnemar_three_transformer_pairs"] = pairs
        output["subsets"][subset] = stats
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
