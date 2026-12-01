# T15: Subgroup error analysis of the internal test (no retraining)

- Allow: subgroups/*

## Why
The panel worried the models key on candidate names; the corpus is about 84% English. Saved predictions let us show where each model errs, with uncertainty. No new training.

## Decisions
1. Inputs (read only): `results/{roberta-tagalog,mbert,xlmr,baseline-tfidf}/test_predictions.csv` (`id,y_true,y_pred,prob_credible`) joined on `id` with `E:\repos\tsektxt-model-training\data\processed\test.csv`. Check first that the join covers every row; report any mismatch.
2. Subgroups, fixed before looking at results: (a) language: `tl_ratio` from `src/build_features.py` in bins none (no function words) / 0 / (0, 0.5) / [0.5, 1]; (b) candidate named: each of marcos, robredo, duterte, pacquiao, moreno, lacson, sotto, pangilinan (aliases from `POLITICIANS` in `src/build_features.py`), any, none; (c) length: word-count quartiles from the whole test set; (d) true class.
3. Metrics per subgroup and model: n, class counts, accuracy, macro-F1, F1 and recall for not credible (label 0 is the positive class), with 95% bootstrap CIs (1000 resamples, seed 42). Groups under 30 rows: report n only.
4. Name-bias check: per candidate, the share of rows predicted not credible vs the true share, per model.
5. Paired model comparisons inside subgroups only where n >= 100 (McNemar exact). Say these are many tests; no multiple-comparison claims.
6. Outputs: `subgroups/subgroup_analysis.py`, `subgroups/out/subgroups.json`, `subgroups/out/subgroups.md` (tables), one grayscale figure per subgroup type (png). Aggregates only: no text, no per-row output.
7. Wording: association, single seed, labels follow the source; never claim one transformer beats another unless the test says so (RoBERTa-Tagalog vs XLM-R overall: McNemar p = 0.55).
8. `subgroups/test_subgroup_analysis.py` with small synthetic data.

## Must not
- Retrain or rerun models; write into `data/` or `results/`; commit text or per-row predictions.

## Acceptance
1. Tests pass. 2. Overall accuracy per model recomputed from the predictions matches `results/<model>/test_metrics.json` (or the JSON that holds it); report both numbers.
