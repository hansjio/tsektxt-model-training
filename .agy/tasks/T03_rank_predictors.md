# T03: fixed predictor list and ranking script (tested on synthetic data only)

- Allow: predictors/*

## Why
The title promises "top predictors". A predictor here = a feature fixed in advance whose removal or shuffling worsens out-of-sample prediction of the HUMAN label on the Taglish set. No labels exist yet. Everything below is frozen now, before any label is seen; the script must run in one command when labels arrive.

## Decisions
1. All new files go in `predictors/`. Import `src/build_features.py` for features; do not edit it. Read `research/T00_predictors_literature.md`.
2. `predictors/FEATURES.md`: the frozen list below, with definitions and the date 2026-12-01.
   - content: `log_words`, `has_exclaim`, `has_question`, `caps_word_ratio`, `has_hearsay`, `mentions_politician`, `tl_ratio`, `has_url`;
   - engagement: `reactions_log1p`, `shares_log1p`, `comments_log1p`;
   - source: `platform`, `source_type` (blank = `unknown`; levels with under 5 rows = `other`);
   - optional model score: each transformer's P(not credible).
   Never features: everything in `NEVER_FEATURES`, the fact-check link or its presence, collector, post_id.
3. Inputs: `--features-csv` (the annotation import CSV, run through `build_features`), `--labels` (output of `src/clean_annotations.py`: has `post_id`, `label`, 1 = credible, 0 = not credible), optional repeatable `--model-pred name=path` (find which prediction files `src/evaluate_external.py` and the Colab notebook produce and accept them, joined by post_id or id). Target y = 1 when NOT credible.
4. Models (all reported): M1 content (all rows); M2 content+engagement (only rows with all three counts); M3 content+source (all rows); M4 content+one model score, one per model; and on the M2 rows also content, content+source and content+engagement+source so blocks are compared on the same rows.
5. Estimator: L2 logistic regression (scikit-learn), unweighted. Standardise and impute (median, for `tl_ratio`) inside training folds only. C from the fixed grid 0.01, 0.03, 0.1, 0.3, 1, 3 by inner 5-fold CV on log loss. Outer: stratified 5-fold repeated 20 times. Report ROC AUC, Brier, log loss, accuracy and majority-class accuracy.
6. Importance: drop in held-out AUC when one feature (all its dummy columns together) is permuted in the test fold, averaged over folds and permutations. Rank by it.
7. Uncertainty: 500 bootstrap resamples (out-of-bag rows for importance): 95% interval for importance, share of resamples where the feature is top 5, odds ratio per feature (per SD for numeric) with 95% interval.
8. Label-shuffle test: 1000 shuffles of y repeating the whole nested procedure (one 5-fold repeat) for M1, M2, M3; p = (1+count)/(1+n). Flag `--n-perm`, `--n-boot` for quick runs.
9. Block comparison: paired AUC differences between blocks with bootstrap intervals.
10. Collection-route check: the posts came by two routes (with or without a fact-check link) that differ in platform, source_type and missing engagement. Report the AUC of each feature set at predicting the ROUTE, the label counts per route, and M1 within each route when guard 11 allows.
11. Guard: a model is fitted only with n >= 100 and at least 30 rows in each class; otherwise write `not_enough_data` with counts and no ranking. Add a warning when the smaller class is under 40.
12. Outputs to `--out-dir` (default `results/predictors/`): `ranking.json` (everything, plus seed, versions, input paths, n per model), `ranking.md` (tables ready for the paper, headed "association with the human label, not cause"), one figure per fitted model (importance with intervals). Seed 42.
13. `predictors/test_rank_predictors.py` on synthetic data: a planted predictor is ranked first; random labels give p > 0.05; the guard triggers; no never-feature enters. Also a full synthetic run with default `--n-perm` timed (report minutes). Synthetic outputs go to `.tmp/` only and are marked SYNTHETIC.
14. `predictors/README.md`: the exact command to run once labels exist.

## Must not
- Write into `results/` or `E:\repos\tsektxt-model-training\data\`; read or invent real labels; add dependencies beyond what the repo already uses; use SHAP.

## Acceptance
1. `python -m pytest predictors/test_rank_predictors.py -q` passes.
2. The synthetic full run finishes and its runtime is reported.
3. The feature list in code equals `FEATURES.md`.
