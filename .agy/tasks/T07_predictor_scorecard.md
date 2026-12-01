# T07: Predictor Scorecard (category-removal test on the three models + training-corpus ranking)

- Allow: scorecard/*

## Why
The title promises "top predictors". This task gives a ranked answer that does not wait for human labels: which fixed content categories most change each frozen model's verdict, on Taglish election posts and on the internal test set, set beside how well the same categories predict the label in the training corpus. Presented as one scorecard. Due Sunday 2026-12-06; keep it simple.

## Decisions
1. All new files in `scorecard/`. Import loading code from `src/evaluate_external.py` and word lists from `src/build_features.py`; edit neither. Same preprocessing and max length as evaluation.
2. Categories, FROZEN 2026-12-01 (write them with full word lists to `scorecard/CATEGORIES.md`): candidate_names (list in `.agy/tasks/T02_name_audit.md`, decision 4); election_terms (comelec, boto, bumoto, halalan, eleksyon, election, vote, voter, balota, ballot, kampanya, campaign, rally, survey); news_outlets (write the list); hearsay_attribution (`HEARSAY_TERMS`, sabi, according); accusation_verdict (fake, "fake news", peke, totoo, scam, daya, dayaan, cheat, cheating); numbers_dates; emphasis (all-caps words of 3+ letters lowercased, runs of ! or ?, emojis); links_tags (URLs, #hashtags, @mentions); english_function and tagalog_function (lists in `build_features.py`).
3. Test: remove every match of one category (emphasis: lowercase caps, drop repeated marks and emojis) and re-score. Control: remove the same number of random words that belong to no category, seed 42, 5 repeats averaged. Posts left empty are skipped and counted.
4. Per model, corpus and category: n posts containing it; mean absolute change in P(not credible); signed change (positive = the category pushed toward NOT CREDIBLE); flip rate; the same for control; excess = category minus control, paired, bootstrap 95% CI (1000).
5. Ranking (fixed): by excess mean absolute change; only categories with n >= 30 are ranked. Also report share of posts containing it and share x excess. Cross-model agreement: pairwise Spearman and Kendall's W; consensus = median rank.
6. Corpus A (Taglish posts): `E:\repos\tsektxt-model-training\data\external\labeling\batch.csv` (all rows). First delete from each text the passages in `text_removals.csv` in the same folder (post_id, remove_text); count them. Read only, runs LOCALLY on CPU (never uploaded). Save aggregates only: NO per-post prediction or text in any output; the cache stays in a git-ignored folder. Annotators must never see model outputs.
7. Corpus B (internal test, 3,803, `data\processed\test.csv`): same test; provide `scorecard/colab_scorecard.ipynb` for a T4 GPU, with a fallback cell that takes an uploaded zip (new code may not be pushed). Estimate runtime.
8. Line C (training-corpus association): on the TRAINING split, features = presence and rate of each category; L2 logistic regression, 5-fold CV, predicting the source-based label; AUC and permutation importance rank per category. Label it "predicts the source-based label on formal news".
9. `scorecard/build_scorecard.py` merges whatever exists into `results/scorecard/scorecard.json`, `scorecard.md` and one grayscale-readable figure: rows = categories; columns = Taglish rank per model, Taglish consensus, internal consensus, training-corpus rank, and "human-label ranking" shown as `[pending]` unless `results/predictors/ranking.json` exists (map only where the same thing is measured; show the mapping).
10. Wording in outputs: Taglish and internal results say what drives the MODELS' verdicts, not what is true; labels in training follow the source; single seed; association not cause.
11. Tests `scorecard/test_scorecard.py` with a stub scorer: matching, removal, control counts, excess, ranking, no per-post data in outputs.
12. Find a Python with torch (the demo app has `E:\repos\tsektxt-app\.venv`; use it read only) and run Corpus A and line C for real, writing to `.tmp/scorecard/`. Resume from cache if interrupted. If it cannot run, say exactly why and give the command.

## Must not
- Train or tune any transformer; use SHAP; read any label, hint or verdict column of the Taglish files; write into the main repo's `results/` or `data/`; push.

## Acceptance
1. `python -m pytest scorecard/test_scorecard.py -q` passes.
2. Real runs of Corpus A and line C finished (or the exact blocker), with runtime and the top 5 of each in the report.
3. `CATEGORIES.md` equals the lists in code.
