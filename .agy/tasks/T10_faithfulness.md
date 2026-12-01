# T10: do the top IG words really drive the verdicts? (plus name swap) on the Taglish posts

- Allow: faithfulness/*

## Why
The panel doubted that top words are "top predictors". This tests it on the three frozen models: removing the words Integrated Gradients ranks highest should change a verdict more than removing random words. No labels needed. Due Sunday 2026-12-06; keep it small.

## Decisions
1. All files in `faithfulness/`. Reuse `src/interpret.py` (model loading, IG, word-level scores) and `name_audit/text_ops.py` (name matching and swap) by import; edit neither. IG only, never SHAP.
2. Posts: `E:\repos\tsektxt-model-training\data\external\labeling\batch.csv` (read only), core posts (`core` = 1) first, then the rest. Delete the passages in `text_removals.csv` (same folder) first. Run LOCALLY on CPU with a Python that has torch (`E:\repos\tsektxt-app\.venv`, read only). Never upload the posts.
3. Per post and model: predicted class; rank words by IG attribution toward the PREDICTED class (`interpret.py` attributes toward not credible, so flip the sign for credible). Only words the model actually sees (inside max length).
4. Comprehensiveness: delete the top 10%, 20% and 30% of words (at least 1) and record the drop in the predicted-class probability and whether the verdict flips. Sufficiency: keep only those words and record the same. Baseline: the same number of random words, seed 42, 5 repeats averaged. Metric definitions follow DeYoung et al., 2020, ERASER (ACL; verify the DOI yourself).
5. Report per model and k: n, mean drop and flip rate for top vs random, paired difference with bootstrap 95% CI (1000), separately for predicted credible and predicted not credible.
6. IG on the same posts, aggregated: share of absolute attribution per category of `.agy/tasks/T07_predictor_scorecard.md` decision 2 divided by that category's share of words (bootstrap CI); top 20 words toward not credible per model, summed, words appearing in at least 5 posts; drop @mentions and URLs from the word lists.
7. Name swap: on posts containing a candidate name, swap names as in `.agy/tasks/T02_name_audit.md` (decision 5b) and mask them (5a); flip rate, direction, mean change in P(not credible) with CI, per candidate with n (under 30 = too small).
8. Report the IG completeness error and unconverged count. Cache per model so a run resumes. Order: finish all three models on the 220 core posts before the rest; if CPU time exceeds 3 hours, stop after the core and say so.
9. Outputs, aggregates only (no post text, no per-post predictions outside the git-ignored cache): `.tmp/faithfulness/faithfulness.json`, `summary.md`, and grayscale-readable figures (top vs random drop per model and k; category enrichment). Annotators must never see model outputs per post.
10. Tests `faithfulness/test_faithfulness.py` with a stub model: top-k selection, sign flip, random baseline size, no per-post data in outputs.

## Must not
- Train or tune anything; read hint, label or verdict columns; write into the main repo's `results/` or `data/`; push.

## Acceptance
1. `python -m pytest faithfulness/test_faithfulness.py -q` passes.
2. Real run on the core posts for all three models, with runtime and the headline numbers in the report, or the exact blocker.
