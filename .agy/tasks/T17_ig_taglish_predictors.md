# T17: Taglish Integrated Gradients top-predictor lists (paper Chapter III, G.2 to G.4)

- Allow: ig_taglish/*; results/taglish/ig_predictors/*

## Why
Chapter III of the paper promises, for the Taglish test set, a top-20 word list per model from Integrated Gradients, a contrast set, cross-model overlap, political-name patterns and a comparison with corpus frequencies. This was never reported. URGENT (deadline 12-06). Inference only, no training.

## Decisions
1. Read G.1 to G.4 in `E:\repos\tsektxt-model-training\data\external\paper\final_tab.md` first (read only). It is the pre-specified method. List any point you cannot follow exactly, with the reason.
2. Input: READ `E:\repos\tsektxt-model-training\data\external\taglish_final\taglish_test.csv` (152 rows; label 1 = credible, 0 = not credible). Confirm from the sibling `taglish_test.report.json` and the pipeline code that `text` already has the fact-checker passages removed. Never write in `data\external`.
3. Reuse the existing code (`src/interpret.py`, `faithfulness/`, `scorecard/categories.py`): same three frozen models, padding baseline, target logit(not credible) minus logit(credible), 100 to 800 steps, 5% completeness tolerance, max_length 128, subwords summed into words. Do not change those files. Do not run the faithfulness or name-swap parts. IG only.
4. Python: `E:\repos\tsektxt-app\.venv\Scripts\python.exe`. CPU. Another job is using this machine: call `torch.set_num_threads(6)`. Cache per-post attributions under `.tmp/ig_taglish/` so a rerun resumes.
5. Per post: divide each word attribution by the post's sum of absolute word attributions. Lowercase words. Drop @mentions and URLs. Sum per word across the posts of a group. Groups: posts the model predicts not credible (primary), posts it predicts credible (contrast). For each group give the top 20 toward not credible (positive sums) and the top 20 toward credible (negative sums), with summed score, document frequency and number of posts in the group.
6. Document-frequency threshold: 3 (as the paper says). If fewer than 20 words qualify, show what qualifies and say so. Main tables also drop tokens with no letter or digit (punctuation); keep the unfiltered lists in the JSON and say this in the notes.
7. Stability: 1,000 bootstrap resamples of posts (seed 42); for each primary-list word, the share of resamples in which it stays in the top 20.
8. Categories (paper's five, plus one): political names and entities; election-related terms; Taglish expressions and slang; hashtags and meme phrases; issue-related keywords; function words and other. Write `ig_taglish/word_categories.csv` (word, category, short reason) for every listed word. Report category counts per model.
9. Cross-model (G.3): pairwise Jaccard overlap of the primary lists; words in all three, in two, in only one; candidate names per model with rank; count of Tagalog or Taglish words per model. Whether names concentrate in issue categories: do it only if issue tags exist for at least half of the 152 posts, else write "not assessed" with the coverage.
10. Corpus comparison (G.4), on the same 152 posts: 30 most frequent content words and 20 most frequent bigrams (all posts, and by label), candidate-mention counts by label, platform counts, coverage of any politician or issue tags. Then, per model, which primary-list words are also in the corpus lists and which are not. Descriptive only.
11. Check: the number of posts each model predicts not credible must equal FP+TP in `results/taglish/<model>/external_metrics.json`. If it does not match, stop and report.
12. Outputs in `results/taglish/ig_predictors/`: `ig_predictors.json`, `ig_predictors.md` (all tables), one figure (top-20 primary lists, 3 panels, png and pdf), and `PAPER_BLOCK.md`: at most 450 words of plain past-tense text plus one table of the three primary lists and one overlap table, for the paper section "IV.G Top Predictor and Interpretability Analysis". It must say these words show what each model relies on, not what is true; the models called most posts not credible; labels are AI-generated; single seed.
13. Add small tests in `ig_taglish/`. Commit only files in the Allow areas.

## Must not
- Put post text, post IDs, usernames or private persons' names in any committed file (flag such a word and mask it). Never mention SHAP. Claim that one model is better than another. Edit existing code or results.

## Acceptance
1. Predicted counts match decision 11 for all three models. 2. A rerun from the cache gives identical JSON. 3. Completeness counts are reported per model. 4. Tests pass.
