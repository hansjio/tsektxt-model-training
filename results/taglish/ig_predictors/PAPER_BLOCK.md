### G. Top Predictor and Interpretability Analysis

Integrated Gradients (padding baseline, 100 to 800 adaptive steps, 5% tolerance, 128-token limit) was run on all 152 posts in the supplementary Taglish test set (labels are AI-generated from opened evidence URLs and exact quotes; each model was trained with a single seed, seed 42). All 152/152 posts for RoBERTa-Tagalog (mean relative error 0.0061, max 0.0432) and 152/152 for mBERT (mean 0.0005, max 0.0132) met the 5% completeness tolerance; for XLM-RoBERTa, 149/152 (98.0%) met tolerance (mean 0.0205, max 0.3218, 3 unconverged at 800 steps).

The models called most posts not credible (137/152 for RoBERTa-Tagalog, 145/152 for mBERT, and 144/152 for XLM-RoBERTa), leaving only 15, 7, and 8 posts in the predicted-credible contrast groups. After dividing each word's attribution by the post's sum of absolute word attributions, dropping @mentions, URLs, and punctuation-only tokens, and requiring document frequency >= 3, the primary top-20 lists pushing toward not credible were led by ang, na, ng, mga, leni for RoBERTa-Tagalog, ng, leni, ang, sa, na for mBERT, and at, robredo, eleksyon, na, marcos for XLM-RoBERTa (Table A). In the small contrast groups, few or no words met df >= 3.

Cross-model agreement on the primary top-20 lists was modest (Table B): pairwise Jaccard overlaps were 0.43 (RoBERTa-Tagalog vs mBERT), 0.21 (RoBERTa-Tagalog vs XLM-RoBERTa), and 0.25 (mBERT vs XLM-RoBERTa), with 5 words shared by all three models (at, ay, mga, na, robredo). Candidate names in the primary lists were leni (#5), robredo (#10) for RoBERTa-Tagalog, leni (#2), marcos (#8), robredo (#10) for mBERT, and robredo (#2), marcos (#5) for XLM-RoBERTa. Tagalog or Taglish words accounted for 12/20, 10/20, and 11/20 primary predictors respectively. Concentration of candidate names across issue categories was not assessed because issue tags covered only 46/152 posts (30.3%) in annotation records and were absent from the test CSV. Comparing against corpus frequencies on the same 152 posts, 6/20 (RoBERTa-Tagalog), 7/20 (mBERT), and 5/20 (XLM-RoBERTa) primary predictors also appeared in the corpus top-30 content-word or top-20 bigram lists, while the remainder were primarily function words.

These words show what each single-seed model relies on under the collected data, not what is true or false.

**Table A.** Primary top-20 Integrated Gradients predictors toward not credible (within posts predicted not credible; df >= 3; @mentions, URLs, and punctuation removed; `sum` = summed L1-normalized attribution, `boot` = 1,000-resample top-20 share).

| Rank | RoBERTa-Tagalog (sum, df, boot) | mBERT (sum, df, boot) | XLM-RoBERTa (sum, df, boot) |
| ---: | --- | --- | --- |
| 1 | `ang` (6.65, 89, 1.00) | `ng` (4.71, 97, 1.00) | `at` (1.37, 60, 1.00) |
| 2 | `na` (4.47, 88, 1.00) | `leni` (2.94, 35, 1.00) | `robredo` (1.27, 33, 0.98) |
| 3 | `ng` (3.63, 88, 1.00) | `ang` (2.68, 98, 1.00) | `eleksyon` (1.12, 27, 1.00) |
| 4 | `mga` (3.44, 52, 1.00) | `sa` (2.36, 94, 1.00) | `na` (1.02, 92, 0.94) |
| 5 | `leni` (1.51, 35, 1.00) | `na` (1.87, 94, 1.00) | `marcos` (0.82, 26, 0.96) |
| 6 | `at` (1.35, 57, 1.00) | `eleksyon` (1.74, 28, 0.97) | `hindi` (0.64, 35, 0.85) |
| 7 | `ay` (1.13, 21, 0.99) | `mga` (1.36, 58, 1.00) | `jr` (0.55, 12, 0.55) |
| 8 | `look` (1.11, 5, 0.83) | `marcos` (1.23, 26, 0.98) | `of` (0.54, 24, 0.66) |
| 9 | `halalan2022` (1.01, 10, 0.83) | `ay` (1.03, 22, 0.94) | `ay` (0.50, 21, 0.60) |
| 10 | `robredo` (0.98, 35, 0.91) | `robredo` (0.85, 35, 0.72) | `to` (0.48, 21, 0.55) |
| 11 | `voteph` (0.79, 5, 0.69) | `comelec` (0.79, 33, 0.61) | `a` (0.46, 18, 0.52) |
| 12 | `hindi` (0.78, 33, 0.86) | `voteph` (0.78, 5, 0.61) | `sa` (0.45, 90, 0.51) |
| 13 | `yung` (0.78, 18, 0.72) | `presidential` (0.69, 28, 0.55) | `kay` (0.41, 11, 0.41) |
| 14 | `eleksyon2022` (0.73, 7, 0.69) | `pilipinasdebates2022` (0.65, 4, 0.45) | `mga` (0.40, 55, 0.41) |
| 15 | `presidential` (0.70, 28, 0.74) | `look` (0.65, 5, 0.46) | `kung` (0.40, 18, 0.32) |
| 16 | `phvote` (0.68, 4, 0.56) | `the` (0.62, 25, 0.41) | `candidate` (0.37, 14, 0.28) |
| 17 | `ito` (0.67, 18, 0.61) | `nga` (0.61, 6, 0.39) | `i` (0.35, 8, 0.26) |
| 18 | `debate` (0.52, 12, 0.33) | `ourvoteourfuture` (0.60, 4, 0.37) | `itong` (0.35, 4, 0.27) |
| 19 | `yan` (0.49, 8, 0.30) | `at` (0.60, 62, 0.41) | `audit` (0.34, 4, 0.28) |
| 20 | `is` (0.49, 13, 0.32) | `debate` (0.58, 12, 0.35) | `ito` (0.32, 18, 0.21) |

**Table B.** Cross-model overlap of primary top-20 predictor lists.

| Comparison / Set | Count / Jaccard | Words |
| --- | ---: | --- |
| RoBERTa-Tagalog \| mBERT | Jaccard 0.429 (12/28) | ang, at, ay, debate, leni, look, mga, na, ng, presidential, robredo, voteph |
| RoBERTa-Tagalog \| XLM-RoBERTa | Jaccard 0.212 (7/33) | at, ay, hindi, ito, mga, na, robredo |
| mBERT \| XLM-RoBERTa | Jaccard 0.250 (8/32) | at, ay, eleksyon, marcos, mga, na, robredo, sa |
| Shared by all three models | 5 | at, ay, mga, na, robredo |
| In two only (RoBERTa-Tagalog & mBERT) | 7 | ang, debate, leni, look, ng, presidential, voteph |
| In two only (mBERT & XLM-RoBERTa) | 3 | eleksyon, marcos, sa |
| In two only (RoBERTa-Tagalog & XLM-RoBERTa) | 2 | hindi, ito |
| Unique to RoBERTa-Tagalog | 6 | eleksyon2022, halalan2022, is, phvote, yan, yung |
| Unique to mBERT | 5 | comelec, nga, ourvoteourfuture, pilipinasdebates2022, the |
| Unique to XLM-RoBERTa | 10 | a, audit, candidate, i, itong, jr, kay, kung, of, to |
