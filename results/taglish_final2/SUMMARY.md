> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Taglish External Evaluation Summary

- Total pipeline runtime: `1581.83s` (wall-clock)
- Resampling settings: `external_stats resamples=2000`, `rank_predictors n_perm=1000`, `rank_predictors n_boot=500`

## 1. Test Set & T03 Guard (`taglish_test.report.json`)

- Total AI rows read: `936` (`taglish_test.report.json`: `total_ai_rows_read`)
- Unique AI post IDs: `716` (`taglish_test.report.json`: `unique_ai_post_ids`)
- Fact-checker passages removed: `31` (`taglish_test.report.json`: `added_passages_removed`)
- Usable test rows: `260` (`taglish_test.report.json`: `rows_out`)
- Class 0 (`not_credible`): `42` (`taglish_test.report.json`: `label_counts.0_not_credible`)
- Class 1 (`credible`): `218` (`taglish_test.report.json`: `label_counts.1_credible`)
- T03 guard (`>= 100` usable, `>= 30` per class): passed = `True` (`taglish_test.report.json`: `t03_guard.passed`)

## 2. AI-Human Agreement (`agreement.json`)

- Status: `no_human_files` (`agreement.json`: `status`)
- `orders_1_to_60`: n=`0` (`agreement.json`: `subsets.orders_1_to_60.n`), raw_agreement=`null` (`agreement.json`: `subsets.orders_1_to_60.raw_agreement`), cohen_kappa=`null` (`agreement.json`: `subsets.orders_1_to_60.cohen_kappa`)
- `orders_61_plus`: n=`0` (`agreement.json`: `subsets.orders_61_plus.n`), raw_agreement=`null` (`agreement.json`: `subsets.orders_61_plus.raw_agreement`), cohen_kappa=`null` (`agreement.json`: `subsets.orders_61_plus.cohen_kappa`)
- `all_orders`: n=`0` (`agreement.json`: `subsets.all_orders.n`), raw_agreement=`null` (`agreement.json`: `subsets.all_orders.raw_agreement`), cohen_kappa=`null` (`agreement.json`: `subsets.all_orders.cohen_kappa`)

## 3. Model Performance on Taglish Set (`<model>/external_metrics.json`, `external_bootstrap_ci.json`)

| Model | n | Accuracy [95% CI] | Precision (NC) | Recall (NC) | F1 (NC) [95% CI] | Macro F1 | Weighted F1 [95% CI] | CM `[[tn,fp],[fn,tp]]` | JSON Sources |
|---|---:|---|---:|---:|---|---:|---|---|---|
| roberta-tagalog | 260 | 0.2269 [0.1807, 0.2769] | 0.1617 | 0.9048 | 0.2744 [0.2101, 0.3404] | 0.2236 | 0.1892 [0.1350, 0.2441] | `[[21, 197], [4, 38]]` | `roberta-tagalog/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.roberta-tagalog.*` |
| mbert | 260 | 0.1692 [0.1269, 0.2155] | 0.1548 | 0.9286 | 0.2653 [0.2035, 0.3322] | 0.1548 | 0.0800 [0.0442, 0.1227] | `[[5, 213], [3, 39]]` | `mbert/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.mbert.*` |
| xlmr | 260 | 0.2038 [0.1577, 0.2577] | 0.1660 | 0.9762 | 0.2837 [0.2191, 0.3541] | 0.1938 | 0.1329 [0.0839, 0.1866] | `[[12, 206], [1, 41]]` | `xlmr/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.xlmr.*` |
| baseline-tfidf | 260 | 0.2077 [0.1653, 0.2615] | 0.1555 | 0.8810 | 0.2643 [0.2015, 0.3333] | 0.2030 | 0.1615 [0.1103, 0.2191] | `[[17, 201], [5, 37]]` | `baseline-tfidf/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.baseline-tfidf.*` |

- Bootstrap resamples: `2000` (`external_bootstrap_ci.json`: `resamples`), n=`260` (`external_bootstrap_ci.json`: `n`).
- Paired acc diff `roberta-tagalog minus mbert`: mean=`+0.0572`, CI95=`[0.0231, 0.0923]`, excludes_zero=`True` (`external_bootstrap_ci.json`: `paired_accuracy_difference.roberta-tagalog minus mbert`)
- Paired acc diff `roberta-tagalog minus xlmr`: mean=`+0.0222`, CI95=`[-0.0155, 0.0615]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.roberta-tagalog minus xlmr`)
- Paired acc diff `roberta-tagalog minus baseline-tfidf`: mean=`+0.0177`, CI95=`[-0.0346, 0.0692]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.roberta-tagalog minus baseline-tfidf`)
- Paired acc diff `mbert minus xlmr`: mean=`-0.0349`, CI95=`[-0.0654, -0.0038]`, excludes_zero=`True` (`external_bootstrap_ci.json`: `paired_accuracy_difference.mbert minus xlmr`)
- Paired acc diff `mbert minus baseline-tfidf`: mean=`-0.0395`, CI95=`[-0.0808, 0.0000]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.mbert minus baseline-tfidf`)
- Paired acc diff `xlmr minus baseline-tfidf`: mean=`-0.0046`, CI95=`[-0.0500, 0.0423]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.xlmr minus baseline-tfidf`)

## 4. Pairwise McNemar Tests (`external_mcnemar_holm.json`)

| Pair | b | c | p-value | Holm-adjusted p | Significant (alpha=0.05) | JSON Key |
|---|---:|---:|---:|---:|---|---|
| roberta-tagalog vs mbert | 19 | 4 | 0.002599 | 0.007798 | `True` | `external_mcnemar_holm.json`: `tests[0]` |
| roberta-tagalog vs xlmr | 17 | 11 | 0.3447 | 0.3447 | `False` | `external_mcnemar_holm.json`: `tests[1]` |
| roberta-tagalog vs baseline-tfidf | 25 | 20 | 0.551 | null | `None` | `external_mcnemar_holm.json`: `tests[2]` |
| mbert vs xlmr | 4 | 13 | 0.04904 | 0.09808 | `False` | `external_mcnemar_holm.json`: `tests[3]` |
| mbert vs baseline-tfidf | 9 | 19 | 0.08897 | null | `None` | `external_mcnemar_holm.json`: `tests[4]` |
| xlmr vs baseline-tfidf | 17 | 18 | 1 | null | `None` | `external_mcnemar_holm.json`: `tests[5]` |

## 5. Results by Post Length (`external_length_bins.json`)

| Model | Bin | n | n_credible | n_not_credible | Accuracy | Wilson 95% CI | Credible called NC | NC Recall | JSON Key |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| roberta-tagalog | all_posts | 260 | 218 | 42 | 0.2269 | [0.1802, 0.2816] | 0.9037 | 0.9048 | `external_length_bins.json`: `models.roberta-tagalog.all_posts` |
| roberta-tagalog | under_20_words | 32 | 21 | 11 | 0.3125 | [0.1795, 0.4857] | 0.9524 | 0.8182 | `external_length_bins.json`: `models.roberta-tagalog.under_20_words` |
| roberta-tagalog | 20_to_39_words | 147 | 128 | 19 | 0.1973 | [0.1410, 0.2690] | 0.9141 | 0.9474 | `external_length_bins.json`: `models.roberta-tagalog.20_to_39_words` |
| roberta-tagalog | 40_to_99_words | 76 | 65 | 11 | 0.2368 | [0.1554, 0.3436] | 0.8769 | 0.9091 | `external_length_bins.json`: `models.roberta-tagalog.40_to_99_words` |
| roberta-tagalog | 100_plus_words | 5 | 4 | 1 | 0.4000 | [0.1176, 0.7693] | 0.7500 | 1.0000 | `external_length_bins.json`: `models.roberta-tagalog.100_plus_words` |
| mbert | all_posts | 260 | 218 | 42 | 0.1692 | [0.1285, 0.2195] | 0.9771 | 0.9286 | `external_length_bins.json`: `models.mbert.all_posts` |
| mbert | under_20_words | 32 | 21 | 11 | 0.2812 | [0.1556, 0.4537] | 1.0000 | 0.8182 | `external_length_bins.json`: `models.mbert.under_20_words` |
| mbert | 20_to_39_words | 147 | 128 | 19 | 0.1293 | [0.0843, 0.1931] | 1.0000 | 1.0000 | `external_length_bins.json`: `models.mbert.20_to_39_words` |
| mbert | 40_to_99_words | 76 | 65 | 11 | 0.1974 | [0.1234, 0.3004] | 0.9231 | 0.9091 | `external_length_bins.json`: `models.mbert.40_to_99_words` |
| mbert | 100_plus_words | 5 | 4 | 1 | 0.2000 | [0.0362, 0.6245] | 1.0000 | 1.0000 | `external_length_bins.json`: `models.mbert.100_plus_words` |
| xlmr | all_posts | 260 | 218 | 42 | 0.2038 | [0.1594, 0.2570] | 0.9450 | 0.9762 | `external_length_bins.json`: `models.xlmr.all_posts` |
| xlmr | under_20_words | 32 | 21 | 11 | 0.3750 | [0.2293, 0.5475] | 0.9524 | 1.0000 | `external_length_bins.json`: `models.xlmr.under_20_words` |
| xlmr | 20_to_39_words | 147 | 128 | 19 | 0.1565 | [0.1066, 0.2238] | 0.9688 | 1.0000 | `external_length_bins.json`: `models.xlmr.20_to_39_words` |
| xlmr | 40_to_99_words | 76 | 65 | 11 | 0.2237 | [0.1446, 0.3293] | 0.8923 | 0.9091 | `external_length_bins.json`: `models.xlmr.40_to_99_words` |
| xlmr | 100_plus_words | 5 | 4 | 1 | 0.2000 | [0.0362, 0.6245] | 1.0000 | 1.0000 | `external_length_bins.json`: `models.xlmr.100_plus_words` |

## 6. Confidence Check (`external_confidence_check.json`)

| Model | Scale | n | Errors | Median Conf Wrong | Median Conf Right | Errors >=0.90 | Errors >=0.99 | Share >=0.99 | JSON Key |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| roberta-tagalog | raw | 260 | 201 | 0.9986 | 0.9982 | 196 | 166 | 0.8000 | `external_confidence_check.json`: `models.roberta-tagalog` |
| roberta-tagalog | calibrated | 260 | 201 | 0.9655 | 0.9612 | 168 | 0 | 0.0000 | `external_confidence_check.json`: `models.roberta-tagalog.calibrated` |
| mbert | raw | 260 | 216 | 0.9925 | 0.9955 | 207 | 130 | 0.6192 | `external_confidence_check.json`: `models.mbert` |
| mbert | calibrated | 260 | 216 | 0.9730 | 0.9815 | 196 | 0 | 0.0000 | `external_confidence_check.json`: `models.mbert.calibrated` |
| xlmr | raw | 260 | 207 | 0.9975 | 0.9974 | 201 | 170 | 0.7962 | `external_confidence_check.json`: `models.xlmr` |
| xlmr | calibrated | 260 | 207 | 0.9622 | 0.9618 | 185 | 0 | 0.0000 | `external_confidence_check.json`: `models.xlmr.calibrated` |

## 7. Predictor Ranking (`predictors/ranking.json`)

- Matched rows: `260` (`predictors/ranking.json`: `inputs.n_matched`), not_credible(y=1)=`42`, credible(y=0)=`218` (`predictors/ranking.json`: `inputs.label_counts_matched`)
- Runtime: `1269.24`s (`predictors/ranking.json`: `runtime_seconds`)

| Model | Status | n | n_not_credible | n_credible | ROC AUC | Brier | Log Loss | Accuracy | Shuffle p | JSON Key |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M1_content | fitted | 260 | 42 | 218 | 0.5970 | 0.1341 | 0.4400 | 0.8383 | 0.0619 | `predictors/ranking.json`: `models.M1_content` |
| M2_content_engagement | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_content_engagement` |
| M3_content_source | fitted | 260 | 42 | 218 | 0.8439 | 0.0879 | 0.3109 | 0.8827 | 0.0010 | `predictors/ranking.json`: `models.M3_content_source` |
| M4_content_roberta-tagalog | fitted | 260 | 42 | 218 | 0.5825 | 0.1348 | 0.4413 | 0.8381 | null | `predictors/ranking.json`: `models.M4_content_roberta-tagalog` |
| M4_content_mbert | fitted | 260 | 42 | 218 | 0.5854 | 0.1351 | 0.4437 | 0.8379 | null | `predictors/ranking.json`: `models.M4_content_mbert` |
| M4_content_xlmr | fitted | 260 | 42 | 218 | 0.5888 | 0.1342 | 0.4396 | 0.8385 | null | `predictors/ranking.json`: `models.M4_content_xlmr` |
| M2_subset_content | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_subset_content` |
| M2_subset_content_source | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_subset_content_source` |
| M2_subset_content_engagement_source | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_subset_content_engagement_source` |

- Route `with_factcheck_link`: n=`86`, not_credible=`37`, credible=`49`, share_nc=`0.4302` (`predictors/ranking.json`: `collection_route_check.label_counts_per_route.with_factcheck_link`)
- Route `without_factcheck_link`: n=`174`, not_credible=`5`, credible=`169`, share_nc=`0.0287` (`predictors/ranking.json`: `collection_route_check.label_counts_per_route.without_factcheck_link`)

## 8. Merged Scorecard (`scorecard/scorecard.json`)

- `human_label_ranking` status: `available` (`scorecard/scorecard.json`: `sources_present.human_label_ranking`)
- Corpus A total posts: `448` (`scorecard/scorecard.json`: `corpus_a_meta.n_total_posts`)
- Line C rows: `17746`, CV ROC AUC=`0.7737` (`scorecard/scorecard.json`: `line_c_meta.n_rows`, `line_c_meta.cv_roc_auc_mean`)

| Category | Taglish n | Taglish Consensus Rank | Train Rank | Human-Label Rank | JSON Key |
|---|---:|---:|---:|---|---|
| `emphasis` | 198 | 1.0 | 7 | `None` | `scorecard/scorecard.json`: `rows[0]` |
| `links_tags` | 194 | 2.0 | 5 | `None` | `scorecard/scorecard.json`: `rows[1]` |
| `candidate_names` | 184 | 3.0 | 4 | `6` | `scorecard/scorecard.json`: `rows[2]` |
| `numbers_dates` | 144 | 4.0 | 2 | `None` | `scorecard/scorecard.json`: `rows[3]` |
| `election_terms` | 272 | 5.0 | 10 | `None` | `scorecard/scorecard.json`: `rows[4]` |
| `english_function` | 305 | 7.0 | 8 | `None` | `scorecard/scorecard.json`: `rows[5]` |
| `tagalog_function` | 438 | 7.0 | 1 | `None` | `scorecard/scorecard.json`: `rows[6]` |
| `news_outlets` | 41 | 8.0 | 6 | `None` | `scorecard/scorecard.json`: `rows[7]` |
| `accusation_verdict` | 28 | null | 9 | `None` | `scorecard/scorecard.json`: `rows[8]` |
| `hearsay_attribution` | 26 | null | 3 | `5` | `scorecard/scorecard.json`: `rows[9]` |
