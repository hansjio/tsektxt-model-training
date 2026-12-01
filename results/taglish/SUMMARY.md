> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Taglish External Evaluation Summary

- Total pipeline runtime: `1146.19s` (wall-clock)
- Resampling settings: `external_stats resamples=2000`, `rank_predictors n_perm=1000`, `rank_predictors n_boot=500`

## 1. Test Set & T03 Guard (`taglish_test.report.json`)

- Total AI rows read: `668` (`taglish_test.report.json`: `total_ai_rows_read`)
- Unique AI post IDs: `448` (`taglish_test.report.json`: `unique_ai_post_ids`)
- Fact-checker passages removed: `31` (`taglish_test.report.json`: `added_passages_removed`)
- Usable test rows: `152` (`taglish_test.report.json`: `rows_out`)
- Class 0 (`not_credible`): `34` (`taglish_test.report.json`: `label_counts.0_not_credible`)
- Class 1 (`credible`): `118` (`taglish_test.report.json`: `label_counts.1_credible`)
- T03 guard (`>= 100` usable, `>= 30` per class): passed = `True` (`taglish_test.report.json`: `t03_guard.passed`)

## 2. AI-Human Agreement (`agreement.json`)

- Status: `no_human_files` (`agreement.json`: `status`)
- `orders_1_to_60`: n=`0` (`agreement.json`: `subsets.orders_1_to_60.n`), raw_agreement=`null` (`agreement.json`: `subsets.orders_1_to_60.raw_agreement`), cohen_kappa=`null` (`agreement.json`: `subsets.orders_1_to_60.cohen_kappa`)
- `orders_61_plus`: n=`0` (`agreement.json`: `subsets.orders_61_plus.n`), raw_agreement=`null` (`agreement.json`: `subsets.orders_61_plus.raw_agreement`), cohen_kappa=`null` (`agreement.json`: `subsets.orders_61_plus.cohen_kappa`)
- `all_orders`: n=`0` (`agreement.json`: `subsets.all_orders.n`), raw_agreement=`null` (`agreement.json`: `subsets.all_orders.raw_agreement`), cohen_kappa=`null` (`agreement.json`: `subsets.all_orders.cohen_kappa`)

## 3. Model Performance on Taglish Set (`<model>/external_metrics.json`, `external_bootstrap_ci.json`)

| Model | n | Accuracy [95% CI] | Precision (NC) | Recall (NC) | F1 (NC) [95% CI] | Macro F1 | Weighted F1 [95% CI] | CM `[[tn,fp],[fn,tp]]` | JSON Sources |
|---|---:|---|---:|---:|---|---:|---|---|---|
| roberta-tagalog | 152 | 0.2829 [0.2105, 0.3553] | 0.2263 | 0.9118 | 0.3626 [0.2675, 0.4481] | 0.2715 | 0.2212 [0.1458, 0.2960] | `[[12, 106], [3, 31]]` | `roberta-tagalog/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.roberta-tagalog.*` |
| mbert | 152 | 0.2434 [0.1776, 0.3158] | 0.2207 | 0.9412 | 0.3575 [0.2659, 0.4421] | 0.2188 | 0.1421 [0.0817, 0.2123] | `[[5, 113], [2, 32]]` | `mbert/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.mbert.*` |
| xlmr | 152 | 0.2632 [0.1974, 0.3291] | 0.2292 | 0.9706 | 0.3708 [0.2771, 0.4550] | 0.2409 | 0.1692 [0.0986, 0.2410] | `[[7, 111], [1, 33]]` | `xlmr/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.xlmr.*` |
| baseline-tfidf | 152 | 0.2632 [0.1974, 0.3355] | 0.2174 | 0.8824 | 0.3488 [0.2576, 0.4358] | 0.2502 | 0.1957 [0.1243, 0.2697] | `[[10, 108], [4, 30]]` | `baseline-tfidf/external_metrics.json`: `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`, `n`; `external_bootstrap_ci.json`: `per_model.baseline-tfidf.*` |

- Bootstrap resamples: `2000` (`external_bootstrap_ci.json`: `resamples`), n=`152` (`external_bootstrap_ci.json`: `n`).
- Paired acc diff `roberta-tagalog minus mbert`: mean=`+0.0388`, CI95=`[-0.0066, 0.0855]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.roberta-tagalog minus mbert`)
- Paired acc diff `roberta-tagalog minus xlmr`: mean=`+0.0201`, CI95=`[-0.0263, 0.0724]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.roberta-tagalog minus xlmr`)
- Paired acc diff `roberta-tagalog minus baseline-tfidf`: mean=`+0.0201`, CI95=`[-0.0461, 0.0855]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.roberta-tagalog minus baseline-tfidf`)
- Paired acc diff `mbert minus xlmr`: mean=`-0.0187`, CI95=`[-0.0592, 0.0263]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.mbert minus xlmr`)
- Paired acc diff `mbert minus baseline-tfidf`: mean=`-0.0188`, CI95=`[-0.0724, 0.0395]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.mbert minus baseline-tfidf`)
- Paired acc diff `xlmr minus baseline-tfidf`: mean=`-0.0000`, CI95=`[-0.0592, 0.0592]`, excludes_zero=`False` (`external_bootstrap_ci.json`: `paired_accuracy_difference.xlmr minus baseline-tfidf`)

## 4. Pairwise McNemar Tests (`external_mcnemar_holm.json`)

| Pair | b | c | p-value | Holm-adjusted p | Significant (alpha=0.05) | JSON Key |
|---|---:|---:|---:|---:|---|---|
| roberta-tagalog vs mbert | 10 | 4 | 0.1796 | 0.5387 | `False` | `external_mcnemar_holm.json`: `tests[0]` |
| roberta-tagalog vs xlmr | 9 | 6 | 0.6072 | 1 | `False` | `external_mcnemar_holm.json`: `tests[1]` |
| roberta-tagalog vs baseline-tfidf | 16 | 13 | 0.7103 | null | `None` | `external_mcnemar_holm.json`: `tests[2]` |
| mbert vs xlmr | 4 | 7 | 0.5488 | 1 | `False` | `external_mcnemar_holm.json`: `tests[3]` |
| mbert vs baseline-tfidf | 8 | 11 | 0.6476 | null | `None` | `external_mcnemar_holm.json`: `tests[4]` |
| xlmr vs baseline-tfidf | 11 | 11 | 1 | null | `None` | `external_mcnemar_holm.json`: `tests[5]` |

## 5. Results by Post Length (`external_length_bins.json`)

| Model | Bin | n | n_credible | n_not_credible | Accuracy | Wilson 95% CI | Credible called NC | NC Recall | JSON Key |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| roberta-tagalog | all_posts | 152 | 118 | 34 | 0.2829 | [0.2173, 0.3592] | 0.8983 | 0.9118 | `external_length_bins.json`: `models.roberta-tagalog.all_posts` |
| roberta-tagalog | under_20_words | 15 | 6 | 9 | 0.4667 | [0.2481, 0.6988] | 1.0000 | 0.7778 | `external_length_bins.json`: `models.roberta-tagalog.under_20_words` |
| roberta-tagalog | 20_to_39_words | 86 | 68 | 18 | 0.2907 | [0.2053, 0.3940] | 0.8824 | 0.9444 | `external_length_bins.json`: `models.roberta-tagalog.20_to_39_words` |
| roberta-tagalog | 40_to_99_words | 50 | 43 | 7 | 0.2200 | [0.1275, 0.3524] | 0.9070 | 1.0000 | `external_length_bins.json`: `models.roberta-tagalog.40_to_99_words` |
| roberta-tagalog | 100_plus_words | 1 | 1 | 0 | 0.0000 | [0.0000, 0.7935] | 1.0000 | null | `external_length_bins.json`: `models.roberta-tagalog.100_plus_words` |
| mbert | all_posts | 152 | 118 | 34 | 0.2434 | [0.1821, 0.3174] | 0.9576 | 0.9412 | `external_length_bins.json`: `models.mbert.all_posts` |
| mbert | under_20_words | 15 | 6 | 9 | 0.4667 | [0.2481, 0.6988] | 1.0000 | 0.7778 | `external_length_bins.json`: `models.mbert.under_20_words` |
| mbert | 20_to_39_words | 86 | 68 | 18 | 0.2093 | [0.1367, 0.3068] | 1.0000 | 1.0000 | `external_length_bins.json`: `models.mbert.20_to_39_words` |
| mbert | 40_to_99_words | 50 | 43 | 7 | 0.2400 | [0.1430, 0.3741] | 0.8837 | 1.0000 | `external_length_bins.json`: `models.mbert.40_to_99_words` |
| mbert | 100_plus_words | 1 | 1 | 0 | 0.0000 | [0.0000, 0.7935] | 1.0000 | null | `external_length_bins.json`: `models.mbert.100_plus_words` |
| xlmr | all_posts | 152 | 118 | 34 | 0.2632 | [0.1996, 0.3384] | 0.9407 | 0.9706 | `external_length_bins.json`: `models.xlmr.all_posts` |
| xlmr | under_20_words | 15 | 6 | 9 | 0.6000 | [0.3575, 0.8018] | 1.0000 | 1.0000 | `external_length_bins.json`: `models.xlmr.under_20_words` |
| xlmr | 20_to_39_words | 86 | 68 | 18 | 0.2326 | [0.1559, 0.3321] | 0.9706 | 1.0000 | `external_length_bins.json`: `models.xlmr.20_to_39_words` |
| xlmr | 40_to_99_words | 50 | 43 | 7 | 0.2200 | [0.1275, 0.3524] | 0.8837 | 0.8571 | `external_length_bins.json`: `models.xlmr.40_to_99_words` |
| xlmr | 100_plus_words | 1 | 1 | 0 | 0.0000 | [0.0000, 0.7935] | 1.0000 | null | `external_length_bins.json`: `models.xlmr.100_plus_words` |

## 6. Confidence Check (`external_confidence_check.json`)

| Model | Scale | n | Errors | Median Conf Wrong | Median Conf Right | Errors >=0.90 | Errors >=0.99 | Share >=0.99 | JSON Key |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| roberta-tagalog | raw | 152 | 109 | 0.9983 | 0.9985 | 105 | 82 | 0.7632 | `external_confidence_check.json`: `models.roberta-tagalog` |
| roberta-tagalog | calibrated | 152 | 109 | 0.9621 | 0.9644 | 83 | 0 | 0.0000 | `external_confidence_check.json`: `models.roberta-tagalog.calibrated` |
| mbert | raw | 152 | 115 | 0.9896 | 0.9953 | 109 | 54 | 0.5197 | `external_confidence_check.json`: `models.mbert` |
| mbert | calibrated | 152 | 115 | 0.9659 | 0.9808 | 102 | 0 | 0.0000 | `external_confidence_check.json`: `models.mbert.calibrated` |
| xlmr | raw | 152 | 112 | 0.9965 | 0.9977 | 110 | 86 | 0.7566 | `external_confidence_check.json`: `models.xlmr` |
| xlmr | calibrated | 152 | 112 | 0.9551 | 0.9640 | 99 | 0 | 0.0000 | `external_confidence_check.json`: `models.xlmr.calibrated` |

## 7. Predictor Ranking (`predictors/ranking.json`)

- Matched rows: `152` (`predictors/ranking.json`: `inputs.n_matched`), not_credible(y=1)=`34`, credible(y=0)=`118` (`predictors/ranking.json`: `inputs.label_counts_matched`)
- Runtime: `873.3`s (`predictors/ranking.json`: `runtime_seconds`)

| Model | Status | n | n_not_credible | n_credible | ROC AUC | Brier | Log Loss | Accuracy | Shuffle p | JSON Key |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M1_content | fitted | 152 | 34 | 118 | 0.6270 | 0.1736 | 0.5347 | 0.7724 | 0.0480 | `predictors/ranking.json`: `models.M1_content` |
| M2_content_engagement | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_content_engagement` |
| M3_content_source | fitted | 152 | 34 | 118 | 0.9035 | 0.0977 | 0.3250 | 0.8527 | 0.0010 | `predictors/ranking.json`: `models.M3_content_source` |
| M4_content_roberta-tagalog | fitted | 152 | 34 | 118 | 0.6262 | 0.1748 | 0.5396 | 0.7714 | null | `predictors/ranking.json`: `models.M4_content_roberta-tagalog` |
| M4_content_mbert | fitted | 152 | 34 | 118 | 0.6243 | 0.1742 | 0.5472 | 0.7714 | null | `predictors/ranking.json`: `models.M4_content_mbert` |
| M4_content_xlmr | fitted | 152 | 34 | 118 | 0.6288 | 0.1723 | 0.5293 | 0.7751 | null | `predictors/ranking.json`: `models.M4_content_xlmr` |
| M2_subset_content | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_subset_content` |
| M2_subset_content_source | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_subset_content_source` |
| M2_subset_content_engagement_source | not_enough_data | 95 | 14 | 81 | — | — | — | — | — | `predictors/ranking.json`: `models.M2_subset_content_engagement_source` |

- Route `with_factcheck_link`: n=`62`, not_credible=`33`, credible=`29`, share_nc=`0.5323` (`predictors/ranking.json`: `collection_route_check.label_counts_per_route.with_factcheck_link`)
- Route `without_factcheck_link`: n=`90`, not_credible=`1`, credible=`89`, share_nc=`0.0111` (`predictors/ranking.json`: `collection_route_check.label_counts_per_route.without_factcheck_link`)

## 8. Merged Scorecard (`scorecard/scorecard.json`)

- `human_label_ranking` status: `available` (`scorecard/scorecard.json`: `sources_present.human_label_ranking`)
- Corpus A total posts: `448` (`scorecard/scorecard.json`: `corpus_a_meta.n_total_posts`)
- Line C rows: `17746`, CV ROC AUC=`0.7737` (`scorecard/scorecard.json`: `line_c_meta.n_rows`, `line_c_meta.cv_roc_auc_mean`)

| Category | Taglish n | Taglish Consensus Rank | Train Rank | Human-Label Rank | JSON Key |
|---|---:|---:|---:|---|---|
| `emphasis` | 198 | 1.0 | 7 | `None` | `scorecard/scorecard.json`: `rows[0]` |
| `links_tags` | 194 | 2.0 | 5 | `None` | `scorecard/scorecard.json`: `rows[1]` |
| `candidate_names` | 184 | 3.0 | 4 | `7` | `scorecard/scorecard.json`: `rows[2]` |
| `numbers_dates` | 144 | 4.0 | 2 | `None` | `scorecard/scorecard.json`: `rows[3]` |
| `election_terms` | 272 | 5.0 | 10 | `None` | `scorecard/scorecard.json`: `rows[4]` |
| `english_function` | 305 | 7.0 | 8 | `None` | `scorecard/scorecard.json`: `rows[5]` |
| `tagalog_function` | 438 | 7.0 | 1 | `None` | `scorecard/scorecard.json`: `rows[6]` |
| `news_outlets` | 41 | 8.0 | 6 | `None` | `scorecard/scorecard.json`: `rows[7]` |
| `accusation_verdict` | 28 | null | 9 | `None` | `scorecard/scorecard.json`: `rows[8]` |
| `hearsay_attribution` | 26 | null | 3 | `4` | `scorecard/scorecard.json`: `rows[9]` |
