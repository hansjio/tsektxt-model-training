> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Predictor Ranking: Association with the Human Label, Not Cause

- **Date:** 2026-12-02 | **Seed:** 42 | **Matched rows:** 260
- **Target:** `y = 1` when NOT credible (`label == 0` in `clean_annotations.py`).
- **Estimator:** unweighted L2 logistic regression (inner 5-fold CV for C in {0.01, 0.03, 0.1, 0.3, 1, 3} on log loss; outer 5-fold CV repeated 20 times).

## 1. Model Performance Summary

| Model | Status | n | Not Credible (y=1) | Credible (y=0) | ROC AUC | Brier | Log Loss | Accuracy | Majority Acc | Shuffle p |
|---|---|---|---|---|---|---|---|---|---|---|
| M1_content | fitted | 260 | 42 | 218 | 0.5970 | 0.1341 | 0.4400 | 0.8383 | 0.8385 | 0.0619 |
| M2_content_engagement | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |
| M3_content_source | fitted | 260 | 42 | 218 | 0.8439 | 0.0879 | 0.3109 | 0.8827 | 0.8385 | 0.0010 |
| M4_content_roberta-tagalog | fitted | 260 | 42 | 218 | 0.5825 | 0.1348 | 0.4413 | 0.8381 | 0.8385 | — |
| M4_content_mbert | fitted | 260 | 42 | 218 | 0.5854 | 0.1351 | 0.4437 | 0.8379 | 0.8385 | — |
| M4_content_xlmr | fitted | 260 | 42 | 218 | 0.5888 | 0.1342 | 0.4396 | 0.8385 | 0.8385 | — |
| M2_subset_content | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |
| M2_subset_content_source | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |
| M2_subset_content_engagement_source | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |

## 2. Paired Block Comparisons (OOB Bootstrap 95% CI)

| Comparison | Rows | AUC Diff | Boot Mean Diff [95% CI] | Excludes 0 |
|---|---|---|---|---|
| M3_content_source minus M1_content | all_rows | +0.2468 | +0.2632 [+0.1151, +0.4009] | yes |
| M4_content_roberta-tagalog minus M1_content | all_rows | -0.0145 | -0.0048 [-0.0464, +0.0205] | no |
| M4_content_roberta-tagalog minus M3_content_source | all_rows | -0.2614 | -0.2679 [-0.4144, -0.1250] | yes |
| M4_content_mbert minus M1_content | all_rows | -0.0116 | -0.0056 [-0.0577, +0.0222] | no |
| M4_content_mbert minus M3_content_source | all_rows | -0.2584 | -0.2688 [-0.4081, -0.1284] | yes |
| M4_content_xlmr minus M1_content | all_rows | -0.0083 | -0.0100 [-0.0540, +0.0129] | no |
| M4_content_xlmr minus M3_content_source | all_rows | -0.2551 | -0.2732 [-0.4330, -0.1221] | yes |

## 3. Predictor Importance Rankings (Association with Human Label, Not Cause)

### M1_content

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0638 [-0.0253, +0.1462] | 92.6% | 0.817 [0.516, 0.998] (per 1 SD) |
| 2 | `has_question` | +0.0240 [-0.0399, +0.0852] | 77.8% | 1.475 [0.861, 3.544] (1 vs 0) |
| 3 | `has_url` | +0.0226 [-0.0272, +0.0738] | 88.4% | 0.597 [0.069, 0.962] (1 vs 0) |
| 4 | `caps_word_ratio` | +0.0142 [-0.0821, +0.0798] | 63.2% | 1.190 [0.939, 1.707] (per 1 SD) |
| 5 | `has_hearsay` | +0.0044 [-0.0365, +0.0381] | 69.8% | 0.749 [0.148, 1.315] (1 vs 0) |
| 6 | `mentions_politician` | -0.0097 [-0.0663, +0.0211] | 36.4% | 0.943 [0.511, 1.396] (1 vs 0) |
| 7 | `log_words` | -0.0122 [-0.0891, +0.0262] | 34.0% | 1.041 [0.819, 1.448] (per 1 SD) |
| 8 | `has_exclaim` | -0.0143 [-0.0709, +0.0186] | 37.8% | 0.978 [0.345, 1.963] (1 vs 0) |

### M2_content_engagement
> Warning: Guard triggered: n=95 (need >= 100), smaller class=14 (need >= 30).
- Status: `not_enough_data` (n=95, not_credible=14, credible=81).

### M3_content_source

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `source_type` | +0.2169 [+0.1349, +0.3832] | 100.0% | ordinary_user vs news_outlet: 2.22 [1.26, 21.22]; other: n/a; page_or_group vs news_outlet: 1.99 [0.98, 5.20]; politician_or_official vs news_outlet: 1.62 [0.62, 3.38]; public_figure_or_influencer vs news_outlet: 2.06 [0.91, 15.38]; unknown vs news_outlet: 11.69 [6.88, 376.95] |
| 2 | `has_question` | +0.0136 [-0.0163, +0.0458] | 77.6% | 2.363 [0.927, 13.745] (1 vs 0) |
| 3 | `tl_ratio` | +0.0057 [-0.0210, +0.0261] | 62.2% | 0.751 [0.464, 1.105] (per 1 SD) |
| 4 | `platform` | +0.0048 [-0.0221, +0.0522] | 65.0% | facebook vs x: 2.56 [0.67, 6.05]; reddit vs x: 1.21 [0.23, 3.29] |
| 5 | `caps_word_ratio` | +0.0030 [-0.0214, +0.0267] | 63.0% | 1.350 [0.972, 2.194] (per 1 SD) |
| 6 | `has_exclaim` | -0.0043 [-0.0254, +0.0136] | 22.6% | 1.235 [0.352, 5.796] (1 vs 0) |
| 7 | `mentions_politician` | -0.0044 [-0.0280, +0.0083] | 17.6% | 1.103 [0.453, 3.120] (1 vs 0) |
| 8 | `has_url` | -0.0068 [-0.0437, +0.0206] | 38.4% | 0.470 [0.015, 2.599] (1 vs 0) |
| 9 | `has_hearsay` | -0.0096 [-0.0490, +0.0172] | 37.8% | 0.535 [0.019, 1.968] (1 vs 0) |
| 10 | `log_words` | -0.0119 [-0.0537, +0.0113] | 15.8% | 0.968 [0.526, 1.571] (per 1 SD) |

### M4_content_roberta-tagalog

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0659 [-0.0434, +0.1331] | 91.8% | 0.899 [0.542, 1.000] (per 1 SD) |
| 2 | `has_url` | +0.0212 [-0.0286, +0.0764] | 85.0% | 0.793 [0.076, 0.952] (1 vs 0) |
| 3 | `caps_word_ratio` | +0.0188 [-0.0697, +0.0947] | 62.0% | 1.101 [0.927, 1.717] (per 1 SD) |
| 4 | `has_question` | +0.0171 [-0.0415, +0.0756] | 75.4% | 1.247 [0.862, 3.549] (1 vs 0) |
| 5 | `has_hearsay` | +0.0035 [-0.0403, +0.0421] | 58.6% | 0.862 [0.212, 1.280] (1 vs 0) |
| 6 | `model_score_roberta-tagalog` | -0.0036 [-0.0475, +0.0282] | 43.6% | 1.004 [0.891, 1.261] (per 1 SD) |
| 7 | `log_words` | -0.0120 [-0.0900, +0.0275] | 30.2% | 1.019 [0.831, 1.452] (per 1 SD) |
| 8 | `mentions_politician` | -0.0120 [-0.0721, +0.0204] | 25.4% | 0.981 [0.520, 1.424] (1 vs 0) |
| 9 | `has_exclaim` | -0.0136 [-0.0672, +0.0142] | 28.0% | 0.999 [0.347, 1.985] (1 vs 0) |

### M4_content_mbert

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0719 [-0.0347, +0.1437] | 91.8% | 0.899 [0.532, 1.001] (per 1 SD) |
| 2 | `has_url` | +0.0233 [-0.0309, +0.0742] | 85.4% | 0.793 [0.074, 0.981] (1 vs 0) |
| 3 | `has_question` | +0.0156 [-0.0330, +0.0794] | 77.2% | 1.249 [0.898, 3.612] (1 vs 0) |
| 4 | `has_hearsay` | +0.0032 [-0.0415, +0.0368] | 64.0% | 0.863 [0.234, 1.271] (1 vs 0) |
| 5 | `caps_word_ratio` | -0.0024 [-0.0680, +0.0642] | 48.8% | 1.091 [0.917, 1.632] (per 1 SD) |
| 6 | `model_score_mbert` | -0.0069 [-0.0522, +0.0307] | 41.0% | 0.948 [0.751, 1.274] (per 1 SD) |
| 7 | `has_exclaim` | -0.0094 [-0.0607, +0.0178] | 30.4% | 0.999 [0.365, 2.003] (1 vs 0) |
| 8 | `log_words` | -0.0125 [-0.0802, +0.0231] | 31.4% | 1.018 [0.826, 1.424] (per 1 SD) |
| 9 | `mentions_politician` | -0.0149 [-0.0682, +0.0216] | 30.0% | 0.980 [0.543, 1.381] (1 vs 0) |

### M4_content_xlmr

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0630 [-0.0320, +0.1431] | 91.6% | 0.820 [0.542, 1.004] (per 1 SD) |
| 2 | `has_question` | +0.0204 [-0.0363, +0.0833] | 77.4% | 1.468 [0.861, 3.371] (1 vs 0) |
| 3 | `has_url` | +0.0172 [-0.0314, +0.0682] | 83.4% | 0.600 [0.074, 0.982] (1 vs 0) |
| 4 | `caps_word_ratio` | +0.0115 [-0.0867, +0.0668] | 56.2% | 1.191 [0.931, 1.709] (per 1 SD) |
| 5 | `has_hearsay` | +0.0020 [-0.0413, +0.0385] | 63.0% | 0.756 [0.229, 1.355] (1 vs 0) |
| 6 | `model_score_xlmr` | -0.0047 [-0.0490, +0.0223] | 39.2% | 1.046 [0.820, 1.551] (per 1 SD) |
| 7 | `log_words` | -0.0089 [-0.0845, +0.0246] | 29.6% | 1.042 [0.816, 1.449] (per 1 SD) |
| 8 | `has_exclaim` | -0.0118 [-0.0564, +0.0140] | 27.4% | 0.982 [0.371, 1.992] (1 vs 0) |
| 9 | `mentions_politician` | -0.0146 [-0.0700, +0.0191] | 32.2% | 0.948 [0.528, 1.402] (1 vs 0) |

### M2_subset_content
> Warning: Guard triggered: n=95 (need >= 100), smaller class=14 (need >= 30).
- Status: `not_enough_data` (n=95, not_credible=14, credible=81).

### M2_subset_content_source
> Warning: Guard triggered: n=95 (need >= 100), smaller class=14 (need >= 30).
- Status: `not_enough_data` (n=95, not_credible=14, credible=81).

### M2_subset_content_engagement_source
> Warning: Guard triggered: n=95 (need >= 100), smaller class=14 (need >= 30).
- Status: `not_enough_data` (n=95, not_credible=14, credible=81).

## 4. Collection-Route Check

### Label counts per route

| Route | n | Not Credible (y=1) | Credible (y=0) | % Not Credible | Missing Any Engagement |
|---|---|---|---|---|---|
| with_factcheck_link | 86 | 37 | 49 | 43.0% | 70 |
| without_factcheck_link | 174 | 5 | 169 | 2.9% | 95 |

### Predicting collection route (with vs without fact-check link)

| Feature Set | Status | n | With FC Link | Without FC Link | Route ROC AUC |
|---|---|---|---|---|---|
| content | fitted | 260 | 86 | 174 | 0.5819 |
| source | fitted | 260 | 86 | 174 | 0.9099 |
| content+source | fitted | 260 | 86 | 174 | 0.9302 |
| engagement | not_enough_data | 95 | 16 | 79 | — |
| content+engagement | not_enough_data | 95 | 16 | 79 | — |
| content+engagement+source | not_enough_data | 95 | 16 | 79 | — |
| content+model_score_roberta-tagalog | fitted | 260 | 86 | 174 | 0.5761 |
| content+model_score_mbert | fitted | 260 | 86 | 174 | 0.5731 |
| content+model_score_xlmr | fitted | 260 | 86 | 174 | 0.5942 |

### M1 (content) within each collection route

- **with_factcheck_link**: `not_enough_data` (n=86, not_credible=37, credible=49)
- **without_factcheck_link**: `not_enough_data` (n=174, not_credible=5, credible=169)
