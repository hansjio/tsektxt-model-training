> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Predictor Ranking: Association with the Human Label, Not Cause

- **Date:** 2026-12-02 | **Seed:** 42 | **Matched rows:** 152
- **Target:** `y = 1` when NOT credible (`label == 0` in `clean_annotations.py`).
- **Estimator:** unweighted L2 logistic regression (inner 5-fold CV for C in {0.01, 0.03, 0.1, 0.3, 1, 3} on log loss; outer 5-fold CV repeated 20 times).

## 1. Model Performance Summary

| Model | Status | n | Not Credible (y=1) | Credible (y=0) | ROC AUC | Brier | Log Loss | Accuracy | Majority Acc | Shuffle p |
|---|---|---|---|---|---|---|---|---|---|---|
| M1_content (!) | fitted | 152 | 34 | 118 | 0.6270 | 0.1736 | 0.5347 | 0.7724 | 0.7763 | 0.0480 |
| M2_content_engagement | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |
| M3_content_source (!) | fitted | 152 | 34 | 118 | 0.9035 | 0.0977 | 0.3250 | 0.8527 | 0.7763 | 0.0010 |
| M4_content_roberta-tagalog (!) | fitted | 152 | 34 | 118 | 0.6262 | 0.1748 | 0.5396 | 0.7714 | 0.7763 | — |
| M4_content_mbert (!) | fitted | 152 | 34 | 118 | 0.6243 | 0.1742 | 0.5472 | 0.7714 | 0.7763 | — |
| M4_content_xlmr (!) | fitted | 152 | 34 | 118 | 0.6288 | 0.1723 | 0.5293 | 0.7751 | 0.7763 | — |
| M2_subset_content | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |
| M2_subset_content_source | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |
| M2_subset_content_engagement_source | `not_enough_data` | 95 | 14 | 81 | — | — | — | — | — | — |

## 2. Paired Block Comparisons (OOB Bootstrap 95% CI)

| Comparison | Rows | AUC Diff | Boot Mean Diff [95% CI] | Excludes 0 |
|---|---|---|---|---|
| M3_content_source minus M1_content | all_rows | +0.2765 | +0.2953 [+0.1606, +0.4486] | yes |
| M4_content_roberta-tagalog minus M1_content | all_rows | -0.0008 | -0.0080 [-0.0588, +0.0211] | no |
| M4_content_roberta-tagalog minus M3_content_source | all_rows | -0.2772 | -0.3033 [-0.4568, -0.1672] | yes |
| M4_content_mbert minus M1_content | all_rows | -0.0027 | -0.0035 [-0.0558, +0.0332] | no |
| M4_content_mbert minus M3_content_source | all_rows | -0.2792 | -0.2988 [-0.4461, -0.1672] | yes |
| M4_content_xlmr minus M1_content | all_rows | +0.0018 | -0.0124 [-0.0613, +0.0155] | no |
| M4_content_xlmr minus M3_content_source | all_rows | -0.2747 | -0.3076 [-0.4510, -0.1719] | yes |

## 3. Predictor Importance Rankings (Association with Human Label, Not Cause)

### M1_content
> Warning: Smaller class has 34 rows (< 40); intervals may be wide.

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0831 [-0.0558, +0.1690] | 91.0% | 0.818 [0.454, 0.979] (per 1 SD) |
| 2 | `has_url` | +0.0622 [+0.0031, +0.1256] | 99.2% | 0.493 [0.015, 0.770] (1 vs 0) |
| 3 | `has_question` | +0.0273 [-0.0398, +0.0812] | 78.2% | 1.423 [0.769, 4.992] (1 vs 0) |
| 4 | `has_hearsay` | +0.0231 [-0.0298, +0.0670] | 82.0% | 0.695 [0.028, 1.363] (1 vs 0) |
| 5 | `log_words` | +0.0042 [-0.0864, +0.0638] | 58.6% | 0.909 [0.592, 1.147] (per 1 SD) |
| 6 | `has_exclaim` | -0.0105 [-0.0782, +0.0250] | 36.8% | 1.099 [0.337, 3.355] (1 vs 0) |
| 7 | `mentions_politician` | -0.0151 [-0.0895, +0.0211] | 27.4% | 0.996 [0.515, 1.888] (1 vs 0) |
| 8 | `caps_word_ratio` | -0.0227 [-0.1009, +0.0329] | 26.8% | 1.076 [0.666, 1.624] (per 1 SD) |

### M2_content_engagement
> Warning: Guard triggered: n=95 (need >= 100), smaller class=14 (need >= 30).
- Status: `not_enough_data` (n=95, not_credible=14, credible=81).

### M3_content_source
> Warning: Smaller class has 34 rows (< 40); intervals may be wide.

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `source_type` | +0.2743 [+0.1531, +0.4302] | 100.0% | news_outlet vs unknown: 0.02 [0.00, 0.12]; ordinary_user vs unknown: 0.07 [0.01, 0.25]; other vs unknown: 0.08 [0.01, 0.24]; page_or_group: n/a; politician_or_official vs unknown: 0.05 [0.00, 0.19]; public_figure_or_influencer vs unknown: 0.05 [0.00, 0.19] |
| 2 | `has_url` | +0.0230 [+0.0000, +0.0525] | 90.2% | 0.075 [0.014, 0.230] (1 vs 0) |
| 3 | `has_question` | +0.0086 [-0.0241, +0.0369] | 55.8% | 3.071 [0.709, 24.058] (1 vs 0) |
| 4 | `platform` | +0.0061 [-0.0178, +0.0487] | 49.4% | facebook vs x: 2.14 [0.56, 10.57] |
| 5 | `log_words` | +0.0016 [-0.0250, +0.0308] | 51.6% | 0.712 [0.366, 1.110] (per 1 SD) |
| 6 | `tl_ratio` | +0.0015 [-0.0254, +0.0238] | 40.2% | 0.717 [0.363, 1.090] (per 1 SD) |
| 7 | `has_exclaim` | +0.0009 [-0.0330, +0.0288] | 29.4% | 2.496 [0.260, 19.786] (1 vs 0) |
| 8 | `caps_word_ratio` | +0.0004 [-0.0220, +0.0183] | 23.6% | 1.259 [0.822, 2.366] (per 1 SD) |
| 9 | `mentions_politician` | -0.0025 [-0.0263, +0.0185] | 25.4% | 1.585 [0.576, 8.630] (1 vs 0) |
| 10 | `has_hearsay` | -0.0028 [-0.0409, +0.0298] | 34.4% | 0.255 [0.004, 3.238] (1 vs 0) |

### M4_content_roberta-tagalog
> Warning: Smaller class has 34 rows (< 40); intervals may be wide.

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0878 [-0.0569, +0.1612] | 90.8% | 0.727 [0.475, 0.986] (per 1 SD) |
| 2 | `has_url` | +0.0634 [+0.0077, +0.1375] | 98.0% | 0.246 [0.025, 0.775] (1 vs 0) |
| 3 | `has_question` | +0.0344 [-0.0464, +0.0822] | 69.6% | 1.679 [0.775, 4.607] (1 vs 0) |
| 4 | `has_hearsay` | +0.0233 [-0.0325, +0.0701] | 75.8% | 0.548 [0.046, 1.422] (1 vs 0) |
| 5 | `log_words` | +0.0062 [-0.0954, +0.0574] | 48.4% | 0.856 [0.606, 1.124] (per 1 SD) |
| 6 | `model_score_roberta-tagalog` | -0.0049 [-0.0555, +0.0283] | 35.8% | 1.032 [0.833, 1.499] (per 1 SD) |
| 7 | `caps_word_ratio` | -0.0103 [-0.0758, +0.0464] | 31.6% | 1.126 [0.667, 1.559] (per 1 SD) |
| 8 | `has_exclaim` | -0.0110 [-0.0863, +0.0262] | 27.0% | 1.137 [0.342, 3.474] (1 vs 0) |
| 9 | `mentions_politician` | -0.0116 [-0.0870, +0.0243] | 23.0% | 0.973 [0.506, 1.816] (1 vs 0) |

### M4_content_mbert
> Warning: Smaller class has 34 rows (< 40); intervals may be wide.

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0931 [-0.0488, +0.1724] | 92.4% | 0.819 [0.432, 0.985] (per 1 SD) |
| 2 | `has_url` | +0.0635 [+0.0093, +0.1280] | 97.4% | 0.493 [0.028, 0.775] (1 vs 0) |
| 3 | `has_question` | +0.0320 [-0.0478, +0.0891] | 69.6% | 1.426 [0.858, 4.785] (1 vs 0) |
| 4 | `has_hearsay` | +0.0262 [-0.0291, +0.0661] | 76.0% | 0.696 [0.066, 1.352] (1 vs 0) |
| 5 | `log_words` | +0.0073 [-0.0845, +0.0668] | 49.2% | 0.909 [0.617, 1.151] (per 1 SD) |
| 6 | `caps_word_ratio` | -0.0053 [-0.0649, +0.0520] | 32.8% | 1.070 [0.634, 1.487] (per 1 SD) |
| 7 | `model_score_mbert` | -0.0066 [-0.0503, +0.0448] | 35.4% | 0.976 [0.717, 2.069] (per 1 SD) |
| 8 | `has_exclaim` | -0.0082 [-0.0815, +0.0263] | 26.4% | 1.097 [0.382, 2.950] (1 vs 0) |
| 9 | `mentions_politician` | -0.0203 [-0.0864, +0.0247] | 20.8% | 0.996 [0.525, 1.813] (1 vs 0) |

### M4_content_xlmr
> Warning: Smaller class has 34 rows (< 40); intervals may be wide.

| Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|
| 1 | `tl_ratio` | +0.0909 [-0.0436, +0.1705] | 89.8% | 0.724 [0.476, 0.986] (per 1 SD) |
| 2 | `has_url` | +0.0603 [+0.0063, +0.1306] | 98.4% | 0.244 [0.022, 0.772] (1 vs 0) |
| 3 | `has_question` | +0.0272 [-0.0519, +0.0832] | 73.6% | 1.682 [0.817, 4.713] (1 vs 0) |
| 4 | `has_hearsay` | +0.0232 [-0.0203, +0.0690] | 80.0% | 0.543 [0.048, 1.418] (1 vs 0) |
| 5 | `log_words` | +0.0068 [-0.0826, +0.0602] | 54.4% | 0.856 [0.577, 1.140] (per 1 SD) |
| 6 | `model_score_xlmr` | -0.0071 [-0.0564, +0.0164] | 22.8% | 0.990 [0.654, 1.615] (per 1 SD) |
| 7 | `has_exclaim` | -0.0080 [-0.0827, +0.0257] | 31.6% | 1.137 [0.338, 3.438] (1 vs 0) |
| 8 | `mentions_politician` | -0.0143 [-0.0822, +0.0167] | 24.6% | 0.975 [0.530, 1.850] (1 vs 0) |
| 9 | `caps_word_ratio` | -0.0195 [-0.1000, +0.0315] | 24.8% | 1.117 [0.666, 1.561] (per 1 SD) |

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
| with_factcheck_link | 62 | 33 | 29 | 53.2% | 46 |
| without_factcheck_link | 90 | 1 | 89 | 1.1% | 11 |

### Predicting collection route (with vs without fact-check link)

| Feature Set | Status | n | With FC Link | Without FC Link | Route ROC AUC |
|---|---|---|---|---|---|
| content | fitted | 152 | 62 | 90 | 0.5879 |
| source | fitted | 152 | 62 | 90 | 0.9871 |
| content+source | fitted | 152 | 62 | 90 | 0.9945 |
| engagement | not_enough_data | 95 | 16 | 79 | — |
| content+engagement | not_enough_data | 95 | 16 | 79 | — |
| content+engagement+source | not_enough_data | 95 | 16 | 79 | — |
| content+model_score_roberta-tagalog | fitted | 152 | 62 | 90 | 0.5823 |
| content+model_score_mbert | fitted | 152 | 62 | 90 | 0.5813 |
| content+model_score_xlmr | fitted | 152 | 62 | 90 | 0.5849 |

### M1 (content) within each collection route

- **with_factcheck_link**: `not_enough_data` (n=62, not_credible=33, credible=29)
- **without_factcheck_link**: `not_enough_data` (n=90, not_credible=1, credible=89)
