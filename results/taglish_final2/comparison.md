> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Model comparison (NC = not credible, the positive class)

## Internal formal test set

| Model | Acc | Precision (NC) | Recall (NC) | F1 (NC) | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|---|
| roberta-tagalog | 0.9450 | 0.9103 | 0.9390 | 0.9244 | 0.9406 | 0.9452 |
| mbert | 0.9301 | 0.8810 | 0.9302 | 0.9049 | 0.9248 | 0.9305 |
| xlmr | 0.9427 | 0.9150 | 0.9258 | 0.9204 | 0.9378 | 0.9428 |
| baseline-tfidf | 0.9266 | 0.8752 | 0.9273 | 0.9005 | 0.9212 | 0.9271 |

**McNemar (b = row-model right & col-model wrong; c = reverse)**

Holm correction is applied over the 3 pairwise tests between the transformers; pairs with the TF-IDF baseline are descriptive and uncorrected.

| Pair | b | c | p-value | Holm-adjusted p | Significant (adj. p<0.05) |
|---|---|---|---|---|---|
| roberta-tagalog vs mbert | 151 | 94 | 0.0003466 | 0.00104 | yes |
| roberta-tagalog vs xlmr | 94 | 85 | 0.5499 | 0.5499 | no |
| roberta-tagalog vs baseline-tfidf | 176 | 106 | 3.976e-05 | n/a (uncorrected) | yes (uncorrected) |
| mbert vs xlmr | 94 | 142 | 0.002218 | 0.004435 | yes |
| mbert vs baseline-tfidf | 156 | 143 | 0.4877 | n/a (uncorrected) | no (uncorrected) |
| xlmr vs baseline-tfidf | 176 | 115 | 0.000436 | n/a (uncorrected) | yes (uncorrected) |

## Supplementary Taglish election test set

| Model | Acc | Precision (NC) | Recall (NC) | F1 (NC) | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|---|
| roberta-tagalog | 0.2269 | 0.1617 | 0.9048 | 0.2744 | 0.2236 | 0.1892 |
| mbert | 0.1692 | 0.1548 | 0.9286 | 0.2653 | 0.1548 | 0.0800 |
| xlmr | 0.2038 | 0.1660 | 0.9762 | 0.2837 | 0.1938 | 0.1329 |
| baseline-tfidf | 0.2077 | 0.1555 | 0.8810 | 0.2643 | 0.2030 | 0.1615 |

**McNemar (b = row-model right & col-model wrong; c = reverse)**

Holm correction is applied over the 3 pairwise tests between the transformers; pairs with the TF-IDF baseline are descriptive and uncorrected.

| Pair | b | c | p-value | Holm-adjusted p | Significant (adj. p<0.05) |
|---|---|---|---|---|---|
| roberta-tagalog vs mbert | 19 | 4 | 0.002599 | 0.007798 | yes |
| roberta-tagalog vs xlmr | 17 | 11 | 0.3447 | 0.3447 | no |
| roberta-tagalog vs baseline-tfidf | 25 | 20 | 0.551 | n/a (uncorrected) | no (uncorrected) |
| mbert vs xlmr | 4 | 13 | 0.04904 | 0.09808 | no |
| mbert vs baseline-tfidf | 9 | 19 | 0.08897 | n/a (uncorrected) | no (uncorrected) |
| xlmr vs baseline-tfidf | 17 | 18 | 1 | n/a (uncorrected) | no (uncorrected) |

**95% paired bootstrap CIs** (2000 resamples, n = 260; single run, single seed)

| Model | Accuracy [95% CI] | F1 (NC) [95% CI] | Weighted F1 [95% CI] |
|---|---|---|---|
| roberta-tagalog | 0.2269 [0.1807, 0.2769] | 0.2744 [0.2101, 0.3404] | 0.1892 [0.1350, 0.2441] |
| mbert | 0.1692 [0.1269, 0.2155] | 0.2653 [0.2035, 0.3322] | 0.0800 [0.0442, 0.1227] |
| xlmr | 0.2038 [0.1577, 0.2577] | 0.2837 [0.2191, 0.3541] | 0.1329 [0.0839, 0.1866] |
| baseline-tfidf | 0.2077 [0.1653, 0.2615] | 0.2643 [0.2015, 0.3333] | 0.1615 [0.1103, 0.2191] |
