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
| roberta-tagalog | 0.2829 | 0.2263 | 0.9118 | 0.3626 | 0.2715 | 0.2212 |
| mbert | 0.2434 | 0.2207 | 0.9412 | 0.3575 | 0.2188 | 0.1421 |
| xlmr | 0.2632 | 0.2292 | 0.9706 | 0.3708 | 0.2409 | 0.1692 |
| baseline-tfidf | 0.2632 | 0.2174 | 0.8824 | 0.3488 | 0.2502 | 0.1957 |

**McNemar (b = row-model right & col-model wrong; c = reverse)**

Holm correction is applied over the 3 pairwise tests between the transformers; pairs with the TF-IDF baseline are descriptive and uncorrected.

| Pair | b | c | p-value | Holm-adjusted p | Significant (adj. p<0.05) |
|---|---|---|---|---|---|
| roberta-tagalog vs mbert | 10 | 4 | 0.1796 | 0.5387 | no |
| roberta-tagalog vs xlmr | 9 | 6 | 0.6072 | 1 | no |
| roberta-tagalog vs baseline-tfidf | 16 | 13 | 0.7103 | n/a (uncorrected) | no (uncorrected) |
| mbert vs xlmr | 4 | 7 | 0.5488 | 1 | no |
| mbert vs baseline-tfidf | 8 | 11 | 0.6476 | n/a (uncorrected) | no (uncorrected) |
| xlmr vs baseline-tfidf | 11 | 11 | 1 | n/a (uncorrected) | no (uncorrected) |

**95% paired bootstrap CIs** (2000 resamples, n = 152; single run, single seed)

| Model | Accuracy [95% CI] | F1 (NC) [95% CI] | Weighted F1 [95% CI] |
|---|---|---|---|
| roberta-tagalog | 0.2829 [0.2105, 0.3553] | 0.3626 [0.2675, 0.4481] | 0.2212 [0.1458, 0.2960] |
| mbert | 0.2434 [0.1776, 0.3158] | 0.3575 [0.2659, 0.4421] | 0.1421 [0.0817, 0.2123] |
| xlmr | 0.2632 [0.1974, 0.3291] | 0.3708 [0.2771, 0.4550] | 0.1692 [0.0986, 0.2410] |
| baseline-tfidf | 0.2632 [0.1974, 0.3355] | 0.3488 [0.2576, 0.4358] | 0.1957 [0.1243, 0.2697] |
