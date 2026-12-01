# Threshold-Free Taglish Evaluation (ROC AUC, PR AUC, Precision@K)

- Dataset: `n = 152` (`34` not credible [0, positive class], `118` credible [1]; base rate = `0.2237`).
- Score: `P(not credible) = 1 - prob_credible` from frozen models (no threshold tuned, nothing fitted on Taglish).
- Uncertainty: `2000` paired bootstrap resamples (seed `42`), 95% percentile CIs.

## Why AUC Is Reported Alongside 0.5-Threshold Collapse

- **AUC does not depend on the broken 0.5 threshold.** Under the frozen 0.5 cutoff, all models predicted almost every Taglish post as not credible (accuracy 0.2434–0.2829 vs. 0.7763 majority rate). ROC AUC and PR AUC evaluate score ordering across *all* thresholds.
- **What AUC can show:** Whether a frozen model assigns higher `P(not credible)` to truly not-credible Taglish posts than to credible posts (ranking/discrimination), and how concentrated true not-credible posts are in the top 10 and top 20 highest-risk predictions compared with the 0.2237 base rate.
- **What AUC cannot show:** It does not fix the miscalibrated 0.5 operating threshold without target-domain calibration/threshold selection, does not prove causal veracity detection (models were trained on source-labeled formal news), and on a two-route confounded test set (`with_factcheck_link` 53.2% not credible vs. `without_factcheck_link` 1.1% not credible) overall ranking can partly reflect collection-route or style cues rather than claim truth.

## Overall Taglish Threshold-Free Metrics

| Model | ROC AUC [95% CI] | PR AUC [95% CI] | Prec@10 (TP/10) | Prec@20 (TP/20) |
|---|---|---|---|---|
| RoBERTa-Tagalog | 0.6466 [0.5363, 0.7478] | 0.3611 [0.2422, 0.5356] | 0.50 (5/10) | 0.50 (10/20) |
| mBERT | 0.6780 [0.5599, 0.7872] | 0.4179 [0.2874, 0.5904] | 0.40 (4/10) | 0.50 (10/20) |
| XLM-RoBERTa | 0.6329 [0.5196, 0.7399] | 0.3245 [0.2193, 0.4924] | 0.40 (4/10) | 0.30 (6/20) |
| TF-IDF baseline | 0.5015 [0.3845, 0.6206] | 0.2633 [0.1719, 0.4103] | 0.30 (3/10) | 0.30 (6/20) |

## Paired ROC AUC Differences (2,000 Bootstrap Resamples)

| Comparison | Diff | 95% CI | Excludes 0? |
|---|---:|---|---|
| roberta-tagalog minus mbert | -0.0314 | [-0.1436, +0.0725] | `False` |
| roberta-tagalog minus xlmr | +0.0137 | [-0.0744, +0.0992] | `False` |
| roberta-tagalog minus baseline-tfidf | +0.1451 | [+0.0068, +0.2781] | `True` |
| mbert minus xlmr | +0.0451 | [-0.0647, +0.1536] | `False` |
| mbert minus baseline-tfidf | +0.1765 | [+0.0359, +0.3252] | `True` |
| xlmr minus baseline-tfidf | +0.1314 | [-0.0096, +0.2722] | `False` |

## Within-Route Subset Check (Guard: >= 30 in Smaller Class)

- `with_factcheck_link` (n=62: 33 not credible, 29 credible): **not enough data** (smaller class has 29 posts (< 30 required)).
- `without_factcheck_link` (n=90: 1 not credible, 89 credible): **not enough data** (smaller class has 1 posts (< 30 required)).
