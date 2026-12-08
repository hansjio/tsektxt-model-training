---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [tl, en]
pipeline_tag: text-classification
tags: [misinformation-detection, filipino, taglish, credibility-classification]
---
# TsekTxt (Revision v2) - xlmr credibility classifier

Binary classifier for Filipino/English news-style text fine-tuned from `xlm-roberta-base` on the audited,
deduplicated v2 primary corpus (`n = 25339`, corrected Cruz labels, grouped 70/15/15 splits, cleaner `v2.0.0-rev2026-12-07`).

**Label mapping:** `0 = not_credible`, `1 = credible`.
**Fitted validation temperature:** `T = 1.5721` (post-hoc scaling on `val.csv`; Hub checkpoint emits raw logits).

## Hyperparameters
lr `2e-05`, batch `16`, max `5` epochs (early stopping patience `2` on validation loss), max length `128`, weight decay `0.01`, warmup `0.1`, class-weighted CE `True`, seed `42`.

## Internal test results (n=3798; positive class = not_credible)
| Accuracy | P(not_cred) | R(not_cred) | F1(not_cred) | P(cred) | R(cred) | F1(cred) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9418 | 0.9270 | 0.9086 | 0.9177 | 0.9498 | 0.9603 | 0.9550 | 0.9363 | 0.9417 |
