---
license: cc-by-nc-4.0
base_model: jcblaise/roberta-tagalog-base
language: [tl, en]
pipeline_tag: text-classification
tags: [misinformation-detection, filipino, taglish, credibility-classification]
---
# TsekTxt (Revision v2) - roberta-tagalog credibility classifier

Binary classifier for Filipino/English news-style text fine-tuned from `jcblaise/roberta-tagalog-base` on the audited,
deduplicated v2 primary corpus (`n = 25339`, corrected Cruz labels, grouped 70/15/15 splits, cleaner `v2.0.0-rev2026-12-07`).

**Label mapping:** `0 = not_credible`, `1 = credible`.
**Fitted validation temperature:** `T = 1.4613` (post-hoc scaling on `val.csv`; Hub checkpoint emits raw logits).

## Hyperparameters
lr `2e-05`, batch `16`, max `5` epochs (early stopping patience `2` on validation loss), max length `256`, weight decay `0.01`, warmup `0.1`, class-weighted CE `True`, seed `42`.

## Internal test results (n=3798; positive class = not_credible)
| Accuracy | P(not_cred) | R(not_cred) | F1(not_cred) | P(cred) | R(cred) | F1(cred) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9629 | 0.9425 | 0.9543 | 0.9483 | 0.9744 | 0.9676 | 0.9710 | 0.9597 | 0.9629 |
