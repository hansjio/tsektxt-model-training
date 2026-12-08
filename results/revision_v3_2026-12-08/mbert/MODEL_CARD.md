---
license: cc-by-nc-4.0
base_model: bert-base-multilingual-cased
language: [tl, en]
pipeline_tag: text-classification
tags: [misinformation-detection, filipino, taglish, credibility-classification, revision-v3]
---
# TsekTxt (Revision v3) - mbert credibility classifier

Fine-tuned from `bert-base-multilingual-cased` on the audited v2 primary corpus (`n = 25339`, cleaner `v2.0.0-rev2026-12-07`)
with Revision v3 interventions strictly on `train.csv`:
- Counterfactual negation pairs + margin loss (`neg_loss_weight=0.5`, `neg_margin=3.0`)
- Political-entity-swap logit-invariance loss (`entity_loss_weight=1.0`)
- Short-window boilerplate-free cropping (`crop_prob=0.35`)
- Class-weight mode: `sqrt`

**Label mapping:** `0 = not_credible`, `1 = credible`.
**Fitted validation temperature:** `T = 1.3237` (fitted strictly on `val.csv`).

## Internal test results (n=3798; positive class = not_credible)
| Accuracy | P(not_cred) | R(not_cred) | F1(not_cred) | P(cred) | R(cred) | F1(cred) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9434 | 0.9137 | 0.9292 | 0.9214 | 0.9603 | 0.9513 | 0.9558 | 0.9386 | 0.9435 |
