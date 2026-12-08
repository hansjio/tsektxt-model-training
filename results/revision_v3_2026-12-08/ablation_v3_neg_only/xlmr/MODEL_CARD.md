---
license: cc-by-nc-4.0
base_model: xlm-roberta-base
language: [tl, en]
pipeline_tag: text-classification
tags: [misinformation-detection, filipino, taglish, credibility-classification, revision-v3]
---
# TsekTxt (Revision v3) - xlmr credibility classifier

Fine-tuned from `xlm-roberta-base` on the audited v2 primary corpus (`n = 25339`, cleaner `v2.0.0-rev2026-12-07`)
with Revision v3 interventions strictly on `train.csv`:
- Counterfactual negation pairs + margin loss (`neg_loss_weight=0.5`, `neg_margin=3.0`)
- Political-entity-swap logit-invariance loss (`entity_loss_weight=0.0`)
- Short-window boilerplate-free cropping (`crop_prob=0.0`)
- Class-weight mode: `balanced`

**Label mapping:** `0 = not_credible`, `1 = credible`.
**Fitted validation temperature:** `T = 1.0148` (fitted strictly on `val.csv`).

## Internal test results (n=3798; positive class = not_credible)
| Accuracy | P(not_cred) | R(not_cred) | F1(not_cred) | P(cred) | R(cred) | F1(cred) | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9234 | 0.9524 | 0.8267 | 0.8851 | 0.9103 | 0.9771 | 0.9425 | 0.9138 | 0.9220 |
