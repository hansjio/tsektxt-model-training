# TsekTxt Revision v3 vs. Revision v2 Comparison

## 1. Classification Performance (Internal n=3,798 & Taglish-245)

| Variant | Model | Int Acc | Int Macro-F1 | Tag245 Acc | Tag245 Macro-F1 | R(not_cred) | R(cred) | Neg Flips | Max Name Spread |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 | roberta-tagalog | 0.9352 | 0.9298 | 0.7020 | 0.5448 | 0.9029 | 0.2000 | 0/3 | 0.9082 |
| v3 | roberta-tagalog | 0.9415 | 0.9367 | 0.7102 | 0.4411 | 0.9829 | 0.0286 | 2/3 | 0.9545 |
| v2 | mbert | 0.9331 | 0.9275 | 0.6286 | 0.5543 | 0.7257 | 0.3857 | 0/3 | 0.9666 |
| v3 | mbert | 0.9434 | 0.9386 | 0.6694 | 0.4625 | 0.9029 | 0.0857 | 2/3 | 0.8681 |
| v2 | xlmr | 0.9418 | 0.9363 | 0.5347 | 0.5118 | 0.5257 | 0.5571 | 0/3 | 0.0034 |
| v3 | xlmr | 0.9431 | 0.9375 | 0.6531 | 0.4985 | 0.8457 | 0.1714 | 3/3 | 0.0605 |

## 2. Revision v3 Ablations

| Ablation | Model | Int Acc | Int Macro-F1 | Tag245 Acc | Tag245 Macro-F1 | R(cred) | Neg Flips | Max Name Spread |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ablation_v3_neg_only | roberta-tagalog | 0.9452 | 0.9404 | 0.7102 | 0.4643 | 0.0571 | 2/3 | 0.9782 |
| ablation_v3_neg_only | mbert | 0.9439 | 0.9388 | 0.6122 | 0.5384 | 0.3714 | 2/3 | 0.9925 |
| ablation_v3_neg_only | xlmr | 0.9234 | 0.9138 | 0.5837 | 0.5406 | 0.4857 | 3/3 | 0.0272 |
