> **LABEL PROVENANCE:** Labels are AI-generated from opened evidence URLs and exact quotes.
> **RUN STAMPS:** STANDARD

# Predictor Scorecard (Frozen Categories 2026-12-01)

## Reading Rules & Caveats
- Taglish and internal results measure what drives the frozen MODELS' verdicts (via category removal vs non-category word control), not what is factually true.
- Line C predicts the source-based label on formal news (training split); labels follow the source website/outlet, not claim truth.
- All transformer models were fine-tuned with a single seed (42); rankings reflect association and model sensitivity, not cause.

## Merged Predictor Scorecard

Ranking for Taglish (Corpus A) and Internal test (Corpus B) is by paired excess mean absolute change in `P(not credible)` (category removal minus 5-repeat non-category word control); only categories with `n >= 30` are ranked. Training-corpus rank **predicts the source-based label on formal news** via 5-fold CV L2 logistic regression grouped permutation importance.

| Category | Taglish: RoBERTa-Tagalog | Taglish: mBERT | Taglish: XLM-RoBERTa | Taglish consensus | Internal consensus | Training-corpus rank (formal news) | Human-label ranking |
|---|---|---|---|---|---|---|---|
| `emphasis` | #1 (+0.0689) | #1 (+0.0354) | #5 (+0.0015) | 1 | [pending] | #7 (dAUC=+0.0094) | [not measured] |
| `links_tags` | #2 (+0.0504) | #2 (+0.0173) | #2 (+0.0145) | 2 | [pending] | #5 (dAUC=+0.0172) | [not measured] |
| `candidate_names` | #3 (+0.0126) | #3 (+0.0030) | #1 (+0.0221) | 3 | [pending] | #4 (dAUC=+0.0307) | #7 (mentions_politician) |
| `numbers_dates` | #6 (+0.0011) | #4 (-0.0007) | #4 (+0.0046) | 4 | [pending] | #2 (dAUC=+0.0678) | [not measured] |
| `election_terms` | #4 (+0.0058) | #5 (-0.0010) | #6 (-0.0008) | 5 | [pending] | #10 (dAUC=+0.0001) | [not measured] |
| `english_function` | #7 (-0.0054) | #7 (-0.0030) | #3 (+0.0141) | 7 | [pending] | #8 (dAUC=+0.0075) | [not measured] |
| `tagalog_function` | #5 (+0.0055) | #8 (-0.0048) | #7 (-0.0052) | 7 | [pending] | #1 (dAUC=+0.0884) | [not measured] |
| `news_outlets` | #8 (-0.0142) | #6 (-0.0027) | #8 (-0.0097) | 8 | [pending] | #6 (dAUC=+0.0108) | [not measured] |
| `accusation_verdict` | unranked (n=28, -0.0128) | unranked (n=28, +0.0004) | unranked (n=28, -0.0008) | unranked (n=28) | [pending] | #9 (dAUC=+0.0029) | [not measured] |
| `hearsay_attribution` | unranked (n=26, +0.0384) | unranked (n=26, +0.0062) | unranked (n=26, +0.0577) | unranked (n=26) | [pending] | #3 (dAUC=+0.0429) | #4 (has_hearsay) |

## Corpus A: Taglish Election Posts (What Drives the Models' Verdicts)
- Posts evaluated: `448`; editorial/translation passages deleted first: `31` across `28` posts.
- Runtime: `1759.7s` (aggregates only; no per-post predictions stored).
- Cross-model agreement on `n >= 30` categories (k=8): Kendall's W = `0.714` (chi2=15.00, p=0.0360).
  - Spearman `roberta-tagalog_vs_mbert`: rho = `0.786` (p = `0.0208`)
  - Spearman `roberta-tagalog_vs_xlmr`: rho = `0.429` (p = `0.2894`)
  - Spearman `mbert_vs_xlmr`: rho = `0.500` (p = `0.2070`)

| Category | n | Share | Model | Excess Abs [95% CI] | Excess Signed (+ = toward NC) | Excess Flip | Share x Excess |
|---|---:|---:|---|---:|---:|---:|---:|
| `emphasis` | 198 | 0.442 | RoBERTa-Tagalog | +0.0689 [+0.0386, +0.1069] | -0.0830 | +0.0818 | +0.0304 |
| `emphasis` | 198 | 0.442 | mBERT | +0.0354 [+0.0172, +0.0589] | -0.0090 | +0.0444 | +0.0156 |
| `emphasis` | 198 | 0.442 | XLM-RoBERTa | +0.0015 [-0.0106, +0.0167] | -0.0233 | +0.0010 | +0.0006 |
| `links_tags` | 194 | 0.433 | RoBERTa-Tagalog | +0.0504 [+0.0263, +0.0749] | -0.0558 | +0.0598 | +0.0218 |
| `links_tags` | 194 | 0.433 | mBERT | +0.0173 [+0.0087, +0.0280] | -0.0049 | +0.0144 | +0.0075 |
| `links_tags` | 194 | 0.433 | XLM-RoBERTa | +0.0145 [+0.0031, +0.0302] | -0.0233 | +0.0093 | +0.0063 |
| `candidate_names` | 184 | 0.411 | RoBERTa-Tagalog | +0.0126 [-0.0030, +0.0303] | -0.0130 | +0.0141 | +0.0052 |
| `candidate_names` | 184 | 0.411 | mBERT | +0.0030 [-0.0026, +0.0099] | +0.0018 | +0.0011 | +0.0012 |
| `candidate_names` | 184 | 0.411 | XLM-RoBERTa | +0.0221 [+0.0052, +0.0457] | -0.0356 | +0.0163 | +0.0091 |
| `numbers_dates` | 144 | 0.321 | RoBERTa-Tagalog | +0.0011 [-0.0125, +0.0147] | -0.0088 | +0.0042 | +0.0003 |
| `numbers_dates` | 144 | 0.321 | mBERT | -0.0007 [-0.0047, +0.0040] | +0.0008 | +0.0000 | -0.0002 |
| `numbers_dates` | 144 | 0.321 | XLM-RoBERTa | +0.0046 [-0.0019, +0.0152] | +0.0053 | +0.0097 | +0.0015 |
| `election_terms` | 272 | 0.607 | RoBERTa-Tagalog | +0.0058 [-0.0034, +0.0155] | -0.0231 | +0.0029 | +0.0035 |
| `election_terms` | 272 | 0.607 | mBERT | -0.0010 [-0.0043, +0.0020] | -0.0023 | +0.0051 | -0.0006 |
| `election_terms` | 272 | 0.607 | XLM-RoBERTa | -0.0008 [-0.0089, +0.0092] | -0.0014 | -0.0074 | -0.0005 |
| `english_function` | 305 | 0.681 | RoBERTa-Tagalog | -0.0054 [-0.0119, +0.0005] | +0.0056 | -0.0026 | -0.0037 |
| `english_function` | 305 | 0.681 | mBERT | -0.0030 [-0.0063, +0.0002] | +0.0072 | -0.0033 | -0.0020 |
| `english_function` | 305 | 0.681 | XLM-RoBERTa | +0.0141 [+0.0040, +0.0249] | +0.0212 | +0.0144 | +0.0096 |
| `tagalog_function` | 438 | 0.978 | RoBERTa-Tagalog | +0.0055 [-0.0097, +0.0218] | -0.0361 | +0.0119 | +0.0054 |
| `tagalog_function` | 438 | 0.978 | mBERT | -0.0048 [-0.0087, -0.0012] | +0.0025 | -0.0023 | -0.0047 |
| `tagalog_function` | 438 | 0.978 | XLM-RoBERTa | -0.0052 [-0.0139, +0.0017] | -0.0029 | -0.0059 | -0.0051 |
| `news_outlets` | 41 | 0.092 | RoBERTa-Tagalog | -0.0142 [-0.0466, +0.0130] | -0.0281 | +0.0146 | -0.0013 |
| `news_outlets` | 41 | 0.092 | mBERT | -0.0027 [-0.0138, +0.0065] | +0.0014 | +0.0000 | -0.0002 |
| `news_outlets` | 41 | 0.092 | XLM-RoBERTa | -0.0097 [-0.0225, -0.0006] | +0.0043 | -0.0098 | -0.0009 |
| `accusation_verdict` | 28 | 0.062 | RoBERTa-Tagalog | -0.0128 [-0.0317, +0.0001] | +0.0016 | -0.0286 | -0.0008 |
| `accusation_verdict` | 28 | 0.062 | mBERT | +0.0004 [-0.0031, +0.0043] | -0.0040 | +0.0000 | +0.0000 |
| `accusation_verdict` | 28 | 0.062 | XLM-RoBERTa | -0.0008 [-0.0021, +0.0001] | -0.0012 | +0.0000 | -0.0001 |
| `hearsay_attribution` | 26 | 0.058 | RoBERTa-Tagalog | +0.0384 [+0.0035, +0.0799] | -0.0445 | +0.0000 | +0.0022 |
| `hearsay_attribution` | 26 | 0.058 | mBERT | +0.0062 [-0.0047, +0.0238] | -0.0058 | +0.0077 | +0.0004 |
| `hearsay_attribution` | 26 | 0.058 | XLM-RoBERTa | +0.0577 [-0.0118, +0.1539] | -0.0766 | +0.0692 | +0.0033 |

## Line C: Training-Corpus Association (Predicts the Source-Based Label on Formal News)
- Training rows: `17746`; 5-fold CV ROC-AUC = `0.7737` (SD `0.0113`, OOF AUC `0.7737`); runtime `44.8s`.
- Labels in training follow the source; association, not cause.

## Mapping to Human-Label Ranking (`results/predictors/ranking.json`)

| Scorecard Category | T03 Feature | Mapped? | Note |
|---|---|---|---|
| `candidate_names` | `mentions_politician` | Yes | Same construct (2022 candidates); T07 uses T02 capitalised/all-caps aliases, T03 uses build_features.POLITICIANS. |
| `election_terms` | — | No | Not a separate feature in T03. |
| `news_outlets` | — | No | Not a separate feature in T03. |
| `hearsay_attribution` | `has_hearsay` | Yes | Same construct (hearsay attribution); T07 adds 'sabi' and 'according' to HEARSAY_TERMS. |
| `accusation_verdict` | — | No | Not a separate feature in T03. |
| `numbers_dates` | — | No | Not a separate feature in T03. |
| `emphasis` | — | No | Not mapped 1-to-1: T03 splits caps_word_ratio, has_exclaim, and has_question (no emoji). |
| `links_tags` | — | No | Not mapped 1-to-1: T03 has_url excludes #hashtags and @mentions. |
| `english_function` | — | No | Not mapped 1-to-1: T03 uses combined tl_ratio = TL / (TL + EN). |
| `tagalog_function` | — | No | Not mapped 1-to-1: T03 uses combined tl_ratio = TL / (TL + EN). |
