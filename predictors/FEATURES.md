# Predictor Feature Rules

**Initial candidate list:** 2026-12-01
**Current target:** `y = 1` when the provisional test label is **not credible** (`label == 0`), `y = 0` when **credible** (`label == 1`). Current labels are AI-generated from opened evidence URLs and exact quotes, not human ground truth.

Content and source features are computed from `src/build_features.py`. The original feature list was written before label review, but the current ranking is post-hoc and uses provisional AI labels. Do not describe it as a pre-registered human-label analysis.

## Content block (`content`, 8 features)

| Feature | Type | Definition |
|---|---|---|
| `log_words` | numeric | `ln(1 + n_words)`, where `n_words` is the whitespace-delimited word count (`np.log1p(n_words)`). |
| `has_exclaim` | binary (0/1) | `1` if `n_exclaim > 0` (text contains at least one `!`), else `0`. |
| `has_question` | binary (0/1) | `1` if `n_question > 0` (text contains at least one `?`), else `0`. |
| `caps_word_ratio` | numeric | Share of whitespace-delimited words having at least 3 alphabetic characters that are all uppercase (`0.0` if `n_words == 0`). |
| `has_hearsay` | binary (0/1) | `1` if text contains any whole-word hearsay marker (`daw`, `raw`, `umano`, `diumano`, `sabi nila`, `ayon sa`, `balita ko`), else `0`. |
| `mentions_politician` | binary (0/1) | `1` if text matches any whole-word alias in `POLITICIANS` (`marcos`, `robredo`, `duterte`, `pacquiao`, `moreno`, `lacson`, `sotto`, `pangilinan`), else `0`. |
| `tl_ratio` | numeric | Ratio of Tagalog function words to `(Tagalog + English)` function words from fixed lists (`TL_FUNCTION_WORDS`, `EN_FUNCTION_WORDS`); `NaN` if total is `0`, imputed with the training-fold median inside CV. |
| `has_url` | binary (0/1) | `1` if text contains at least one `http(s)://` or `www.` URL (`n_urls > 0`), else `0`. |

## Engagement fields (descriptive only; never model inputs)

| Field | Type | Definition |
|---|---|---|
| `reactions_log1p` | numeric | `ln(1 + reactions)`, where `reactions` is parsed from `reactions_count`; `NaN` if missing/unparseable. |
| `shares_log1p` | numeric | `ln(1 + shares)`, where `shares` is parsed from `shares_reposts_count`; `NaN` if missing/unparseable. |
| `comments_log1p` | numeric | `ln(1 + comments)`, where `comments` is parsed from `comments_count`; `NaN` if missing/unparseable. |

**Owner decision, 2026-12-04:** reactions, shares/reposts, and comments may be summarized descriptively only. They must never create or change labels and must not enter predictor models, feature selection, route prediction, or classifier inputs. The historical M2/M2b analyses in `results/taglish_final2/predictors/ranking.json` predate this decision and are superseded; exclude their scores and conclusions from the paper, app, and defense. The current ranking script rejects engagement features in model specifications and reports their missingness descriptively only.

## Source block (`source`, 2 features)

| Feature | Type | Definition |
|---|---|---|
| `platform` | categorical | Cleaned platform string (`facebook`, `x`, etc.); blank/missing becomes `unknown`; levels with fewer than 5 rows in the training fold are collapsed to `other`. |
| `source_type` | categorical | Cleaned source type string (`news_outlet`, `politician_or_official`, `individual`, etc.); blank/missing becomes `unknown`; levels with fewer than 5 rows in the training fold are collapsed to `other`. |

## Optional model score block (`model_score`, 1 feature per model)

| Feature | Type | Definition |
|---|---|---|
| `P(not credible)` | numeric | For each `--model-pred name=path` input, `1 - prob_credible` (or `prob_not_credible` if explicitly provided), joined by `post_id` or `id`. Named `model_score_<name>` in code. |

## Never features (strictly excluded from every model)

- Everything in `src/build_features.py` `NEVER_FEATURES`: `factcheck_verdict_hint`, `factcheck_link`, `factcheck_rating`, `all_factcheck_urls`, `label_source`, `credible_hint`, `ai_prelabel_hint`, `annotator_1_label`, `annotator_2_label`, `annotator_notes`, `screen`, `screen_reasons`, `claim_summary`.
- The fact-check link or its presence (`factcheck_link`, `all_factcheck_urls`, `has_factcheck_link`, `route_has_factcheck_link`), used **only** as the target/stratifier in the collection-route check and never as a predictor.
- `collector`
- `post_id`
- `final_label`, `label`, `id`, `url`, `text`

## Amendment, 2026-12-04
- The engagement model proposal and historical M2/M2b runs are withdrawn by the owner. Engagement values remain available only for descriptive summaries.
- **Text origin** (post text copied from the post or quoted from a fact-check report) is never a feature. Because it separates the
  labels in batch 1 (`results/loopholes/sensitivity.json`), also report M1 without has_url, and M1 within each text origin when the
  guard allows. These are marked post-hoc.
