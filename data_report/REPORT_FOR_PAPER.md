# Data-Handling Account, Descriptive Statistics, and Available Findings

**Conventions:** `1 = credible`, `0 = not credible` (positive class). Single seed (`42`), one run per model. Internal labels follow the publishing source, so internal scores do not prove misinformation detection. RoBERTa-Tagalog and XLM-R are tied. Every number traces to `data_report/out/*.json` or `results/*.json`.

## (a) Data and Handling, Step by Step

### 1. Primary Corpus Funnel (`data_report/out/training_funnel.json`, `results/cleaning_report.json`)
`combined_dataset_clean.csv` combines the two news datasets named in `THESIS_INPUTS.md` sec. 2 — Fake News Filipino Dataset (Cruz, Tan & Cheng, 2020; `UNVERIFIED`) and Philippine Fake News Corpus (Fernandez, 2019; `UNVERIFIED`) — (`25,398` rows: `16,309` credible [1], `9,089` not credible [0]).
1. **Text repair (`src/clean_data.py`):** `ftfy`, HTML unescape, and URL/tag/zero-width removal modified `21,088` rows to fix mojibake and strip non-linguistic markup (`2` mojibake rows remain).
2. **Filtering and deduplication:** Dropped `2` rows `<10` words (insufficient text), `6` conflicting-label duplicates, and `38` exact/near duplicates on the first 200 normalised characters (`46` dropped total). `data/processed/cleaning_report.json` and `results/cleaning_report.json` match (`reports_match: true`), leaving `25,352` rows (`16,283` credible [64.23%], `9,069` not credible [35.77%]).
3. **Stratified split (seed 42, `src/make_splits.py`):** 70/15/15 split preserves class balance; exact and near duplicates were removed before splitting. Source-style cues remain (finding 2).
- *Discrepancy:* Earlier thesis text cited `25,664` (`25,668`) raw rows (`THESIS_INPUTS.md` sec. 16), reflecting a `266`-row pre-cleaning gap before `clean_data.py` with no saved JSON.

| Stage (`data_report/out/training_funnel.json`) | Total n | Credible (1) | Not credible (0) | NC share |
|---|---:|---:|---:|---:|
| Raw combined CSV | 25,398 | 16,309 | 9,089 | 35.79% |
| Drops (<10w / conflict dup / dup) | -46 (2/6/38) | -26 | -20 | — |
| Final cleaned corpus | 25,352 | 16,283 | 9,069 | 35.77% |
| Train / Val / Test (70/15/15) | 17,746 / 3,803 / 3,803 | 11,398 / 2,443 / 2,442 | 6,348 / 1,360 / 1,361 | 35.77% / 35.76% / 35.79% |

### 2. Taglish Candidate Funnel (`data_report/out/candidate_funnel.json`, `results/candidate_screening_summary.json`, `batch_report.json`)
To test the models on social-media posts unlike the training news, election-window (2022-02-08 to 2022-05-09) posts were merged into `merged_for_annotation.csv` (`895` unique posts after `224` duplicate merges and `134` pre-merge rejects).
1. **Text check:** `834` have post text (`61` dropped for missing text).
2. **Screening (`src/screen_candidates.py`, `MIN_WORDS=5`):** Marks `177` `drop` (multi-tag: `70` duplicate, `66` post by fact-checker, `61` no text, `27` `<5` words, `9` outside window), leaving `718` usable (`614` ready, `104` check).
3. **Annotation tab (`annotation_tab_import.csv`):** Omits `61` no-text and `9` outside-window rows (`825` in tab) and merges `language_check.csv` (`4` off-topic AI/spam drops, `2` ready->check), giving `107` dropped in tab and `718` usable (`612` ready, `106` check).
4. **T05 Eligibility (`batch_report.json`):** Excludes `screen=drop` (`107`), `language_check=english` (`255` sequential / `264` total), `<10` words (`15` sequential / `71` total), and non-http URLs (`0`), leaving **`448` eligible** (`392` ready, `56` check; `98` with fact-check link, `350` without).
5. **Core batch:** Alternates link/no-link strata (seed 42) into **`220` core posts** (`98` link, `122` no-link) plus `228` spares. Labeled and final test counts remain `[pending]`.
- *File disagreements:* `results/candidate_screening_summary.json` and `candidate_screening.csv` report `718` usable (`614` ready, `104` check, `177` drop); `annotation_tab_import.csv` has `718` (`612` ready, `106` check); `results/length_distribution.json` holds a stale `715` count (of `834` with text); `THESIS_INPUTS.md` sec. 14 recorded `701` (`194` drop) under a temporary 10-word screening rule. Link counts also vary by stage: `374` in `merged_for_annotation.report.json`, `313` in `834` with text, `304` in `annotation_tab_import.csv`, `199` in `candidate_screening_summary.json`, and `98` in `448` eligible.

| Stage (`data_report/out/candidate_funnel.json`) | n | Detail / Exclusions |
|---|---:|---|
| Merged candidates | 895 | 224 duplicates merged, 134 rejects |
| With post text | 834 | -61 missing text |
| Usable in tab (`screen != drop`) | 718 | -9 outside window, -107 tab drop (612 ready, 106 check) |
| Eligible (T05: not EN, >=10w, http) | 448 | Sequential drops: 107 screen_drop, 255 english, 15 <10w |
| Core batch | 220 | 98 with link, 122 without (+228 spares) |
| Labeled & final test set | [pending] | Awaits two human annotators + tiebreak |

### 3. Collected Posts and Collection Routes (`data_report/out/collected_posts_description.json`, `collection_routes.json`)
Parsed via `src/build_features.py`:
- **Platform & source type:** All with text (`n=834`): `605` X, `229` Facebook (`295` unknown, `220` news outlet, `128` ordinary user, `100` influencer, `76` politician, `15` page/group). Eligible (`n=448`): `389` X, `59` Facebook (`126` ordinary, `109` news, `96` unknown, `59` politician, `43` influencer, `15` page/group).
- **Dates:** `823/834` (`447/448` eligible) fall in Feb 8 – May 9, 2022 (`6` outside window, `5` missing in `834`; `1` missing in `448`), peaking in pre-election week `2022-05-02/05-08` (`108` all, `65` eligible) and Election Week `2022-05-09/05-15` (`84` all, `54` eligible).
- **Length & language:** Median `32` words (IQR `21–41`; bins `178/402/231/23` for `<20/20-39/40-99/100+`) in `834`; median `34` (IQR `25–41`; `59/251/136/2`) in `448`. `tl_ratio` (filled `446/448`) has median `0.882` (IQR `0.729–1.000`) in eligible vs `0.707` (`806/834`) overall. In `448`: `language_hint` = `297` Filipino, `137` Taglish, `10` unknown, `4` English; `language_pattern` = `199` Tagalog, `193` Taglish, `47` blank, `5` English, `4` other.
- **Candidates, metadata & links:** `build_features` text mentions hit `363/834` (`196/448`), led by Robredo (`179`/`93`), Marcos (`162`/`85`), Pangilinan (`50`/`29`), Duterte (`40`/`20`). Metadata filled (`834`/`448`): `collector` `834`/`448`, `text_origin` `827`/`445`, `has_checkable_claim` `484`/`347`, `candidate_political_actor` `176`/`76`, `issue_category` `148`/`73`, `claim_type` `148`/`73`, `stratum` `84`/`69`, `institution mentioned` `43`/`17`. Text URLs appear in `100/834` (`49/448`); fact-check links in `313/834` (`98/448`).
- **Engagement (captured in 2026):** Counts were captured in 2026 and reflect surviving counts, not 2022 reach. Eligible (`n=448`) filled & median (IQR): reactions `369` (82.4%, `165`, `32–2,000`), shares `352` (78.6%, `47`, `9–552`), comments `304` (67.9%, `8.5`, `2–85`). By platform (`448`): X (`n=389`) medians `133` reactions (`90.0%` filled), `37.5` shares (`85.9%`), `6` comments (`73.8%`); Facebook (`n=59`) medians `6,400` (`32.2%`), `2,900` (`30.5%`), `643` (`28.8%`).

| Route (Eligible `n=448`, `collection_routes.json`) | n | X / FB | Source unknown | All 3 eng. missing | Median words (IQR) | <20 / 20-39 / 40-99 / 100+ |
|---|---:|---:|---:|---:|---:|---|
| With fact-check link | 98 | 39 / 59 | 96 (98.0%) | 72 (73.5%) | 34 (21–42.8) | 23 / 42 / 31 / 2 |
| Without fact-check link | 350 | 350 / 0 | 0 (0.0%) | 6 (1.7%) | 34 (26–40.0) | 36 / 209 / 105 / 0 |

## (b) Findings Available Now

1. **Internal results** — *Finding:* RoBERTa-Tagalog and XLM-R are tied and outperform mBERT and 128-word TF-IDF, while full-text TF-IDF scores highest. *Numbers:* Accuracy [95% CI]: RoBERTa-Tagalog `0.9450` `[0.9377, 0.9519]`, XLM-R `0.9427` `[0.9350, 0.9500]`, mBERT `0.9301` `[0.9219, 0.9379]`, TF-IDF-128w `0.9258` `[0.9172, 0.9345]`, TF-IDF-full `0.9508`; McNemar RoBERTa-Tagalog vs XLM-R `p=0.5499`, vs mBERT `p=0.00035`, mBERT vs TF-IDF `p=0.3865`. *Source:* `results/bootstrap_ci.json`, `results/comparison.md`, `results/*/metrics.json`, `results/baseline-tfidf/metrics_fulltext.json`. *Means:* A simple word-count baseline comes close to, and on full text exceeds, the transformers (which read at most 128 tokens). *Does NOT show:* Misinformation detection or Taglish generalisation (single seed; source labels).
2. **Leakage probe** — *Finding:* Short edge snippets predict source-based labels well above majority rate. *Numbers:* First 12 words `0.8188` (Macro F1 `0.7940`), last 12 `0.8307` (`0.8048`), full text `0.9479` (`0.9428`), vs majority `0.6421`. *Source:* `results/leakage_probe.json`. *Means:* Outlet style appears in the first 128 tokens. *Does NOT show:* Whether transformers rely solely on style or how they behave without source cues.
3. **Short-text drop** — *Finding:* Truncating internal articles flips credible texts to not credible; URLs have negligible impact. *Numbers:* Accuracy at 15 / 30 / 60 / full words: RoBERTa-Tagalog `0.6876 / 0.8328 / 0.9245 / 0.9450`, mBERT `0.7131 / 0.8257 / 0.9148 / 0.9301`, XLM-R `0.6976 / 0.8598 / 0.9277 / 0.9427`; credible-to-NC error at 15w is `45.4% / 40.9% / 43.9%` (NC recall `0.92–0.94`). Dummy URL flipped `4 / 32 / 12` of `3,803`; removing real URLs (`n=12`) flipped `0`. *Source:* `results/domain_shift.json`. *Means:* Short texts trigger a `not credible` bias. *Does NOT show:* True Taglish accuracy or register vs length.
4. **Confidence and calibration** — *Finding:* Raw softmax is overconfident on errors; validation temperature scaling lowers confidence without changing predictions. *Numbers:* Median error confidence (raw -> calibrated): RoBERTa-Tagalog `0.9730 -> 0.8607` (`T=1.9681`), mBERT `0.8816 -> 0.8138` (`T=1.3610`), XLM-R `0.9844 -> 0.9044` (`T=1.8441`); 15-bin ECE falls `0.0398 -> 0.0200`, `0.0265 -> 0.0191`, `0.0444 -> 0.0165`; predictions `100%` unchanged. *Source:* `results/confidence_check.json`, `results/calibration.json`, `results/calibration_report.json`. *Means:* Raw percentages are not calibrated probabilities. *Does NOT show:* Taglish calibration.
5. **Language mix** — *Finding:* Training data is mostly English news. *Numbers:* Lingua (`n=25,352`): `21,295` English (`84.00%`), `2,622` Tagalog (`10.34%`), `1,435` mixed (`5.66%`). *Source:* `results/language_id_train.json`. *Means:* Only `16.0%` of training articles are Tagalog/mixed. *Does NOT show:* Cross-lingual Taglish performance.
6. **Length gap** — *Finding:* Training news articles are ~8–10× longer than social posts, and NC news is shorter than credible news. *Numbers:* Cleaned medians `335` credible vs `179` NC (`271` overall, `p5=68`, `p95=942`, `n=25,352`); collected medians `32` (`n=834`) and `34` (`n=448`; only `2` at `100+` words). `results/length_distribution.json` reflects the earlier `715`-post snapshot. *Source:* `results/profile_train.json`, `results/length_distribution.json`, `data_report/out/collected_posts_description.json`. *Means:* Most collected posts are in the short range where internal accuracy dropped. *Does NOT show:* Whether length explains all domain shift.
7. **IG internal names** — *Finding:* IG attributes `not credible` to politician names, outlet tokens, and Tagalog function words, and `credible` to reporting words (`said`, `to`, `on`, `of`), with modest cross-model overlap. *Numbers:* Top-20 `toward_not_credible` Jaccard: `0.290` (`9` shared, RoBERTa-Tagalog|mBERT and mBERT|XLM-R), `0.250` (`8` shared, RoBERTa-Tagalog|XLM-R); `5` shared by all (`all`, `aquino`, `philippines`, `that`, `u.s`). Temperature scaling kept top-10 order identical in `20/20` posts per model. *Source:* `results/ig_internal/ig_top_tokens.json`, `results/ig_internal/ig_overlap.json`, `results/ig_temperature_check.json`. *Means:* Models track entities and style cues. *Does NOT show:* Causal name reliance or Taglish predictors.
8. **Name base rates** — *Finding:* Candidate names in the training split (`n=17,746`, corpus NC base rate `35.77%`, 95% Wilson CI `[35.07%, 36.48%]`) have skewed label base rates. *Numbers:* `pacquiao` `66.57%` (`n=335`, CI `[61.35%, 71.41%]`), `robredo` `54.17%` (`n=936`, `[50.96%, 57.34%]`), `marcos` `37.05%` (`n=1,247`, `[34.41%, 39.77%]`), `duterte` `32.44%` (`n=5,959`, `[31.26%, 33.64%]`), `moreno` `29.82%` (`n=57`, `[19.53%, 42.66%]`), `pangilinan` `26.15%` (`n=325`, `[21.67%, 31.19%]`), `sotto` `25.26%` (`n=285`, `[20.57%, 30.61%]`), `lacson` `11.83%` (`n=372`, `[8.93%, 15.51%]`). Any-candidate mention share: `39.56%` (`2,511/6,348`, CI `[38.36%, 40.76%]`) in NC vs `41.95%` (`4,781/11,398`, `[41.04%, 42.85%]`) in credible. *Source:* `data_report/out/name_base_rates.json`. *Means:* Name priors correlate with source labels in training. *Does NOT show:* Causal prediction flips under masking/swapping.

## (c) Findings Still Pending and What Each Needs

- **Inter-annotator kappa (>= 0.61) & `taglish_test.csv`:** Needs dual human labels on the `220`-post core batch (+ spares), tiebreaks, `src/annotation_kappa.py`, and `src/clean_annotations.py`.
- **Taglish evaluation, length bins, calibration, & IG:** Needs `taglish_test.csv` plus Colab `evaluate_external.py`, `baseline.py --external`, `length_bins.py`, `confidence_check.py`, and `interpret.py corpus`.
- **Causal name-swap audit & long-form Taglish (`100+`w):** Needs Colab execution of `name_audit/` and additional non-factchecker `100+`-word Taglish posts (`2` currently).

## (d) Presentation Order (One Line per Figure or Table)

1. `data_report/figures/fig_training_funnel` + Training Funnel Table — Summarises `25,398 -> 25,352` cleaning and 70/15/15 splits.
2. `results/figures/fig_l_language_mix` — Shows `84.0%` English dominance in training news.
3. `data_report/figures/fig_candidate_funnel` + Candidate Funnel Table — Traces `895` candidates to `448` eligible and `220` core posts.
4. `data_report/figures/fig_collected_timeline` — Shows 2022 campaign coverage peaking at Election Day (`2022-05-09`).
5. `data_report/figures/fig_collection_routes` + Collection-Route Table — Contrasts fact-checked vs organic-X routes and missing 2026 engagement.
6. `data_report/figures/fig_collected_engagement` — Shows surviving 2026 engagement medians by platform.
7. `results/figures/fig_f_length_distribution` — Highlights the news (`271`w) vs social-post (`32–34`w) length gap.
8. `results/figures/loss_curves` — Confirms early stopping at epochs 1–2 before mild overfitting.
9. `results/figures/fig_a_internal_metrics` & `fig_b_confusion_matrices` — Reports `93–95%` internal accuracy and the RoBERTa-Tagalog/XLM-R tie.
10. `results/figures/fig_c_leakage_probe` — Shows `12`-word edge fragments achieve `~82–83%` accuracy via outlet style.
11. `results/figures/fig_e_accuracy_vs_words_kept` — Demonstrates credible-news misclassification under short truncation.
12. `results/figures/fig_d_confidence_internal` & `fig_k_reliability` — Shows high error overconfidence and validation temperature scaling.
13. `results/figures/fig_i_ig_top_words` & `data_report/figures/fig_name_base_rates` — Links IG word attributions to training-split candidate base rates.
14. `[Pending]` `results/figures/fig_g_taglish_metrics`, `fig_h_taglish_by_length`, `fig_j_confidence_taglish` — Reserved for post-annotation Taglish results.
