# T01: fixed feature table for the collected Taglish posts

- Allow: src/*; tests/*

## Why
To rank "top predictors" beyond words, we need one feature table per post, built and frozen before any human label is seen. This task builds it from the posts we already collected. No labels exist yet; that is expected.

## Decisions
1. New script `src/build_features.py` (argparse, pandas/numpy only).
   - Input `--csv`: default `E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv`. Read only. This folder is git-ignored, so it is not in your copy.
   - Output `--out`: default `data/external/features.csv`.
   - When you run it, write to `.tmp/features.csv` and `.tmp/features_report.json` in your own folder, never into `E:\repos\tsektxt-model-training\data\`.
2. One row per input row. Keep `post_id`, `platform` and `final_label` (passed through unchanged, may be empty).
3. Engagement, from `reactions_count`, `shares_reposts_count` and `comments_count`:
   - Parse to integers: "12K" = 12000, "1.1K" = 1100, "2M" = 2000000, "1,234" = 1234; blank or unparseable becomes NaN.
   - Add a `<name>_missing` 0/1 column, `<name>_log1p`, and `<name>_bin`.
   - Bins are FIXED: `0`, `1-9`, `10-99`, `100-999`, `1000+`, `missing`. Never use data-driven bins.
4. Source: `source_type` as a category (blank becomes `unknown`); `platform` as a category.
5. Links: `has_url` = 1 if the text contains `http` or `www.`; `n_urls` = count.
6. Content, computed on `text`:
   - `n_words` (whitespace split);
   - `length_bin` with fixed bins `under_20`, `20_39`, `40_99`, `100_plus`;
   - `n_exclaim`, `n_question`;
   - `caps_word_ratio` (words of 3+ letters that are all caps, divided by the word count);
   - `n_emoji`;
   - `has_hearsay` (any of: daw, raw, umano, diumano, "sabi nila", "ayon sa", "balita ko"; whole-word, case-insensitive);
   - `mentions_politician` plus one 0/1 column per name group in a constant `POLITICIANS`:
     - marcos: marcos, bbm, bongbong
     - robredo: robredo, leni
     - duterte: duterte, sara, digong, rodrigo
     - pacquiao: pacquiao, manny
     - moreno: moreno, isko
     - lacson: lacson, ping
     - sotto: sotto, tito
     - pangilinan: pangilinan, kiko
   - `tl_ratio` = Tagalog function words / (Tagalog + English function words), from two fixed lists in constants (at least 25 words each, e.g. ang, ng, sa, mga, na, si, ay, hindi, po / the, and, is, of, to, in, that, not), NaN when both are 0.
7. Time: `days_before_election` = 2022-05-09 minus `post_date` (NaN if unparseable).
8. **Leakage guard:** these columns must NEVER appear as features in the output: `factcheck_verdict_hint`, `factcheck_link`, `factcheck_rating`, `all_factcheck_urls`, `label_source`, `credible_hint`, `ai_prelabel_hint`, `annotator_1_label`, `annotator_2_label`, `annotator_notes`, `screen`, `screen_reasons`, `claim_summary`. Put the list in a constant `NEVER_FEATURES` and assert on it.
9. Report JSON: rows in and out; for each feature, the filled count and the share missing, also split by platform; the value counts of every `_bin` and category column; and the input path. No other statistics.
10. Tests `tests/test_build_features.py` (pytest) on a tiny in-memory frame. Cover: count parsing (12K, 1.1K, 2M, 1,234, blank, "abc"), the fixed bins, link detection, hearsay whole-word matching ("dawn" is not "daw"), politician groups, and that no `NEVER_FEATURES` column is in the output.

## Must not
- Write to or change anything in `E:\repos\tsektxt-model-training\data\`, or change any existing `src/` or `tests/` file.
- Use label, fact-check or hint columns as features; fit any model; look at or compute anything by label.
- Add dependencies.

## Acceptance
1. `python -m pytest tests/test_build_features.py -q` passes.
2. Running the script on the real CSV gives 825 rows, and the report's filled counts are reactions 511, shares 490, comments 434 (if not, explain why).
3. No `NEVER_FEATURES` column is in `.tmp/features.csv`.
4. The report lists the commands you ran and their real output.
