# T22: Build the second labelling batch from newly collected posts (code, tested on fake and current data)

- Allow: labeling/*; .tmp/batch2_test/*

## Why
T19 and T20 are collecting about 500 more real posts (files appear later in their work folders). When they finish, the lead needs ONE command that merges, dedupes, screens and orders them into a second batch for AI labelling, with the same rules as batch 1. Write and test it now. URGENT.

## Decisions
1. New file `labeling/make_batch2.py` (standard library plus what the repo already uses; Python `E:\repos\tsektxt-app\.venv\Scripts\python.exe`). Arguments: `--new` (one or more CSVs in the T19/T20 schema: post_id, text, platform, url, collection date, reactions_count, shares_reposts_count, comments_count, collector, source_type, source_account, language_guess, has_checkable_claim, search_query, text_origin, stratum, factcheck_url), `--existing-dir` (default `E:\repos\tsektxt-model-training\data\external`, read only), `--batch1` (default `data\external\labeling\batch.csv`), `--first-order` (default 449), `--out-dir`, `--seed` (default 42).
2. Dedupe each new row against (a) every CSV in `--existing-dir` and `batch1`, (b) the other new rows: by normalised URL (x.com and twitter.com equal; drop query strings, trailing slash, mobile prefixes) and by normalised text (lowercase, no URLs, no punctuation); also drop near-duplicates (word-set Jaccard of 0.9 or more). Keep the first occurrence; write every drop with its reason to `candidate_status.csv`.
3. Screening: reuse `src/screen_candidates.py` and `src/merge_candidates.py` logic and constants (import them or copy the exact rule values; do not change them). Posts written by fact-checkers (the same account list the repo uses) are dropped. Language: use the repo's language identifier (see `src/language_id_train.py` or the Lingua usage in `src`); a post is `english` when English is the clear winner and it has no Tagalog function words; keep both the score and the decision in `candidate_status.csv`.
4. Eligibility, exactly as batch 1: screen not drop, language not english, at least 10 whitespace words, URL starts with http.
5. Order: stratified priority as `labeling/make_batch.py` does it (alternate fact-check-link and no-link posts, seeded shuffle inside each stratum); `order` starts at `--first-order`; `core` is `1` for every row; columns exactly the BATCH_COLUMNS whitelist of `make_batch.py` (no label or hint column). `factcheck_link` is the `factcheck_url` value.
6. Fact-checker passages: if the text contains a block that looks copied from a fact-check article (for example a translation in brackets, or a "Fact check" or "Rating" line), do not edit the text; list the post in `text_review.csv` (order, short reason) for the lead.
7. Outputs in `--out-dir`: `batch2.csv`, `batch2_report.json` (counts for each stage and drop reason, by stratum, platform, source_type), `candidate_status.csv`, `text_review.csv`. If `labeling/build_tool.py` can build `labeler.html` for batch2 without changes to existing files, also build `labeler_batch2.html` and say so; if it cannot, report why.
8. Test with unit tests on tiny fake data, then run on `.tmp/batch2_test`: use rows from `E:\repos\tsektxt-model-training\data\external\supplementary_collected_task05.csv` as the fake "new" input together with a copy of some already-known rows to prove the dedupe works (expect those to be dropped as duplicates). Do not open any label file.
9. Commit only `labeling/` additions. Do not edit existing files.

## Must not
- Edit existing scripts, write into `data\`, include labels or hints in batch2.csv, commit post text.

## Acceptance
1. Tests pass. 2. The test run drops the planted duplicates and reports every drop reason. 3. `batch2.csv` has exactly the whitelist columns and orders from 449 without gaps.
