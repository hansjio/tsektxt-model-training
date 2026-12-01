# T25: Review pack (Excel and CSV) of all data and results for the researchers

- Allow: review_pack/*; .tmp/review_pack/*

## Why
The researchers must be able to verify, review and present everything: every labelled post with its evidence, every excluded post with the reason, every model prediction, and every results table, in files they can open in Excel. It will be rebuilt after the test set grows from 152 to 300 or more posts, so it must be ONE command with input paths as arguments. Owner request 2026-12-02.

## Decisions
1. Write `review_pack/build_review_pack.py` (arguments: input paths with the current defaults, `--out-dir`). Run it now, with `--out-dir .tmp/review_pack`, on the current batch-1 data (152 labelled posts). The lead reruns it later with the final inputs into `data/external/review_pack`. Python: `E:\repos\tsektxt-app\.venv\Scripts\python.exe` (install `openpyxl` there if missing). Read inputs (read only) from `E:\repos\tsektxt-model-training`: `data\external\taglish_final\`, `data\external\labeling\` (including `ai_internal_DO_NOT_SHARE`, `batch.csv`, `text_removals.csv`), `data\external\annotation_tab_import.csv`, `data\external\candidate_screening.csv`, `results\`, `data_report\out\`. Never write into `data\`.
2. Output `review_pack.xlsx`, one sheet each (header row frozen, filters on, wrapped text, sensible widths), and the same sheets as CSV files (UTF-8 with BOM):
   - `README`: what each sheet is, label coding (1 = credible, 0 = not credible; not credible is the positive class), how labels were made (AI agent, opened evidence page, exact quote of 15 words or fewer, human verification not done), batch meaning, privacy note, build date and the exact command.
   - `TEST_SET`: one row per labelled post: order, post_id, batch, url, platform, post_date, text (after removal of fact-checker passages), label, label_name, evidence_url, evidence_quote, ai_model, ai_date, ai_confidence and any note or check_note, collection route (fact-check link yes or no), source_type, source_account, engagement counts.
   - `NOT_LABELLED`: eligible posts with no usable label, with the skip reason; plus posts excluded before (language, length, duplicate, screen) with the reason.
   - `FUNNEL`: counts at each stage with the file each count comes from.
   - `PREDICTIONS`: per labelled post: label, then for each of the three transformers and the TF-IDF baseline the predicted class, P(not credible) raw and calibrated, and correct yes or no. Find the saved predictions in `results\taglish\`.
   - `MODEL_METRICS`: accuracy, precision, recall, F1 with CIs, confusion matrices, McNemar with Holm, length bins (from `results\taglish\*.json`).
   - `PREDICTOR_RANKING`: models M1 to M4, AUC, shuffle p, feature importance and odds ratios with CIs, the collection-route check (from `results\taglish\predictors\ranking.json`).
   - `IG_AND_AUDITS`: IG faithfulness, category enrichment, name swap, scorecard consensus, top IG words if `results\taglish\ig_predictors\` exists (from `results\faithfulness`, `results\taglish\scorecard`).
   - `INTERNAL_RESULTS`: the internal formal-news test results and probes (leakage, truncation, calibration).
   - `VERIFY_FULL`: TEST_SET columns the researchers need to check a label (url, text, AI label, evidence url, quote) plus EMPTY columns `human_label_1`, `human_label_2`, `agree`, `notes`, with dropdowns 1, 0, skip for the label columns. Add the sheet `VERIFY_BLIND`: the same posts WITHOUT any AI column (no AI label, evidence, quote, confidence), only order, url, platform, text and the empty human columns, for blind checking.
3. Every number or label in the pack comes from a file; put the source file in a `source` column or a note row on each sheet. Never recompute a result; copy it.
4. The pack contains post text, so it stays local. Add a line at the top of README: "PRIVATE: local use by the research team only; do not upload or share publicly." Do not add the pack to git (the output folder is ignored by git). Commit only `review_pack/` code and tests.
5. Add tests in `review_pack/` that build the pack from tiny fake inputs and check the sheets and columns exist.

## Must not
- Write into `data\`; commit any post text or output files; recompute or change a result; mention SHAP; add a label column that mixes AI and human labels.

## Acceptance
1. `.tmp/review_pack/review_pack.xlsx` opens with openpyxl, with the sheets above. 2. TEST_SET has 152 rows and the label counts equal those in `results\taglish\taglish_test.report.json` (34 not credible, 118 credible). 3. VERIFY_BLIND has no AI column. 4. Tests pass. 5. The report lists any sheet that could not be filled and why.
