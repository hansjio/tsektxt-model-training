# T11: AI labels round 2, recheck skipped and unverified rows in posts 1-220

- Allow: .tmp/ai_labels/*

## Why
The owner and group decided (2026-12-02) that AI labels with real evidence may enter the test set, disclosed in the paper and checked against human labels where those exist. Round 1 (T08/T09) left many rows as `skip` only because evidence pages were blocked. URGENT.

## Decisions
1. Input (read only): `E:\repos\tsektxt-model-training\data\external\labeling\batch.csv` (orders 1-220), `text_removals.csv` in the same folder (ignore those passages), and round 1: `E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_1_110.csv` and `ai_suggested_111_220.csv`.
2. Rows to redo: every round-1 row with `skip_reason` in {`evidence not opened`, `unsure`}; every `0`/`1` row whose `ai_evidence_url` is on verafiles.org (orders 115, 117, 121, 125, 127 were never reopened); orders 15, 65, 71. Leave all other rows exactly as round 1 had them.
3. Orders 27, 111, 121, 165, 177 are always `skip`, reason `too short after removal`.
4. Blocked pages: never try to bypass a CAPTCHA, Altcha or bot check. Instead open an archived copy (`https://web.archive.org/web/2022*/<url>`, pick a snapshot that loads) or the same fact-check republished on tsek.ph, factrakers.org, or another outlet. Record the URL you actually opened.
5. Label rules: sections 2-4 of `labeling/README.md`, and decisions 4-6 of `.agy/tasks/T08_ai_suggest_1_110.md` (same evidence rule: a `0`/`1` only with a page opened in this run and an exact quote). Search harder than round 1 for `unsure` rows: try the fact-check site's search, the claim in Tagalog and English, and official sources (COMELEC, government pages).
6. Posts that merge a claim and its rebuttal with `||` (orders 15, 65): label what the post as collected asserts; if it carries both sides, `skip` with reason `text differs`.
7. Output `.tmp/ai_labels/ai_round2_1_220.csv`: one row per order 1-220, same 13 columns as round 1, plus `round` (`1` if unchanged, `2` if redone). `ai_date` is today for redone rows.
8. Write every 10 rows; work in order; never decide labels in bulk with a script.
9. Report: counts by label for all 220 rows and for redone rows only; how many blocked pages were reached through archives or mirrors; 10 least-certain rows.

## Must not
- Change any file outside `.tmp/`; write into the main repo's `data/`; commit post text; invent a URL or quote; bypass any bot check.

## Acceptance
1. One row for every order 1-220.
2. Every `0`/`1` row has `evidence_opened=yes`, a URL different from the post URL that opened in this run, and an exact quote of 15 words at most.
3. Orders 27, 111, 121, 165, 177 are `skip`.
