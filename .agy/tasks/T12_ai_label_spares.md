# T12: AI labels for the spare posts (orders 221 onward)

- Allow: .tmp/ai_labels/*

## Why
The owner and group decided (2026-12-02) that AI labels with real evidence may enter the test set, disclosed in the paper and checked against human labels where those exist. The core 220 posts give too few usable labels, so the spares are labelled too. URGENT.

## Decisions
1. Input (read only): `E:\repos\tsektxt-model-training\data\external\labeling\batch.csv`, rows with `order` 221 to the last order; `text_removals.csv` in the same folder (ignore those passages).
2. Open no other project data (no results, model outputs, other label files).
3. Rules: exactly as `.agy/tasks/T08_ai_suggest_1_110.md` decisions 3-8 (same label rules, same evidence rule, same 13 columns, write every 10 rows, no bulk labelling by script).
4. Blocked pages: never bypass a CAPTCHA, Altcha or bot check; use an archived copy on web.archive.org or the same article on another outlet, and record the URL you opened.
5. These posts have no fact-check link. A `1` needs an independent source (not the same account or outlet) that confirms the claim; a `0` needs a reliable source that contradicts it. Opinion or no checkable claim = `skip`.
6. Output `.tmp/ai_labels/ai_suggested_spares.csv`, one row per order from 221 to the last.
7. If you run short of time, stop at a multiple of 10 and report the last order done; the run can resume.
8. Report: counts by label, confidence and skip reason; failed evidence pages; 10 least-certain rows; last order done.

## Must not
- Change any file outside `.tmp/`; write into the main repo's `data/`; commit post text; invent a URL or quote; bypass any bot check.

## Acceptance
1. Rows are contiguous from order 221.
2. Every `0`/`1` row has `evidence_opened=yes`, a URL different from the post URL that opened in this run, and an exact quote of 15 words at most.
