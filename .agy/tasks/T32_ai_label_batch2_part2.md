# T32: AI labels for batch 2, orders 583 to 716

- Allow: .tmp/ai_labels/*

## Why
The test set is being expanded from 152 labeled posts toward 300 to 500. AI labels with real evidence may enter the test set (owner and group decision 2026-12-02), disclosed in the paper and checked by humans later. URGENT.

## Decisions
1. Input (read only): `E:\repos\tsektxt-model-training\data\external\labeling\batch2\batch2.csv`, rows with `order` 583 to 716.
2. Open no other project data (no results, model outputs, other label files or earlier AI files).
3. Rules: exactly as `.agy/tasks/T08_ai_suggest_1_110.md` decisions 3-8 (same label rules, same evidence rule, same 13 columns, write every 10 rows, no bulk labelling by script). Labels: 1 = credible, 0 = not credible.
4. Blocked pages: never bypass a CAPTCHA, Altcha or bot check; use an archived copy on web.archive.org or the same article on another outlet, and record the URL you opened.
5. A row with a `factcheck_link`: open it and check it covers THIS post's claim before using it; its verdict alone is not enough if the post says something different. A row without one: a `1` needs an independent source (not the same account or media group) that confirms the claim; a `0` needs a reliable source that contradicts it. Look actively for BOTH: claims that sound doubtful deserve a search for a refutation. Opinion, question, satire or no checkable claim = `skip`. Never guess to raise the count.
6. Output `.tmp/ai_labels/ai_suggested_batch2_part2.csv`, one row per order from 583 to 716.
7. If you run short of time (4 hours), stop at a multiple of 10 and report the last order done; the run can resume.
8. Report: counts by label, confidence and skip reason; failed evidence pages; 10 least-certain rows; 10 rows to hand-check (order, evidence URL, quote); last order done.

## Must not
- Change any file outside `.tmp/`; write into the main repo's `data/`; commit post text; invent a URL or quote; bypass any bot check.

## Acceptance
1. Rows are contiguous from order 583.
2. Every `0`/`1` row has `evidence_opened=yes`, a URL different from the post URL that opened in this run, and an exact quote of 15 words at most.
