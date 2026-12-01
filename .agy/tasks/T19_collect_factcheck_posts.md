# T19: Collect more real Taglish election posts, fact-check route

- Allow: .tmp/collect_t19/*

## Why
The paper promises 300 to 500 Taglish test posts; only 152 got a label. We need about 250 more REAL, public posts that a fact-checker covered, so that the labelled test set can reach 300 or more. Collection only: other tasks label. Owner decision 2026-12-02. URGENT (deadline 12-06). Rules for the earlier collection are in `E:\repos\tsektxt-thesis\TASKS\05-antigravity-longform-and-gaps.md`; read it; the rules and the column list below follow it.

## Decisions
1. Output `.tmp/collect_t19/t19_posts.csv` (UTF-8 with BOM), one row per post, columns exactly: post_id, text, platform, url, collection date, reactions_count, shares_reposts_count, comments_count, collector, source_type, source_account, language_guess, has_checkable_claim, search_query, text_origin, stratum, factcheck_url. post_id is `t19-` plus the post's numeric id; collector is `antigravity`; stratum is `factcheck`; `collection date` is the POST date; text is copied EXACTLY from the post (no edit, translation or summary). No label column. Counts stay blank when not visible.
2. What to collect: public posts (X, Facebook, Reddit) written in Tagalog or Taglish (not English-only) of at least 10 words, posted 2022-02-08 to 2022-05-09, about the 2022 Philippine election, that a fact-checker's article covers (Vera Files, Tsek.ph, Rappler Fact Check, AFP Fact Check Philippines, other IFCN signatories). Start from the fact-check article, open its link to the ORIGINAL post, copy that post's own words. Never copy the article's text as the post.
3. Spread: every verdict type. At least 30% of rows must be posts whose claim the fact-checker found true, mostly true or accurate (to avoid a set that is all false claims); at least 30% of rows must come from accounts that are not news outlets (ordinary users, influencers, pages, politicians). Record the fact-check article URL in factcheck_url for every row.
4. Skip: posts already in the project (dedupe by url AND by text against every CSV in `E:\repos\tsektxt-model-training\data\external`, read only, including `merged_for_annotation.csv` and `candidate_screening.csv`), posts written by the fact-checker, reposts with no text, ads, satire pages, private groups or profiles, English-only posts, posts that are not about the election.
5. Do NOT decide or write credible / not credible, and do not open any project result, model output or label file. Collect the claim as the post states it.
6. Target 250 rows. Stop at 250 rows or after 5 hours, whichever comes first; save after every 25 rows; a partial file is fine.
7. Go slowly like a person (at least 5 seconds between page loads; stop 10 minutes after any warning). If a CAPTCHA, login wall or bot check appears, do not bypass it: use public embeds or archived pages only, and if you are blocked, write what you reached and stop (`BLOCKED:`). Never follow, like, post, comment or message. Do not change settings or save passwords or tokens.
8. Write `.tmp/collect_t19/progress.txt` every 25 rows (time, rows so far, current source, RUNNING or DONE or BLOCKED).
9. Report: rows by platform, source_type, language_guess, verdict group (true-ish, false-ish, mixed, as the article says), and by fact-checker; how many rows came from each fact-check outlet; blocked sources; 10 rows to hand-check (post_id and url).

## Must not
- Invent or AI-generate any post, text, URL or date; edit any existing file; write outside `.tmp/collect_t19/`; commit post text; bypass any bot check.

## Acceptance
1. Every row has a post URL that opened in this run, a factcheck_url that opened, and text copied from that post. 2. No row is in the existing project CSVs. 3. At least 30% true-ish verdicts and 30% non-news accounts, or the report says why not.
