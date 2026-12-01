# T20: Collect more real Taglish election posts, no fact-check article route

- Allow: .tmp/collect_t20/*

## Why
The paper promises 300 to 500 Taglish test posts; only 152 got a label. Almost all not-credible labels so far come from posts a fact-checker covered, which makes "has a fact-check link" nearly the label. We need about 250 more REAL, public posts that make a checkable election claim WITHOUT being covered by a fact-check article, from all kinds of accounts, so that both classes appear on both routes. Collection only: other tasks label. Owner decision 2026-12-02. URGENT (deadline 12-06). Read `E:\repos\tsektxt-thesis\TASKS\05-antigravity-longform-and-gaps.md` for the earlier collection rules; the rules and columns below follow it.

## Decisions
1. Output `.tmp/collect_t20/t20_posts.csv` (UTF-8 with BOM), one row per post, columns exactly: post_id, text, platform, url, collection date, reactions_count, shares_reposts_count, comments_count, collector, source_type, source_account, language_guess, has_checkable_claim, search_query, text_origin, stratum, factcheck_url. post_id is `t20-` plus the post's numeric id; collector is `antigravity`; stratum is `nolink`; `collection date` is the POST date; text is copied EXACTLY (no edit, translation or summary); factcheck_url stays blank. No label column. Counts stay blank when not visible.
2. What to collect: public posts (X, Facebook, Reddit) in Tagalog or Taglish (not English-only) of at least 15 words, posted 2022-02-08 to 2022-05-09, that state a specific factual claim about the 2022 Philippine election which can be checked against a COMELEC statement, official document, election result or a news report: for example the voting process and rules, ballots and VCM machines, voter lists, dates and deadlines, survey results, candidate records and statements, rally and debate events, alleged fraud or cheating, claims about candidates' actions. Opinion, insults and slogans without a checkable claim do not count (has_checkable_claim must be `yes`).
3. Mix: collect by CLAIM, not by account type. At least 50% of rows from accounts that are not news outlets or official accounts (ordinary public users, influencers, pages, commentators, politicians). Include claims that later turned out to be true AND claims that turned out to be false or misleading; do not decide which, but do not collect only one kind. Good sources of such posts: news stories and COMELEC or agency statements that quote or react to a viral post, "netizens" and "viral post" stories, public hashtag and keyword searches that work without a login, candidate and party pages, public Reddit threads. Posts a fact-checker already covers are NOT for this task: skip any post that a Vera Files, Tsek.ph, Rappler Fact Check or AFP Fact Check article covers (record nothing about it).
4. Skip: posts already in the project (dedupe by url AND by text against every CSV in `E:\repos\tsektxt-model-training\data\external`, read only), reposts with no text, ads, satire pages, private groups or profiles, English-only posts, posts that are not about the election.
5. Do NOT decide or write credible / not credible, and do not open any project result, model output or label file.
6. Target 250 rows. Stop at 250 rows or after 5 hours, whichever comes first; save after every 25 rows; a partial file is fine.
7. Go slowly like a person (at least 5 seconds between page loads; stop 10 minutes after any warning). If a CAPTCHA, login wall or bot check appears, do not bypass it: use public embeds or archived pages only, and if you are blocked, write what you reached and stop (`BLOCKED:`). Never follow, like, post, comment or message. Do not change settings or save passwords or tokens.
8. Write `.tmp/collect_t20/progress.txt` every 25 rows (time, rows so far, current source, RUNNING or DONE or BLOCKED).
9. Report: rows by platform, source_type, language_guess; how rows were found (which kind of source); blocked sources; 10 rows to hand-check (post_id and url).

## Must not
- Invent or AI-generate any post, text, URL or date; edit any existing file; write outside `.tmp/collect_t20/`; commit post text; bypass any bot check.

## Acceptance
1. Every row has a post URL that opened in this run and text copied from that post. 2. No row is in the existing project CSVs. 3. At least 50% non-news, non-official accounts and every row has has_checkable_claim = yes, or the report says why not.
