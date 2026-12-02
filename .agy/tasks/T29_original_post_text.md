# T29: Get the ORIGINAL post text for posts whose text is a fact-checker's quotation

- Allow: .tmp/orig/*

## Why
Most not-credible test posts have text copied from a fact-check article's quotation, while most credible ones were copied from the post itself. How the text was obtained therefore separates the labels, which breaks the "what predicts misinformation" analysis. We need the original posts' own words where they can still be read. Collection only: no labelling.

## Decisions
1. Rows to work on: `E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv` (READ only), rows with `text_origin` = `quoted_in_factcheck`, `screen` not `drop`, and an http `url`. Remove duplicate (post_id, url) pairs. Work through all of them.
2. For each row try, in this order: the live post URL; the platform's public embed or oEmbed endpoint; a web.archive.org copy; an archive link given inside the fact-check article (`factcheck_link` / `all_factcheck_urls` columns). Stop at the first one that shows the post's own words.
3. Output `.tmp/orig/original_text.csv` (UTF-8 with BOM), one row per input row, columns exactly: post_id, url, status, original_text, opened_url, method, same_claim, original_has_link, note. `status` is `found`, `not_available`, `not_a_post_url` (the URL is the fact-check article or another page, not the claim post) or `blocked`. `method` is `live`, `embed`, `archive_org` or `factcheck_archive_link`.
4. `original_text` is copied EXACTLY, including links, hashtags and mentions as the post shows them. No translation, trimming or correction. Never use the fact-check article's quotation or paraphrase as original_text.
5. `same_claim` is `yes`, `partly` or `no`: does the original post state the same claim as the text already in the project row? `original_has_link` is `yes` or `no`.
6. For rows whose URL is not the claim post, look in the fact-check article for a link to the claim post or its archive; if found, use it and put that URL in opened_url.
7. Do not open or read any label file, AI file, test-set file or result: nothing under `data\external\labeling`, `data\external\taglish_final` or `results`.
8. Go slowly (at least 5 seconds between page loads; stop 10 minutes after any warning). CAPTCHA, login wall or bot check: do not bypass; mark `blocked` and move on. Never follow, like, post, comment or message.
9. Save after every 10 rows and write `.tmp/orig/progress.txt` (time, rows done, RUNNING/DONE/BLOCKED). Stop after 3 hours; a partial file is fine.
10. Report: counts by status, method, same_claim and original_has_link; 10 rows to hand-check (post_id, opened_url).

## Must not
- Invent, reconstruct or AI-generate any text; edit any existing file; write outside `.tmp/orig/`; commit post text; bypass any bot check.

## Acceptance
1. Every `found` row has an opened_url that opened in this run and text that appears on that page.
2. Row count equals the number of input rows reached; the report gives that number.
