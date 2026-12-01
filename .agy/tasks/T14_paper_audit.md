# T14: Audit of the current paper text

- Allow: research/audit/*

## Why
The paper must be finished by 12-06. Find every statement in the current paper that is wrong, outdated or does not match what was really done, with the exact replacement text.

## Decisions
1. Paper text: READ `E:\repos\tsektxt-model-training\data\external\paper\final_tab.md` (exported 2026-12-02 from the live Google Doc tab; never write there). Images show as [IMAGE].
2. What was really done: `results/*.json`, `results/taglish/`, `data_report/out/`, `research/T16_paper_text.md`, `predictors/FEATURES.md`, `pipeline/README.md`, and `E:\repos\tsektxt-thesis\docs\CHANGELOG.md` plus `docs\POST_DEFENSE.md` (read only).
3. Output `research/audit/PAPER_AUDIT.md`: one table per paper chapter with columns: section | exact current words (short, enough to find them) | problem | exact replacement text | source file and key. Order each table by importance: MUST (wrong or contradicts what was done), SHOULD, NICE.
4. Check every number in the paper against a file. A number with no source file goes in a separate list "NO SOURCE" (external citations and design values need no file).
5. Chapter III and any other place: list every future-tense or method sentence that no longer matches practice. At least check: who labelled the Taglish posts (AI agent with opened evidence, not two members; no kappa; no human labels yet, see `research/T16_paper_text.md` section A), how posts were collected (manual only or automated finding), platforms, number of posts (300 to 500 planned), eligibility rules, preprocessing, the predictor method (G.2 to G.4; a separate task is producing the IG lists, do not report them missing as results), and the added analyses.
6. Hard rules: flag any claim that RoBERTa-Tagalog beats XLM-RoBERTa (McNemar p = 0.55), any internal score presented as proof of detecting misinformation, any causal "predictor" claim, any mention of SHAP, any change needed to keep labels 1 = credible and 0 = not credible with not credible as positive class.
7. Check the CHANGELOG entries dated 2026-11-08: list which of those corrections (22,458 rows and derived figures, reference rewordings, author and title fixes, mBERT 0.881) are NOT in this text.
8. Check table and figure numbers (duplicates, gaps, references to missing ones), the [n] citations against the reference list in both directions, and every bracketed placeholder.
9. Start the file with a summary of at most 15 lines: counts of MUST/SHOULD/NICE and the five most important fixes.
10. Commit `research/audit/` only.

## Must not
- Edit the paper export, results or any file outside `research/audit/`. Invent numbers or sources. Rewrite sentences that are correct. Copy post text or post IDs.

## Acceptance
1. Every MUST row has exact replacement text and a source. 2. The "NO SOURCE" list exists. 3. The 2026-11-08 corrections are each marked present or missing.
