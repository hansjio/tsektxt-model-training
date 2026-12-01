# T04: paper text that makes the findings fit the title (draft, no results)

- Allow: research/*

## Why
Final defense: the title stays ("... Determining the Top Predictors of Taglish Election Misinformation ..."). The paper needs a definition and method that make "predictors" accurate, ready before the Taglish numbers exist. Due Sunday 2026-12-06.

## Decisions
1. One file: `research/T04_paper_draft.md`. Read first: `E:\repos\tsektxt-thesis\docs\THESIS_INPUTS.md`, `PROJECT_CONTEXT.md`, `POST_DEFENSE.md`, `EVIDENCE_MAP.md`, `research/T00_predictors_literature.md`, and the frozen method in `.agy/tasks/T02_name_audit.md`, `T03_rank_predictors.md`, `T05_labeling_pack.md`. Read only.
2. Copy the exact title from those files; do not propose changing it.
3. Definition (for Chapter I, scope and definition of terms): a "predictor" is a pre-specified post feature (content, source, engagement) measured by how much it improves out-of-sample prediction of the human credibility label; "top predictors" are those ranked highest. Model attribution (Integrated Gradients) shows what each transformer relies on and is a second, separate kind of evidence. Association, not cause.
4. Revised objective or research-question wording only where needed to match decision 3; mark each as "proposed edit" with the old sentence if you can find it.
5. Chapter III subsections: priority-batch selection (T05); annotation procedure (two independent human annotators, third person for disagreements, evidence URL, kappa); predictor features and ranking (T03); name audit and IG categories (T02). Write as the planned and frozen procedure; nothing as already carried out.
6. Chapter IV shells in order: corpus and agreement; model performance; name audit; IG categories; predictor ranking; collection-route check. Tables with column headers and `[pending]` cells only; one short "how to read" note each.
7. Limitations paragraph: association not cause; collection route differs by platform, source type and missing engagement; engagement captured in 2026, about 40% missing; source partly defines labels; small selected batch; single seed; no comments collected.
8. Chapter V: skeleton sentences with blanks, with an alternative sentence for "no predictor beat chance".
9. Panel response table: panel concern, what was done, where in the paper.
10. A heading "AI-assistance statement (group to complete)" with the line "[list the tools used and what each did]" and nothing else. Never write that no AI was used.
11. Cite only works in the T00 file, with their DOI or link. Plain academic English, matching the paper's tone. Under 2,500 words.

## Must not
- State any Taglish number, any result not in the repo's `results/*.json`, or that labeling is complete. Never claim RoBERTa-Tagalog beats XLM-R. Never mention SHAP as used.

## Acceptance
1. File exists with all items 3-10; `grep -c "\[pending\]"` shown.
2. Every number has its source file named.
3. Every citation appears in the T00 file.
