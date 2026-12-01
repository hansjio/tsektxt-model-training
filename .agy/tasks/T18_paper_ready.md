# T18: Paper-ready blocks that fit the existing paper

- Allow: research/paper_ready/*

## Why
`research/T16_paper_text.md` has the correct new content but does not fit the paper: author-year citations (the paper uses [n]), backticks around numbers, 32 figures, repeated internal results, a provenance table. Turn it into blocks the group can paste into the paper. URGENT (deadline 12-06).

## Decisions
1. Read the paper: `E:\repos\tsektxt-model-training\data\external\paper\final_tab.md` (read only; never write there). Read `research/T16_paper_text.md`. Numbers come only from T16 and the files its table G names; recheck any number you re-round.
2. Output `research/paper_ready/PAPER_READY.md`, in paper order. Each block starts with a line `WHERE:` saying replace or insert, the section, and the exact current words it replaces or follows. Blocks: abstract Taglish slot; Chapter I scope and limitation sentences that must change; Chapter III labelling and data changes (AI-assisted labels instead of two annotators and kappa, stated openly as a change from the plan, with the exact procedure from T16 section A.1); Chapter III.G additions (predictor ranking, model audits); IV.C (corpus and labels); Taglish model results (a new subsection after IV.E or IV.F); IV.G additions (leave the line `[IG TOP-WORD BLOCK]` for the top-word lists, which another task writes); a new IV subsection for the predictor ranking and collection-route check; IV.I Taglish findings; IV.J discussion (new, at most 500 words: why the models fail on Taglish, what the route check means, what the title question's answer is; claims only from T16); V.A, V.B, V.C items (3) and (4), V.D, V.E, V.F; AI-use statement; new references.
3. Do not repeat results the paper already has. At most 8 new tables and 8 new figures; choose: Taglish metrics, McNemar, label counts by collection route, predictor model summary, feature ranking with odds ratios, name swap, scorecard; figures: Taglish metrics, confusion matrices, M1 importance, M3 importance, category enrichment, scorecard, length distribution, collection routes.
4. Style: the paper's own style (headings, "TABLE" Roman numbers, "Fig." numbers, short "Note." lines), past tense for what was done, plain English, no backticks, no file paths, same rounding as the paper. Number new tables from TABLE XV and new figures from Fig. 12; list them at the end.
5. Citations: numbered [n]. Reuse the paper's number when the work is already listed; new ones start at [34] in order of first use, in the paper's reference format. Open the DOI or arXiv link of EVERY new reference and confirm authors, title, year and that it supports the sentence; if you cannot, mark it UNVERIFIED and do not cite it in the text.
6. Outside the paper: `research/paper_ready/PANEL_RESPONSE.md` (T16 section F in the same style) and `NUMBERS.md` (table G, updated to the new locations).
7. Write `research/paper_ready/build_docx.py` that turns PAPER_READY.md into `PAPER_READY.docx` with Word heading styles, real tables and the figure images embedded (from the PNG files in the repo), and run it. If a package is missing, use `E:\repos\tsektxt-app\.venv\Scripts\python.exe -m pip install python-docx`.
8. Write `check_numbers.py` that lists every number in PAPER_READY.md that does not appear in T16 or the files named in table G; run it and explain each hit.
9. Keep the title. Association, not cause. Never claim one transformer beats another unless the paper's own tested result says so (RoBERTa-Tagalog and XLM-RoBERTa are tied). Integrated Gradients only.
10. Commit `research/paper_ready/` only.

## Must not
- Invent numbers, references or quotes; mention SHAP; include post text or post IDs; edit the paper export, T16 or files outside `research/paper_ready/`.

## Acceptance
1. Every block has a WHERE line that matches text in the paper export. 2. check_numbers.py output is empty or every hit is explained. 3. The AI labelling statement appears in Chapter III, limitations and the AI-use statement. 4. PAPER_READY.docx builds and opens with python-docx.
