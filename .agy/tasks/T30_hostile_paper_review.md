# T30: Nitpick the paper draft like a hostile panel

- Allow: research/review/*

## Why
The thesis paper will be scrutinized. We need every error, contradiction, unsupported claim and presentation weakness found before the panel finds it. Review only; the lead applies the fixes.

## Decisions
1. The paper text: `E:\repos\tsektxt-model-training\data\external\paper\copy_tab_accepted_2026-12-02.txt` (READ only; private, never commit its text beyond short quoted fragments of 20 words or fewer). Tables are rows with ` | ` between cells. Figures not yet inserted appear as `[Insert Fig. N ...]` lines; do not report those, nor `[kappa = __, n = __, to fill]` or `[Group to add ...]`.
2. Check EVERY number in the text and tables against saved files (`results/`, `data_report/out/`, `subgroups/out/`). List each mismatch, each number with no saved source, and each place where two parts of the paper disagree with each other.
3. Check internal consistency: objectives and definitions in Chapters I and III against what Chapters IV and V actually report (anything promised and not delivered, or delivered and never announced); tense; counts (152 first batch, planned 300 to 500); Taglish vs Tagalog wording; cross-references to sections, tables, figures and appendices; table and figure numbering order; citation numbers against the reference list (cited but missing, listed but never cited, wrong source for the claim).
4. Check claims: anything causal, anything that says a model "detects misinformation", anything that ranks RoBERTa-Tagalog above XLM-RoBERTa, anything stronger than the result supports (single seed, 152 posts, AI labels, text-origin and collection-route confounds, post-hoc analyses not marked as such), and any mention of SHAP.
5. For references [1] to [42]: open each (DOI, arXiv, publisher or official page) and confirm title, authors, year, venue and that the sentence citing it says what the source says. Mark UNVERIFIED what you could not open.
6. List the 20 questions a strict panel member would most likely ask after reading, each with the paragraph that triggers it and whether the paper already answers it.
7. Output `research/review/REVIEW.md`: one table per category with columns: severity (MUST, SHOULD, NICE), section, exact current words (short, unique in the paper), problem, exact replacement text, source file and key. Order by severity. At the top: counts and the ten most dangerous items.
8. Replacement text is plain paper prose: no file paths, no code names, no new claims or numbers without a saved source.
9. Run for at most 3 hours; a partial report that says what was not covered is fine.

## Must not
- Edit any existing file; write outside `research/review/`; invent a number, source or quote; copy long passages of the paper.

## Acceptance
1. Every MUST item quotes words that occur in the paper file exactly once.
2. Every number correction names a saved file and key.
3. The reference table has one row per reference [1]-[42].
