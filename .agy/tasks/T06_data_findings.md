# T06: data-handling account, descriptive statistics and presentable findings (no labels needed)

- Allow: data_report/*

## Why
The paper must show clearly what data we had, how we handled it, what we did with it and what we found, while Taglish labels are still pending. Due Sunday 2026-12-06.

## Decisions
1. All new files go in `data_report/` (script, tests, outputs). Read only from the main repo: `E:\repos\tsektxt-model-training\data\` and `results\`; notes in `E:\repos\tsektxt-thesis\docs\` (`EVIDENCE_MAP.md`, `THESIS_INPUTS.md`, `FINDINGS_DOMAIN_SHIFT.md`).
2. One script `data_report/build_report.py` regenerates every number and figure. All numbers go to `data_report/out/*.json`; every table in the text is made from those or from `results/*.json`.
3. Two funnels (table + figure each). Training corpus: raw rows, cleaning drops by reason, final rows by label, train/val/test sizes by label. Collected Taglish candidates: all candidates, with text, screening drops by reason, usable, then not fully English and 10+ words (rules in `.agy/tasks/T05_labeling_pack.md`), then the core batch of 220, then `[pending]` labeled and final test set. Show where the committed result files and the current CSVs disagree instead of picking one.
4. Description of collected posts (all candidates with text, and the eligible subset): platform, source type, post date by week with election day marked, length bins, language, candidates mentioned, issue category and other fields with their filled counts, links, engagement (filled counts, median, quartiles, by platform). Say that engagement was captured in 2026. Use the parsing in `src/build_features.py` by import.
5. Collection-route table: posts with vs without a fact-check link, against platform, source type, missing engagement, length.
6. Name base rates in the TRAINING split: for each candidate alias group (list in `.agy/tasks/T02_name_audit.md`, decision 4), number of articles mentioning it and the share labeled not credible with a 95% Wilson interval, next to the corpus base rate. Also the same by label for the share of articles mentioning any candidate.
7. Figures: PNG and PDF, readable in grayscale, titles and axes labeled, n shown.
8. `data_report/REPORT_FOR_PAPER.md` (under 2,000 words): (a) data and handling, step by step with the reason for each step; (b) findings available now, each as: finding, numbers, source file, what it means, what it does NOT show (internal results, leakage probe, short-text drop, confidence and calibration, language mix, length gap, IG internal names, name base rates); (c) findings still pending and what each needs; (d) a presentation order: one line per figure or table with its takeaway.
9. Rules for wording: 1 = credible, 0 = not credible. RoBERTa-Tagalog and XLM-R are tied. Internal scores are not proof of detecting misinformation (labels follow source). Single seed.
10. Tests on tiny synthetic data for the funnel counts and the Wilson interval.

## Must not
- Run any model on the Taglish posts; read or compute anything from label, hint or verdict columns of the Taglish files (the fact-check link's presence is allowed for the route table only).
- Put post text, URLs or account names in any committed file.
- Edit existing files, write into `results/` or `data/`, push.

## Acceptance
1. `python -m pytest data_report/test_build_report.py -q` passes.
2. `python data_report/build_report.py` reruns cleanly; training funnel ends at 25,352.
3. Every number in the markdown traces to a named JSON file.
