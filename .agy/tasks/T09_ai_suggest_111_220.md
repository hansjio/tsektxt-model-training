# T09: AI-SUGGESTED labels with evidence, core posts 111-220

- Allow: .tmp/ai_labels/*

## Why
The owner reports adviser approval (2026-12-01) for AI-assisted annotation that the paper will state openly. You propose a label and the evidence for it; humans decide. Your output is never a human label. URGENT.

## Decisions
1. Input (read only): `E:\repos\tsektxt-model-training\data\external\labeling\batch.csv`, rows with `order` 111-220. In the same folder `text_removals.csv` lists passages added by fact-checkers: ignore them when reading a post.
2. Open NO other project data: not `annotation_tab_import.csv`, not any results, scorecard, cache or model output, not other label files.
3. Label rules: sections 2-4 of `labeling/README.md`. `1` = credible, `0` = not credible, `skip` otherwise.
4. Posts with `factcheck_link`: open the fact-check page, identify the checked claim, then decide whether THIS post spreads it (0) or debunks / accurately reports the correction (1). The fact-check rating alone is not the answer.
5. Posts without it: search for an independent source (not the same account or outlet as the post). `1` only if it confirms the claim; `0` only if a reliable source contradicts it; otherwise `skip`. Opinion or no checkable claim = `skip`.
6. A `0` or `1` is allowed ONLY if you opened the evidence page in this run and can quote the supporting words. Never decide from memory, search-result snippets, writing style, tone or who posted. If the page will not open: `skip`, reason `evidence not opened`.
7. Output `.tmp/ai_labels/ai_suggested_111_220.csv`, exactly these columns: `post_id, order, ai_label, ai_evidence_url, ai_evidence_quote` (15 words at most, copied exactly), `ai_claim_checked, ai_reason, ai_confidence` (high/medium/low), `post_page_opened` (yes/no), `evidence_opened` (yes/no), `skip_reason, ai_model, ai_date`. Never use a column named `annotator_*`, `label_source` or `final_label`.
8. Write every 10 rows so a cut-off run can resume. Work in order. Do not fill rows in bulk with a script that decides labels.
9. Report: counts by label, confidence and skip reason; number of evidence pages that failed; 10 rows you consider least certain.

## Must not
- Change any file outside `.tmp/`; write into the main repo's `data/`; commit post text; invent a URL or quote.

## Acceptance
1. One row for every `order` in 111-220.
2. Every `0`/`1` row has `evidence_opened=yes`, a working URL different from the post URL, and an exact quote.
