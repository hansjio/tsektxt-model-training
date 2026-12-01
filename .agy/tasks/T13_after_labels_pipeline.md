# T13: One-command pipeline from AI labels to Taglish results

- Allow: pipeline/*, labeling/*

## Why
Owner decision 2026-12-02: the Taglish test labels are AI labels that have an opened evidence URL and an exact quote (disclosed in the paper). Human labels, when they arrive, measure AI-human agreement. We need one command that goes from label files to every Taglish number and figure. Deadline Sunday; URGENT.

## Decisions
1. Label inputs (read only, folder `E:\repos\tsektxt-model-training\data\external\labeling\`): `ai_internal_DO_NOT_SHARE\ai_suggested_1_110.csv`, `ai_suggested_111_220.csv` now; later `ai_round2_1_220.csv` (same 13 columns plus `round`, replaces rows for orders 1-220) and `ai_suggested_spares.csv` (orders 221+). All paths are arguments. Post text and metadata come from `batch.csv` and `text_removals.csv` in that folder, plus `data/external/annotation_tab_import.csv` for engagement/source columns.
2. Add `labeling/ai_labels_to_testset.py`: newest file wins per `post_id`; keep only `ai_label` 0/1 with `evidence_opened=yes`, non-empty URL and quote; remove fact-checker passages exactly as `labeling/merge_labels.py` does (reuse its code); drop orders 27, 111, 121, 165, 177 and any post under 10 words after removal. Output the same schema `src/clean_annotations.py` writes (so `src/evaluate_external.py` and `predictors/rank_predictors.py` accept it), plus `label_origin=ai` and the evidence URL in `label_source`.
3. Optional `--human a1.csv a2.csv` (labeler.html exports): report AI-human agreement (Cohen's kappa, raw agreement, n) for posts 1-60 and 61+ separately, into `agreement.json`. If no human files: write that none exist.
4. Add `pipeline/run_after_labels.ps1` with `-OutDir` and `-Python` (default `E:\repos\tsektxt-app\.venv\Scripts\python.exe`, CPU): build test set -> `src/evaluate_external.py` for roberta-tagalog, mbert, xlmr (find how models load: local `models/` or Hugging Face `hansjio/tsektxt-*`) and the TF-IDF baseline -> bootstrap CIs and McNemar if existing scripts do it (`src/bootstrap_ci.py`, `src/compare.py`) -> `predictors/rank_predictors.py` with the three models' predictions -> `scorecard/build_scorecard.py` with the ranking -> `SUMMARY.md` listing every number with the JSON file and key it came from. Reuse existing scripts; do not edit `src/`, `predictors/` or `scorecard/` (if one truly blocks you, say so in the report).
5. Class counts and the T03 guard (100 usable, 30 per class) are printed first. If unmet, the run continues and every output is stamped `BELOW PRE-SET MINIMUM: EXPLORATORY`.
6. Every output file says in its header that labels are AI-generated from opened evidence.
7. Rehearse end to end on the round-1 files with `-OutDir .tmp/rehearsal` (git-ignored). Stamp those outputs `PRELIMINARY REHEARSAL`. Use small `--n-perm/--n-boot` if time is short and say so.
8. Tests in `labeling/test_ai_labels_to_testset.py`: precedence, filtering, removal, too-short drop, schema.
9. `pipeline/README.md`: the exact commands and the runtime of the rehearsal.

## Must not
- Write into the main repo's `data/` or `results/`; commit post text or label files; change labels; edit `src/`, `predictors/`, `scorecard/`.

## Acceptance
1. Tests pass. 2. The rehearsal ran end to end; report lists its class counts, runtime, and each model's accuracy/F1 with the command that produced it.
