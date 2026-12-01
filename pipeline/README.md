# Taglish AI-Label Evaluation Pipeline

One-command pipeline from AI-suggested Taglish label CSVs (and optional `labeler.html` human exports) to external model evaluation, bootstrap CIs, Holm-McNemar tests, post-length & confidence breakdowns, predictor ranking, merged scorecard, figures, and `SUMMARY.md`.

> **Label provenance:** Taglish test labels are AI-generated from opened evidence URLs and exact quotes (`evidence_opened=yes`, non-empty `ai_evidence_url` and `ai_evidence_quote`). Human exports (`--human`) measure AI-human agreement separately for orders `1-60` and `61+` in `agreement.json`.

## 1. Exact Commands

### Round-1 rehearsal (CPU, `.tmp/rehearsal`, stamped `PRELIMINARY REHEARSAL`)

```powershell
powershell -ExecutionPolicy Bypass -File pipeline/run_after_labels.ps1 `
  -OutDir .tmp/rehearsal `
  -Python E:\repos\tsektxt-app\.venv\Scripts\python.exe `
  -Resamples 2000 `
  -NPerm 50 `
  -NBoot 50 `
  -NRepeats 5 `
  -PreliminaryRehearsal
```

- **Recorded rehearsal runtime (2026-12-02, CPU):** `296.49s` (~4.94 min) wall-clock across all 11 steps (`taglish_test.csv` n=76; `0_not_credible`=28, `1_credible`=48; T03 guard unmet so outputs are also stamped `BELOW PRE-SET MINIMUM: EXPLORATORY`).
- Small `-NPerm 50 -NBoot 50 -NRepeats 5` was passed for the rehearsal (`rank_predictors.py` skipped full models M1-M4 due to the T03 guard, running only the collection-route checks); use full defaults (`-Resamples 2000 -NPerm 1000 -NBoot 500 -NRepeats 20`) for final runs.

### Full / Round-2 + Spares + Human Agreement run

Pass AI label CSVs **oldest-to-newest** after `-AiCsvs` (newest file wins per `post_id`), and optional `labeler.html` exports after `-HumanCsvs`:

```powershell
powershell -ExecutionPolicy Bypass -File pipeline/run_after_labels.ps1 `
  -OutDir .tmp/taglish_round2 `
  -Python E:\repos\tsektxt-app\.venv\Scripts\python.exe `
  -AiCsvs `
    E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_1_110.csv, `
    E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_111_220.csv, `
    E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_round2_1_220.csv, `
    E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_spares.csv `
  -BatchCsv E:\repos\tsektxt-model-training\data\external\labeling\batch.csv `
  -RemovalsCsv E:\repos\tsektxt-model-training\data\external\labeling\text_removals.csv `
  -ImportCsv E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv `
  -HumanCsvs path\to\labels_a1.csv, path\to\labels_a2.csv
```

### Build Test Set & Agreement JSON Only (`labeling/ai_labels_to_testset.py`)

```powershell
E:\repos\tsektxt-app\.venv\Scripts\python.exe labeling/ai_labels_to_testset.py `
  --ai E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_1_110.csv `
       E:\repos\tsektxt-model-training\data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_111_220.csv `
  --batch E:\repos\tsektxt-model-training\data\external\labeling\batch.csv `
  --removals E:\repos\tsektxt-model-training\data\external\labeling\text_removals.csv `
  --import-csv E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv `
  --out .tmp/rehearsal/taglish_test.csv `
  --agreement-out .tmp/rehearsal/agreement.json
```

Add `--human labels_a1.csv labels_a2.csv` when human exports are available.

## 2. Pipeline Steps & Outputs

1. `labeling/ai_labels_to_testset.py` -> prints class counts and T03 guard (`>= 100` usable, `>= 30` per class), builds `taglish_test.csv`, `taglish_test.rejects.csv`, `taglish_test.report.json`, and `agreement.json`.
2. `src/evaluate_external.py` -> evaluates `roberta-tagalog`, `mbert`, and `xlmr` (local `models/<name>` or Hugging Face `hansjio/tsektxt-*`).
3. `pipeline/postprocess.py baseline` -> runs `src/baseline.py` in an isolated temp directory (without modifying repo `results/` or `models/`).
4. `src/external_stats.py` -> computes `external_bootstrap_ci.json` and `external_mcnemar_holm.json`.
5. `src/length_bins.py` -> computes `external_length_bins.json` and `.md`.
6. `src/confidence_check.py` -> computes `external_confidence_check.json`.
7. `src/make_figures.py --results <OutDir>` -> writes Taglish figures to `<OutDir>/figures/`.
8. `pipeline/postprocess.py compare` -> runs `src/compare.py` in an isolated temp directory to write `<OutDir>/comparison.md`.
9. `predictors/rank_predictors.py` -> writes `<OutDir>/predictors/ranking.json` and `ranking.md`.
10. `scorecard/build_scorecard.py` -> writes `<OutDir>/scorecard/scorecard.{json,md}` and `scorecard_figure.{png,pdf}`.
11. `pipeline/postprocess.py finalize` -> stamps every JSON/MD/CSV output with provenance and guard/rehearsal notices, and writes `<OutDir>/SUMMARY.md` citing every number with its JSON file and key.

## 3. Tests

```powershell
E:\repos\tsektxt-app\.venv\Scripts\python.exe -m unittest labeling.test_ai_labels_to_testset labeling.test_labeling -v
```
