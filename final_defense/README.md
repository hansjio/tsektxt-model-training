# Reproduce the TsekTxt final defense

## Defense-day checklist

Keep three things ready on the presentation machine:

1. **Local files:** the slide deck, final paper PDF, and panel-response report from the group’s shared folder. Keep a local copy of this repository’s [aggregate results JSON](../results/final_defense/defense_results.json) for the notebook.
2. **Local app:** keep the backend and frontend terminals running and the browser on `/research`. Rehearse the example once while online to cache the models, then test offline if the venue connection is uncertain. See the [app setup and checklist](https://github.com/hansjio/tsektxt-app/blob/main/README.md#defense-day-checklist).
3. **Backup browser tab:** open the [Colab presentation notebook](../notebooks/colab_present.ipynb), run the setup and cue comparison, and load the aggregate JSON when prompted. It runs inference with the released checkpoints. Leave the training notebook closed during the defense.

The private workbook, row-level predictions and raw post texts are only needed for restricted benchmark reproduction. The public demo uses the aggregate results and an illustrative example.

## Run the defense demo

1. Clone [the app repository](https://github.com/hansjio/tsektxt-app), follow its README, and start the local app. Download the pinned checkpoints before the rehearsal.
2. Open the research view for the aggregate findings. Use the cue comparison to score the same text with and without a selected cue. The view displays all three model outputs and the change in the not-credible score. Live inference needs the local backend.
3. As a backup, open [the presentation notebook](../notebooks/colab_present.ipynb) in a fresh Colab runtime and run its setup and demonstration cells. When prompted, upload the [published aggregate bundle](../results/final_defense/defense_results.json). The existing checkpoints are available through Hugging Face.

Use a synthetic or group-approved example for a public rehearsal. A model's not-credible score is the output of its fixed classifier. The study benchmark measures agreement with the research labels.

## Regenerate the benchmark and figures

The group workbook is a private input. Obtain it from the research team and leave it unchanged. From the model-training repository root on Windows PowerShell, use Python 3.11 or 3.12. A GPU is optional for this workflow.

```powershell
python -m venv .venv
$studyPython = '.\.venv\Scripts\python.exe'
& $studyPython -m pip install -r requirements.txt openpyxl

$studyWorkbook = 'C:\path\to\[WHOLESAM] Final Supplementary Dataset.xlsx'
$studyRun = 'data/external/final_defense_run'
& $studyPython src/freeze_final_supplementary.py --workbook $studyWorkbook --out-dir $studyRun
& $studyPython src/evaluate_frozen_human_benchmark.py --csv "$studyRun/frozen_benchmark.csv" --out-dir "$studyRun/benchmark" --validate-only
& $studyPython src/evaluate_frozen_human_benchmark.py --csv "$studyRun/frozen_benchmark.csv" --out-dir "$studyRun/benchmark"
& $studyPython src/summarize_frozen_supplementary.py --csv "$studyRun/frozen_benchmark.csv" --predictions "$studyRun/benchmark" --out "$studyRun/benchmark/sensitivity.json"
& $studyPython final_defense/mask_cues.py --csv "$studyRun/frozen_benchmark.csv" --predictions-dir "$studyRun/benchmark" --out "$studyRun/masking.json"
& $studyPython final_defense/analyze.py --csv "$studyRun/frozen_benchmark.csv" --predictions-dir "$studyRun/benchmark" --masking-json "$studyRun/masking.json" --out-dir $studyRun
```

On macOS or Linux, use the same Python arguments and `.venv/bin/python`. In Colab use the same repository revision and config, then stage the authorized workbook in the private runtime before running these commands. Local runs can use a separate working directory under `data/external/` for every repeat.

The workbook audit produces `import_qa.json`. The benchmark produces `frozen_human_benchmark.json` plus one prediction CSV per checkpoint. `sensitivity.json` provides the cohort checks. `defense_results.json` and the PNG figures are derived from the same predictions. Only the aggregate JSON is needed by the defense interfaces. The workbook, frozen CSV, per-post predictions, and `private_same_claim_candidates.json` stay in the private run folder.

## Check a regenerated run

- The December 6 workbook contains 300 researcher-designated records and 245 marked Taglish. Verify IDs, cohort counts, raw annotations and evidence-field caveats in `import_qa.json` before comparing results.
- The three checkpoint revisions and 128-token limit come from `configs/config.yaml`. Compare the cohort metrics and confusion matrices before relying on small score differences between machines.
- The reported Windows CPU run used Python 3.12.9, PyTorch 2.15.0+cpu, Transformers 4.57.6, pandas 3.1.1, NumPy 2.5.4, scikit-learn 1.9.1, openpyxl 3.1.5, and Captum 0.9.0. These versions identify the run environment. Use the requirements file to set up a new machine, then record its resolved versions with the results.
- The cue analysis reports risk differences within collection batches and clusters uncertainty by shared post/evidence URLs. It also repeats the association check on the evidence-URL subset. The mask audit removes one visible cue at a time and compares that change with removing a nearby non-cue word of similar length and tokenizer span. Neither operation fits a model on the benchmark.
- If the input workbook or checkpoint revisions differ, record that change with the regenerated results. During the defense, use the same aggregate bundle in the local app and the notebook.
