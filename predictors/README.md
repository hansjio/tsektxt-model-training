# Pre-Label Predictor Ranking (`predictors/`)

Frozen predictor definitions and nested evaluation pipeline for ranking content, engagement, source, and transformer score blocks against human Taglish labels.

**Target:** `y = 1` when NOT credible (`label == 0` in `src/clean_annotations.py`), `y = 0` when credible (`label == 1`).  
**Frozen feature specification:** [FEATURES.md](FEATURES.md) (frozen `2026-12-01`).

## Exact command to run once labels exist

1. **Content, engagement, and source blocks only** (no model scores):

```bash
python predictors/rank_predictors.py \
  --features-csv data/external/annotation_tab_import.csv \
  --labels data/external/taglish_test.csv \
  --out-dir results/predictors
```

2. **Including frozen transformer predictions** (`roberta-tagalog`, `mbert`, `xlmr` produced by `src/evaluate_external.py`):

```bash
python predictors/rank_predictors.py \
  --features-csv data/external/annotation_tab_import.csv \
  --labels data/external/taglish_test.csv \
  --model-pred roberta-tagalog=results/roberta-tagalog/external_predictions.csv \
  --model-pred mbert=results/mbert/external_predictions.csv \
  --model-pred xlmr=results/xlmr/external_predictions.csv \
  --out-dir results/predictors
```

Prediction CSVs produced by `src/predict.py --csv data/external/taglish_test.csv` (`<name>_p_credible`, joined by `post_id` or `id`) are also accepted.

### Outputs written to `--out-dir` (default `results/predictors/`)

- `ranking.json` — full nested CV metrics, permutation importance rankings, 500-bootstrap OOB CIs, odds ratios, 1,000-shuffle permutation p-values (M1/M2/M3), paired block comparisons, collection-route checks, versions, seed (`42`), and input paths.
- `ranking.md` — paper-ready Markdown summary tables headed *"Association with the Human Label, Not Cause"*.
- `fig_<model>.png` & `fig_<model>.pdf` — held-out AUC drop importance plots with 95% bootstrap OOB intervals for each fitted model (300 dpi PNG + PDF).

### Guard rule

Models require `n >= 100` and at least `30` rows in each class; otherwise `not_enough_data` is written with counts and no ranking. A warning is recorded when the smaller class has fewer than `40` rows.

## Quick checks (synthetic data only)

- Run unit and synthetic integration tests:

```bash
python -m pytest predictors/test_rank_predictors.py -q
```

- For fast local smoke runs, reduce permutations/bootstraps with `--n-perm` and `--n-boot`, and pass `--synthetic` when writing to `.tmp/`:

```bash
python predictors/rank_predictors.py \
  --features-csv .tmp/synth_features.csv \
  --labels .tmp/synth_labels.csv \
  --out-dir .tmp/synth_out \
  --n-perm 50 --n-boot 50 --synthetic
```
