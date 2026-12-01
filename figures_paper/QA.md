# Figure Quality Assurance Log

Inspected every output PNG directly as an image after the final regeneration (`python figures_paper/make_paper_figures.py` and `python src/make_figures.py --results results/taglish`).

## Paper Figures (`results/paper_figures/`)

- `fig_01_candidate_funnel.png`: Checked all 6 bars (895 -> 834 -> 718 -> 448 -> 220 -> 152 split 118 credible [1] / 34 not credible [0]), short title with counts, >= 9 pt labels, and greyscale hatching; **fixed** legend overlapping `n = 152 (...)` annotation by moving the legend below the x-axis.
- `fig_02_collection_routes.png`: Checked both panels (Panel A label counts 33/29 for fact-check link n=62 and 1/89 for no-link n=90; Panel B provenance shares 97%/0%, 63%/0%, 74%/12% and route AUC = 0.987), title with n=152, legible >= 9 pt text, no overlap or clipping.
- `fig_03_taglish_metrics.png`: Checked all 4 models x 3 metrics (`Accuracy`, `F1 (not credible)`, `Weighted F1`) with 95% CIs matching `external_bootstrap_ci.json`, majority-class line at `0.776`, title with n=152, greyscale hatching, and rotated value labels with zero overlap.
- `fig_04_taglish_confusion_matrices.png`: Checked 2x2 grid with all 4 panels filled (`RoBERTa-Tagalog` [[31,3],[106,12]], `mBERT` [[32,2],[113,5]], `XLM-RoBERTa` [[33,1],[111,7]], `TF-IDF baseline` [[30,4],[108,10]]), matching `external_metrics.json`, short title with n=152, legible white/black cell text, zero clipping.
- `fig_05_taglish_by_length.png`: Checked all 3 transformer curves across all 4 word-count bins (`<20` n=15, `20-39` n=86, `40-99` n=50, `100+` n=1), distinct colours/markers/linestyles, title with n=152, no overlapping legend or clipped labels.
- `fig_06_m1_m3_importance.png`: Checked both panels (`M1` AUC=0.627, 8 features; `M3` AUC=0.903, 10 features), positive/negative bars with hatching, 95% CIs, and aligned odds ratios matching `ranking.json`; **fixed** x-ticks extending beneath the right-hand odds-ratio column by restricting ticks to the bar/CI range.
- `fig_07_ig_category_enrichment.png`: Checked all 11 word categories x 3 transformers with 95% CIs and `1.0` parity line matching `faithfulness.json`, title with n=220, distinct Okabe-Ito colours and hatches, legible labels with no clipping.
- `fig_08_ig_faithfulness_drops.png`: Checked 2x3 panel grid (Pred: Not cred. [0] n=199/214/213; Pred: Credible [1] n=21/6/7) across k=10/20/30% and 4 hatched series matching `faithfulness.json`, title with n=220, bottom legend with zero overlap.
- `fig_09_name_swap_flip_rates.png`: Checked 3 panels (`Overall` n=91, `Marcos` n=45, `Robredo` n=43) x 3 models x Mask/Swap bars with 95% CIs (including XLM-RoBERTa Robredo swap `0.21`) matching `faithfulness.json`, title with n=91 of 220, legible rotated values, no clipping.
- `fig_10_predictor_scorecard.png`: Checked Panel A (10 categories with Taglish n and 95% CIs) and Panel B (rank matrix matching `scorecard.json` for Taglish n=448, Train n=17,746, M1 n=152), title with n; **fixed** Panel A lower-right legend overlapping `Hearsay attr. (26)` error bar by placing the legend below Panel A.
- `fig_11_taglish_roc_curves.png`: Checked all 4 ROC curves (`RoBERTa-Tagalog` 0.647, `mBERT` 0.678, `XLM-RoBERTa` 0.633, `TF-IDF baseline` 0.501) and 95% CIs in legend matching `auc_report.json`, title with n=152, distinct linestyles; **fixed** chance diagonal style to thin solid grey so it does not match TF-IDF's dotted style.
- `fig_12_taglish_ig_top_words.png`: Skipped cleanly (not generated; `results/taglish/ig_predictors/` does not exist in repo; rendering verified on synthetic dummy data in `test_paper_figures.py`).
- `fig_13_internal_name_swap.png`: Skipped cleanly (not generated; `results/name_audit/` does not exist in repo; rendering verified on synthetic dummy data in `test_paper_figures.py`).

## Regenerated `src/make_figures.py` Taglish Figures (`results/taglish/figures/`)

- `results/taglish/figures/fig_b_confusion_matrices.png`: Checked all 4 panels filled (`RoBERTa-Tagalog`, `mBERT`, `XLM-RoBERTa`, `TF-IDF baseline`), title `Taglish test set: confusion matrices (cell = count and share of true class, n = 152)`, counts equal to `results/taglish/<model>/external_metrics.json`; **fixed** `src/make_figures.py` `fig_b()` reading leftover `baseline-tfidf/test_predictions.csv` instead of Taglish `external_metrics.json`.
- `results/taglish/figures/fig_f_length_distribution.png`: Checked unchanged cleaned training corpus (`n=16283`/`9069`, medians `335`/`179`) vs. screened posts (`n=715`, median `33`), legible, no clipping.
- `results/taglish/figures/fig_g_taglish_metrics.png`: Checked 4 models x 3 bars matching `external_bootstrap_ci.json`, title `Taglish test set (n = 152)`, legible, no clipping.
- `results/taglish/figures/fig_h_taglish_by_length.png`: Checked 3 transformer lines across 4 length bins (`n=15`, `86`, `50`, `1`), legible, no clipping.
- `results/taglish/figures/fig_j_confidence_taglish.png`: Checked both panels (`n=152` raw confidence); note pre-existing `src/make_figures.py` defect where the upper-right legend in the right panel partially covers the `98%` label above XLM-RoBERTa (left untouched in `src/make_figures.py` per task scope to fix only the broken Taglish confusion-matrix figure without altering other figures).
