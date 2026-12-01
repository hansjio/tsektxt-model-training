# Paper Figure Index

## One-Command Regeneration

Regenerate all paper figures (`PNG` at 300 dpi + `PDF` into `results/paper_figures/`):

```powershell
E:\repos\tsektxt-app\.venv\Scripts\python.exe figures_paper/make_paper_figures.py
```

Regenerate the threshold-free AUC report (`results/taglish/auc/auc_report.json` and `auc_report.md`):

```powershell
E:\repos\tsektxt-app\.venv\Scripts\python.exe figures_paper/auc_analysis.py
```

Regenerate the Taglish `src/make_figures.py` outputs (`results/taglish/figures/`):

```powershell
E:\repos\tsektxt-app\.venv\Scripts\python.exe src/make_figures.py --results results/taglish
```

---

## Complete Paper Figure Set (`results/paper_figures/`)

All figures below use one Okabe-Ito colour-blind-safe and greyscale-readable palette, >= 9 pt text at 6.5 inches wide, and positive class = not credible (`0 = not credible`, `1 = credible`).

| File (`results/paper_figures/`) | What it shows | Paper section | Saved result file(s) read | Regenerate command |
|---|---|---|---|---|
| `fig_01_candidate_funnel.png/.pdf` | Screening funnel from 895 merged candidates to 152 labelled Taglish test posts (`118` credible, `34` not credible) | Ch. III.B / Ch. IV.C | `data_report/out/candidate_funnel.json`, `results/taglish/taglish_test.report.json` | `python figures_paper/make_paper_figures.py` |
| `fig_02_collection_routes.png/.pdf` | Label counts and provenance confounding (`unknown` source type, Facebook share, missing 2026 engagement, route AUC = 0.987) across fact-check-link (`n=62`) vs. no-link (`n=90`) routes | Ch. IV.C (Table XV) & Ch. IV (Collection-Route Check) | `results/taglish/predictors/ranking.json` | `python figures_paper/make_paper_figures.py` |
| `fig_03_taglish_metrics.png/.pdf` | Taglish accuracy, not-credible F1, and weighted F1 with 95% bootstrap CIs for all 4 models plus the `0.776` majority-class line (`n=152`) | Ch. IV (Taglish Test Set Evaluation Results; Fig. 14) | `results/taglish/external_bootstrap_ci.json`, `results/taglish/predictors/ranking.json` | `python figures_paper/make_paper_figures.py` |
| `fig_04_taglish_confusion_matrices.png/.pdf` | 2x2 grid of Taglish confusion matrices for all 4 models (`n=152`, cell = count and row share) | Ch. IV (Taglish Test Set Evaluation Results; Fig. 15) | `results/taglish/<model>/external_metrics.json` (fallback `external_predictions.csv`) | `python figures_paper/make_paper_figures.py` |
| `fig_05_taglish_by_length.png/.pdf` | Taglish accuracy by post word-count bin (`<20`, `20-39`, `40-99`, `100+`; `n=152`) | Ch. IV (Taglish Test Set Evaluation Results) | `results/taglish/external_length_bins.json` | `python figures_paper/make_paper_figures.py` |
| `fig_06_m1_m3_importance.png/.pdf` | M1 (content) and M3 (content + source) permutation ROC AUC drop importance with 95% OOB bootstrap CIs and odds ratios (`n=152`) | Ch. IV (Predictor Ranking; Figs. 18-19, Table XXI) | `results/taglish/predictors/ranking.json` | `python figures_paper/make_paper_figures.py` |
| `fig_07_ig_category_enrichment.png/.pdf` | Integrated Gradients category attribution enrichment (`share of \|IG attr\| / share of words`, 95% CI) across 11 word categories (`n=220`) | Ch. IV.G (Taglish IG; Fig. 16) | `results/faithfulness/faithfulness.json` | `python figures_paper/make_paper_figures.py` |
| `fig_08_ig_faithfulness_drops.png/.pdf` | ERASER comprehensiveness and sufficiency probability drops (Top IG vs. Random, `k=10/20/30%`, 95% CI) split by predicted class (`n=220`) | Ch. IV.G (Taglish IG Faithfulness) | `results/faithfulness/faithfulness.json` | `python figures_paper/make_paper_figures.py` |
| `fig_09_name_swap_flip_rates.png/.pdf` | Counterfactual candidate-name mask and cyclic swap verdict flip rates with 95% CIs overall (`n=91`) and for Marcos (`n=45`) and Robredo (`n=43`) | Ch. IV.G (Name Mask and Swap; Table XVIII) | `results/faithfulness/faithfulness.json` | `python figures_paper/make_paper_figures.py` |
| `fig_10_predictor_scorecard.png/.pdf` | Merged predictor scorecard comparing frozen-model Taglish sensitivity (`n=448`) against formal-news training ranks (`n=17,746`) and M1 label ranks (`n=152`) | Ch. IV.G (Frozen Predictor Scorecard; Fig. 17, Table XIX) | `results/taglish/scorecard/scorecard.json` | `python figures_paper/make_paper_figures.py` |
| `fig_11_taglish_roc_curves.png/.pdf` | Taglish ROC curves (`P(not credible) = 1 - prob_credible`) for all 4 models with ROC AUC and 95% CI in legend (`n=152`) | Ch. IV (Taglish Test Set Evaluation Results — Threshold-Free AUC) | `<predictions-dir>/<model>/external_predictions.csv`, `results/taglish/auc/auc_report.json` | `python figures_paper/make_paper_figures.py` |
| `fig_12_taglish_ig_top_words.png/.pdf` *(optional)* | Top IG words toward not credible per model on Taglish (skipped with printed note if `results/taglish/ig_predictors/` is absent) | Ch. IV.G (IG Top-Word Block) | `results/taglish/ig_predictors/ig_top_tokens.json` | `python figures_paper/make_paper_figures.py` |
| `fig_13_internal_name_swap.png/.pdf` *(optional)* | Internal formal-news test set candidate-name mask/swap/control flip rates (skipped with printed note if `results/name_audit/` is absent) | Ch. IV.G (Internal Subgroup / Name-Audit Context) | `results/name_audit/perturbation_audit.json` | `python figures_paper/make_paper_figures.py` |

---

## Companion Existing Figures (Internal, Corpus & Pipeline Outputs)

| Location | Figures | Paper section | Source | Regenerate command |
|---|---|---|---|---|
| `results/figures/` | `loss_curves`, `fig_a_internal_metrics`, `fig_b_confusion_matrices`, `fig_c_leakage_probe`, `fig_d_confidence_internal`, `fig_e_accuracy_vs_words_kept`, `fig_f_length_distribution` (Fig. 12), `fig_i_ig_top_words`, `fig_k_reliability`, `fig_l_language_mix` | Ch. III & Ch. IV.A-F | `results/*.json`, `results/<model>/test_predictions.csv` | `python src/make_figures.py` (see `results/figures/README.md`) |
| `results/taglish/figures/` | `fig_b_confusion_matrices` (fixed all-4-panel Taglish CMs), `fig_f_length_distribution`, `fig_g_taglish_metrics`, `fig_h_taglish_by_length`, `fig_j_confidence_taglish` | Pipeline step 7 outputs | `results/taglish/*` | `python src/make_figures.py --results results/taglish` |
| `data_report/figures/` | `fig_training_funnel`, `fig_collected_timeline`, `fig_collected_engagement`, `fig_collection_routes` (n=448, Fig. 13), `fig_name_base_rates` | Ch. III.B & Ch. IV.C | `data_report/out/*.json` | `python data_report/build_report.py` |
