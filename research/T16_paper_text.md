# Determining the Top Predictors of Taglish Election Misinformation

*(Full manuscript title unchanged from `research/T04_paper_draft.md`: "Determining the Top Predictors of Taglish Election Misinformation Through a Comparative Detection and Corpus Analysis Using RoBERTa-Tagalog, mBERT, and XLM-RoBERTa".)*

---

## (A) Chapter III Method Additions

### 1. Candidate Selection and Taglish Labeling Procedure

To test whether models trained on formal Philippine news transfer to 2022 social-media posts, candidate posts from February 8 to May 9, 2022 were merged, deduplicated, and screened (`895` merged candidates, `834` with post text, `718` usable after screening). Applying the pre-specified eligibility rules (`screen != drop`, `language_check != english`, at least `10` whitespace words, and an `http` URL) yielded `448` eligible posts (`98` with a fact-check link and `350` without). A stratified priority batch alternated the two strata (seed `42`) into `220` core posts (`98` with a fact-check link, `122` without) and `228` spares.

The 152 Taglish test labels were produced by an AI agent (model recorded as "Gemini 4 Hydrogen (High)", run in Google Antigravity, 2026-12-01/02), each from an evidence page it opened in that run (fact-check, news or official source, never the post itself) with an exact quote of 15 words or fewer; rows without opened evidence were skipped; blocked pages were reached only through web.archive.org copies or republished versions, never by bypassing bot checks. Lead checks confirmed that all `0`/`1` rows met the rule and that `19` of `20` sampled quotes matched the live page, while `1` could not be loaded. Human verification of the labels is planned and not yet done; no human labels exist yet, so AI-human agreement is not reported (`agreement.json` records `status = "no_human_files"`, `n = 0`).

From `668` AI-labeled rows spanning `448` unique post IDs, `31` appended fact-checker editorial or translation passages were stripped before model evaluation, `291` AI-skipped or unlabeled rows were removed, and `5` excluded batch orders were dropped (`27`, `111`, `121`, `165`, `177`). The resulting test set contained `152` usable posts (`34` not credible, coded `0` in `taglish_test.csv` and `y = 1` in predictor modeling; `118` credible, coded `1` in `taglish_test.csv` and `y = 0` in predictor modeling), passing the pre-set sample-size guard (`>= 100` total and `>= 30` per class).

### 2. Out-of-Domain Evaluation and Statistical Comparisons

The three frozen single-seed (`42`) transformers (`RoBERTa-Tagalog`, `mBERT`, and `XLM-RoBERTa`, `max_length = 128` tokens) and a `128`-word `1–2`-gram TF-IDF plus logistic regression baseline were evaluated without retraining or threshold tuning on the `152` Taglish posts, with `not_credible` as the positive class. Uncertainty was quantified using `2,000` paired bootstrap resamples (`seed = 42`) for accuracy, not-credible F1, weighted F1, and pairwise accuracy differences. Pairwise differences in error rates were tested with exact two-sided McNemar tests, applying Holm correction across the `3` transformer pairs and reporting baseline comparisons descriptively without correction. Predictions were also broken down into `4` fixed word-count bins (`<20`, `20–39`, `40–99`, and `100+` words) with 95% Wilson CIs. Post-hoc confidence calibration used temperature scalars ($T$) fitted earlier on the internal validation split (`n = 3,803`) without refitting on Taglish.

### 3. Pre-Specified Predictor Features and Ranking

Pre-specified post features were frozen on 2026-12-01 (`predictors/FEATURES.md`) and extracted via `src/build_features.py` while strictly excluding `NEVER_FEATURES` (fact-check links, verdicts, ratings, annotator hints/notes, `label_source`, `screen`, `collector`, and `post_id`):
- **Content (`8` features):** `log_words`, `has_exclaim`, `has_question`, `caps_word_ratio`, `has_hearsay`, `mentions_politician`, `tl_ratio`, and `has_url` (Hoy & Koulouri, 2025).
- **Engagement (`3` features, captured in 2026):** `reactions_log1p`, `shares_log1p`, and `comments_log1p` on complete cases (Shu et al., 2019).
- **Source (`2` features):** `platform` and `source_type`, with blanks mapped to `unknown` and levels below `5` rows in a training fold collapsed to `other` (Verma, 2026).
- **Model score (`1` feature per model):** each frozen transformer's `P(not credible)`.

Targeting $y = 1$ (*not credible*), unweighted L2 logistic regression fitted **M1** (content), **M2** (content + engagement), **M3** (content + source), and **M4** (content + one model score), plus matched M2-subset comparisons. Standardization and median imputation of `tl_ratio` occurred inside training folds only. Regularization $C \in \{0.01, 0.03, 0.1, 0.3, 1.0, 3.0\}$ was selected by inner `5`-fold CV on log loss inside `20`-times repeated stratified `5`-fold outer CV (`seed = 42`; Vabalas et al., 2019). Feature importance ranked predictors by mean outer-fold ROC AUC drop under permutation (grouping dummy columns), with `500` out-of-bag bootstraps for 95% CIs, top-`5` selection share, and standardized odds ratios (Fisher et al., 2019; Debeer & Strobl, 2020). Block significance used `1,000` label-shuffle permutations for M1–M3, guarded by `n >= 100` and `>= 30` rows in the smaller class (with a small-class warning below `40`). A collection-route check evaluated block ROC AUCs predicting whether a post came from the fact-check link route vs. the no-link route and attempted within-route M1 where sample guards permitted.

### 4. Model-Side Audits: Integrated Gradients, Name Swap, Scorecard, and Subgroups

Four frozen-model audits examined what drives model verdicts rather than factual truth:
1. **Integrated Gradients (IG) faithfulness and categories:** On the `220` core Taglish posts (after removing `31` fact-checker passages across `28` posts), Captum IG used a padding baseline (`100` to `800` adaptive steps, completeness tolerance `0.05`, `max_length = 128`) targeting $\text{logit}(\text{not credible}) - \text{logit}(\text{credible})$. Faithfulness measured ERASER comprehensiveness and sufficiency drops at `k = 10%`, `20%`, and `30%` top tokens vs. `5` random-token baselines (`seed = 42`, `1,000` bootstraps; DeYoung et al., 2020). Category enrichment computed share of $|\text{attribution}|$ divided by share of words across `11` categories (`candidate_names`, `election_terms`, `news_outlets`, `hearsay_attribution`, `accusation_verdict`, `numbers_dates`, `emphasis`, `links_tags`, `english_function`, `tagalog_function`, and `other`).
2. **Counterfactual candidate-name mask and swap:** Capitalized and all-caps whole-word aliases for `8` candidates (`marcos`, `robredo`, `duterte`, `pacquiao`, `moreno`, `lacson`, `sotto`, `pangilinan`, matching *Sara* only before *Duterte*) inside the `128`-token window were either masked to `kandidato` or cyclically swapped to the next candidate (`91` matched posts; `1,000` bootstraps; Zhu et al., 2022).
3. **Frozen predictor scorecard:** Across all `448` Taglish posts (after removing `31` passages across `28` posts), `10` content categories were removed or normalized (`emphasis`) and compared against `5`-repeat non-category word controls by excess mean $|\Delta P(\text{NC})|$. Categories with `n >= 30` were ranked per model and combined via median consensus rank, testing cross-model concordance with Kendall's $W$ and pairwise Spearman $\rho$. Line C separately measured `5`-fold CV L2 logistic regression importance predicting source-based labels on the `17,746` formal-news training articles.
4. **Internal subgroup analysis:** Saved predictions on the internal formal-news test set (`n = 3,803`) were stratified by `tl_ratio`, candidate mentions (`n >= 30`), word-count quartiles, and true class (`1,000` paired bootstraps, `seed = 42`), alongside a name-bias comparison of predicted vs. true not-credible shares per candidate.

---

## (B) Chapter IV Results

### 1. Internal Formal-News Context and Shortcut Evidence

After text repair (`21,088` rows modified) and deduplication (`46` rows dropped), the internal formal-news corpus contained `25,352` articles (`16,283` credible, `9,069` not credible, not-credible share `0.3577`), split `70/15/15` into `17,746` training, `3,803` validation, and `3,803` test articles. Lingua language identification classified `21,295` training-corpus articles (`84.00%`) as English, `2,622` as Tagalog, and `1,435` as mixed. Internal articles had a median length of `271` words (`335` credible vs. `179` not credible), compared with the `34`-word median of the `448` eligible social-media posts.

[Figure: data_report/figures/fig_training_funnel.png]
**Figure 1.** Primary formal-news corpus cleaning and split funnel.

[Figure: results/figures/fig_l_language_mix.png]
**Figure 2.** Language distribution of the cleaned formal-news corpus.

[Figure: results/taglish/figures/fig_f_length_distribution.png]
**Figure 3.** Word-count distributions of formal-news articles vs. collected social posts.

[Figure: results/figures/loss_curves.png]
**Figure 4.** Training and validation loss curves for the three fine-tuned transformers.

Table 1 reports internal test performance (`n = 3,803`). All three transformers and the `128`-word TF-IDF baseline achieved `0.9258`–`0.9450` accuracy, while full-text TF-IDF reached `0.9508` (`95.08%`). RoBERTa-Tagalog (`0.9450`) and XLM-RoBERTa (`0.9427`) were statistically tied on the internal test set (McNemar `p = 0.5499`, Holm-adjusted `p = 0.5499`; paired bootstrap difference `+0.0024`, 95% CI `[-0.0045, +0.0092]`).

**Table 1.** Internal formal-news test set performance (`n = 3,803`; positive class = not credible).

| Model | Accuracy [95% CI] | Prec. (NC) | Rec. (NC) | F1 (NC) | Macro F1 | Weighted F1 [95% CI] |
|---|---|---|---|---|---|---|
| RoBERTa-Tagalog | `0.9450` [`0.9377, 0.9519`] | `0.9103` | `0.9390` | `0.9244` | `0.9406` | `0.9452` [`0.9379, 0.9521`] |
| XLM-RoBERTa | `0.9427` [`0.9350, 0.9500`] | `0.9150` | `0.9258` | `0.9204` | `0.9378` | `0.9428` [`0.9350, 0.9501`] |
| mBERT | `0.9301` [`0.9219, 0.9379`] | `0.8810` | `0.9302` | `0.9049` | `0.9248` | `0.9305` [`0.9224, 0.9383`] |
| TF-IDF (128w) | `0.9258` [`0.9172, 0.9345`] | `0.8739` | `0.9265` | `0.8994` | `0.9204` | `0.9263` [`0.9177, 0.9348`] |
| TF-IDF (full text) | `0.9508` | `0.9099` | `0.9574` | `0.9330` | `0.9471` | `0.9511` |

[Figure: results/figures/fig_a_internal_metrics.png]
**Figure 5.** Internal test set accuracy and weighted F1 with 95% bootstrap CIs.

[Figure: results/figures/fig_b_confusion_matrices.png]
**Figure 6.** Confusion matrices on the internal formal-news test set.

Diagnostic probes showed why high internal accuracy did not guarantee social-media transfer. First, a linear leakage probe trained only on `12`-word edge excerpts predicted internal source labels well above the `0.6421` majority rate (`0.8188` accuracy for the first `12` words, `0.8307` for the last `12` words, `0.9479` for full text). Second, truncating internal test articles at inference time from full text to `15` words reduced accuracy from `0.9450` to `0.6876` (RoBERTa-Tagalog), `0.9301` to `0.7131` (mBERT), and `0.9427` to `0.6976` (XLM-RoBERTa), causing `0.4537`, `0.4091`, and `0.4390` of credible articles to be misclassified as not credible. Third, raw softmax outputs were highly overconfident on internal errors (`0.9730`, `0.8816`, and `0.9844` median wrong confidence), which validation temperature scaling ($T = 1.9681$, `1.3610`, and `1.8441`) lowered to `0.8607`, `0.8138`, and `0.9044` while reducing 15-bin ECE (`0.0398 -> 0.0200`, `0.0265 -> 0.0160`, and `0.0444 -> 0.0165`) with predictions `100%` unchanged.

[Figure: results/figures/fig_c_leakage_probe.png]
**Figure 7.** Leakage probe accuracy using 12-word edge fragments vs. full text.

[Figure: results/figures/fig_e_accuracy_vs_words_kept.png]
**Figure 8.** Internal test accuracy across truncated input lengths.

[Figure: results/figures/fig_d_confidence_internal.png]
**Figure 9.** Internal error confidence before and after temperature scaling.

[Figure: results/figures/fig_k_reliability.png]
**Figure 10.** Internal test reliability diagrams before and after temperature scaling.

### 2. Taglish Test Corpus and Agreement Status

[Figure: data_report/figures/fig_candidate_funnel.png]
**Figure 11.** Taglish candidate screening and batch-selection funnel.

[Figure: data_report/figures/fig_collected_timeline.png]
**Figure 12.** Weekly distribution of collected candidate posts during the 2022 election window.

[Figure: data_report/figures/fig_collection_routes.png]
**Figure 13.** Comparison of the fact-check link and no-link collection routes.

[Figure: data_report/figures/fig_collected_engagement.png]
**Figure 14.** Surviving 2026 engagement counts by platform among collected posts.

Table 2 summarizes the `152` usable AI-labeled Taglish test posts. Credible posts formed the majority (`118/152`, `0.7763`), and `34` posts (`0.2237`) were not credible. Class balance differed sharply across the two collection routes (`62` with a fact-check link vs. `90` without). Human verification has not yet been completed (`0` human files), so Cohen's $\kappa$ is not reported.

**Table 2.** Taglish test corpus composition (`n = 152`) and AI-human agreement status.

| Metric | Overall | Fact-Check Route | No-Link Route |
|---|---|---|---|
| Eligible / core / usable test ($n$) | `448` / `220` / `152` | `98` / `98` / `62` | `350` / `122` / `90` |
| Credible / Not credible | `118` / `34` | `29` / `33` | `89` / `1` |
| Share not credible | `0.2237` | `0.5323` (`53.2%`) | `0.0111` (`1.1%`) |
| AI-human Cohen's $\kappa$ | Not reported (`n = 0`) | Not reported (`n = 0`) | Not reported (`n = 0`) |

### 3. Model Performance on the Taglish Test Set

On the `152` Taglish posts, all three frozen transformers and the TF-IDF baseline collapsed toward predicting nearly every post as not credible (Table 3). Recall for `not_credible` was high (`0.8824` to `0.9706`), but precision was near the `0.2237` base rate (`0.2174` to `0.2292`), and `0.8983` (`106/118`, RoBERTa-Tagalog), `0.9576` (`113/118`, mBERT), `0.9407` (`111/118`, XLM-RoBERTa), and `108/118` (TF-IDF) of credible posts were misclassified as not credible. Overall accuracy ranged from `0.2434` to `0.2829`, far below the `0.7763` (`118/152`) majority-class rate.

**Table 3.** Taglish test set classification metrics (`n = 152`; positive class = not credible).

| Model | Accuracy [95% CI] | Prec. (NC) | Rec. (NC) | F1 (NC) [95% CI] | Macro F1 | Weighted F1 [95% CI] | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|---|---|
| RoBERTa-Tagalog | `0.2829` [`0.2105, 0.3553`] | `0.2263` | `0.9118` | `0.3626` [`0.2675, 0.4481`] | `0.2715` | `0.2212` [`0.1458, 0.2960`] | `[[12, 106], [3, 31]]` |
| mBERT | `0.2434` [`0.1776, 0.3158`] | `0.2207` | `0.9412` | `0.3575` [`0.2659, 0.4421`] | `0.2188` | `0.1421` [`0.0817, 0.2123`] | `[[5, 113], [2, 32]]` |
| XLM-RoBERTa | `0.2632` [`0.1974, 0.3291`] | `0.2292` | `0.9706` | `0.3708` [`0.2771, 0.4550`] | `0.2409` | `0.1692` [`0.0986, 0.2410`] | `[[7, 111], [1, 33]]` |
| TF-IDF + LogReg | `0.2632` [`0.1974, 0.3355`] | `0.2174` | `0.8824` | `0.3488` [`0.2576, 0.4358`] | `0.2502` | `0.1957` [`0.1243, 0.2697`] | `[[10, 108], [4, 30]]` |

Pairwise McNemar tests and paired bootstrap accuracy differences showed no statistically significant difference between any pair of models on the Taglish set (Table 4). After Holm adjustment across the three transformer comparisons, `p_holm` was `0.5387` (`RoBERTa-Tagalog` vs. `mBERT`) and `1.0000` for the other two pairs, and all six bootstrap CIs included zero.

**Table 4.** Pairwise McNemar tests and paired bootstrap accuracy differences on Taglish (`n = 152`).

| Pair | $b$ / $c$ | Raw McNemar $p$ | Holm-adj. $p$ | Paired Acc. Diff [95% CI] |
|---|---|---|---|---|
| RoBERTa-Tagalog vs. mBERT | `10` / `4` | `0.1796` | `0.5387` | `+0.0388` [`-0.0066, +0.0855`] |
| RoBERTa-Tagalog vs. XLM-RoBERTa | `9` / `6` | `0.6072` | `1.0000` | `+0.0201` [`-0.0263, +0.0724`] |
| mBERT vs. XLM-RoBERTa | `4` / `7` | `0.5488` | `1.0000` | `-0.0187` [`-0.0592, +0.0263`] |
| RoBERTa-Tagalog vs. TF-IDF | `16` / `13` | `0.7103` | — (uncorrected) | `+0.0201` [`-0.0461, +0.0855`] |
| mBERT vs. TF-IDF | `8` / `11` | `0.6476` | — (uncorrected) | `-0.0188` [`-0.0724, +0.0395`] |
| XLM-RoBERTa vs. TF-IDF | `11` / `11` | `1.0000` | — (uncorrected) | `-0.0000` [`-0.0592, +0.0592`] |

Across word-length bins, low accuracy persisted for every length range (`under_20_words`, `n = 15`: `0.4667` RoBERTa-Tagalog, `0.4667` mBERT, `0.6000` XLM-R, where `6/6` credible posts were called not credible; `20_to_39_words`, `n = 86`: `0.2907`, `0.2093`, `0.2326`; `40_to_99_words`, `n = 50`: `0.2200`, `0.2400`, `0.2200`; `100_plus_words`, `n = 1`: `0.0000`). Errors were also accompanied by extreme confidence: raw median confidence on wrong predictions was `0.9983` (`109` errors, `82` at `>= 0.99`) for RoBERTa-Tagalog, `0.9896` (`115` errors, `54` at `>= 0.99`) for mBERT, and `0.9965` (`112` errors, `86` at `>= 0.99`) for XLM-RoBERTa. Applying the internal temperature scalars removed predictions `>= 0.99` (`0` errors `>= 0.99`), yet median wrong confidence remained `0.9621`, `0.9659`, and `0.9551`. Taken together with the `12`-word leakage probe and `15`-word truncation drop, these results point to severe domain shift from formal English/Tagalog news—where labels reflect publishing outlet style—to short Taglish social-media posts.

[Figure: results/taglish/figures/fig_g_taglish_metrics.png]
**Figure 15.** Taglish test set accuracy, not-credible F1, and weighted F1 with 95% bootstrap CIs.

[Figure: results/taglish/figures/fig_b_confusion_matrices.png]
**Figure 16.** Taglish test set confusion matrices across models.

[Figure: results/taglish/figures/fig_h_taglish_by_length.png]
**Figure 17.** Taglish accuracy across post word-count bins.

[Figure: results/taglish/figures/fig_j_confidence_taglish.png]
**Figure 18.** Taglish error confidence before and after temperature scaling.

### 4. Predictor Ranking and Collection-Route Check

Table 5 summarizes nested CV performance across the pre-specified predictor blocks (`n = 152`, `34` not credible, `118` credible). Content features alone (**M1**) achieved ROC AUC `0.6270` (`Brier = 0.1736`, `Log Loss = 0.5347`, `Accuracy = 0.7724` vs. majority `0.7763`), which exceeded chance in the `1,000`-permutation label-shuffle test (`p = 0.0480`, `47` null AUCs `>= 0.6270`) but remained weak. Adding each frozen transformer's score (**M4**) added no predictive power over content alone: every M4 minus M1 bootstrap 95% CI included zero (`-0.0588` to `+0.0211` for RoBERTa-Tagalog, `-0.0558` to `+0.0332` for mBERT, and `-0.0613` to `+0.0155` for XLM-RoBERTa). **M2** (content + engagement) and all M2-subset comparisons could not be tested because only `95` rows had complete engagement data with `14` not-credible cases, failing the pre-set guard (`n >= 100` and smaller class `>= 30`).

**Table 5.** Nested CV predictor model summary (`n = 152` where fitted; `20 x 5`-fold outer CV).

| Model Block | Status | $n$ (NC / Cred.) | ROC AUC | Brier | Log Loss | Acc. | Shuffle $p$ | Diff vs. M1 [95% Boot CI] |
|---|---|---|---|---|---|---|---|---|
| M1: Content | Fitted | `152` (`34` / `118`) | `0.6270` | `0.1736` | `0.5347` | `0.7724` | `0.0480` | — |
| M2: Content + Engagement | Not enough data | `95` (`14` / `81`) | — | — | — | — | — | — |
| M3: Content + Source | Fitted | `152` (`34` / `118`) | `0.9035` | `0.0977` | `0.3250` | `0.8527` | `0.0010` | `+0.2953` [`+0.1606, +0.4486`] |
| M4: Content + RoBERTa-Tagalog | Fitted | `152` (`34` / `118`) | `0.6262` | `0.1748` | `0.5396` | `0.7714` | — | `-0.0080` [`-0.0588, +0.0211`] |
| M4: Content + mBERT | Fitted | `152` (`34` / `118`) | `0.6243` | `0.1742` | `0.5472` | `0.7714` | — | `-0.0035` [`-0.0558, +0.0332`] |
| M4: Content + XLM-RoBERTa | Fitted | `152` (`34` / `118`) | `0.6288` | `0.1723` | `0.5293` | `0.7751` | — | `-0.0124` [`-0.0613, +0.0155`] |

Table 6 gives the feature rankings and odds ratios for M1 and M3. In M1, `tl_ratio` (higher Tagalog function-word share) and `has_url` (presence of an external URL in the text) were the top two features, and they were the only content features whose odds-ratio 95% CIs excluded `1` (`tl_ratio` OR `0.818` [`0.454, 0.979`] per 1 SD; `has_url` OR `0.493` [`0.015, 0.770`] for `1` vs. `0`). Only `has_url` also had a permutation AUC-drop 95% CI excluding `0` (`+0.0622` [`+0.0031, +0.1256`], top-`5` share `99.2%`). All remaining content features (`has_question`, `has_hearsay`, `log_words`, `has_exclaim`, `mentions_politician`, `caps_word_ratio`) had both AUC-drop CIs spanning `0` and odds-ratio CIs spanning `1`.

**Table 6.** Predictor importance rankings and odds ratios in M1 and M3 (`n = 152`, `34` not credible).

| Model | Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|---|
| M1 | `1` | `tl_ratio` | `+0.0831` [`-0.0558, +0.1690`] | `91.0%` | `0.818` [`0.454, 0.979`] (per 1 SD; CI excludes 1) |
| M1 | `2` | `has_url` | `+0.0622` [`+0.0031, +0.1256`] | `99.2%` | `0.493` [`0.015, 0.770`] (`1` vs. `0`; CI excludes 1) |
| M1 | `3` | `has_question` | `+0.0273` [`-0.0398, +0.0812`] | `78.2%` | `1.423` [`0.769, 4.992`] (`1` vs. `0`) |
| M1 | `4` | `has_hearsay` | `+0.0231` [`-0.0298, +0.0670`] | `82.0%` | `0.695` [`0.028, 1.363`] (`1` vs. `0`) |
| M1 | `5` | `log_words` | `+0.0042` [`-0.0864, +0.0638`] | `58.6%` | `0.909` [`0.592, 1.147`] (per 1 SD) |
| M1 | `6` | `has_exclaim` | `-0.0105` [`-0.0782, +0.0250`] | `36.8%` | `1.099` [`0.337, 3.355`] (`1` vs. `0`) |
| M1 | `7` | `mentions_politician` | `-0.0151` [`-0.0895, +0.0211`] | `27.4%` | `0.996` [`0.515, 1.888`] (`1` vs. `0`) |
| M1 | `8` | `caps_word_ratio` | `-0.0227` [`-0.1009, +0.0329`] | `26.8%` | `1.076` [`0.666, 1.624`] (per 1 SD) |
| M3 | `1` | `source_type` | `+0.2743` [`+0.1531, +0.4302`] | `100.0%` | vs. `unknown`: `news_outlet` `0.02` [`0.00, 0.12`]; `ordinary_user` `0.07` [`0.01, 0.25`]; `other` `0.08` [`0.01, 0.24`]; `politician_or_official` `0.05` [`0.00, 0.19`]; `public_figure_or_influencer` `0.05` [`0.00, 0.19`]; `page_or_group` n/a |
| M3 | `2` | `has_url` | `+0.0230` [`+0.0000, +0.0525`] | `90.2%` | `0.075` [`0.014, 0.230`] (`1` vs. `0`; CI excludes 1) |
| M3 | `3` | `has_question` | `+0.0086` [`-0.0241, +0.0369`] | `55.8%` | `3.071` [`0.709, 24.058`] (`1` vs. `0`) |
| M3 | `4` | `platform` | `+0.0061` [`-0.0178, +0.0487`] | `49.4%` | `facebook` vs. `x`: `2.14` [`0.56, 10.57`] |

*(M3 ranks `5–10`—`log_words` `+0.0016`, `tl_ratio` `+0.0015`, `has_exclaim` `+0.0009`, `caps_word_ratio` `+0.0004`, `mentions_politician` `-0.0025`, and `has_hearsay` `-0.0028`—all had AUC-drop CIs spanning `0` and odds-ratio CIs spanning `1`.)*

Adding source features (**M3**) raised ROC AUC from `0.6270` to `0.9035` (`p = 0.0010`), driven by `source_type` (AUC drop `+0.2743` [`+0.1531, +0.4302`]). However, the collection-route check (Table 7) shows why `source_type` cannot be called an independent predictor of misinformation: labels closely follow how posts were found. In the `with_factcheck_link` route (`n = 62`), `33` posts (`53.2%`) were not credible, `60` had `source_type = unknown`, `39` were from Facebook and `23` from X, and `46` were missing engagement. In the `without_factcheck_link` route (`n = 90`), only `1` post (`1.1%`) was not credible, `0` had `source_type = unknown` (`53` `news_outlet`, `15` `ordinary_user`, `14` `public_figure_or_influencer`, `6` `politician_or_official`, `2` `page_or_group`), all `90` were from X, and `11` were missing engagement. Source features alone predicted collection route with ROC AUC `0.9871` (`content+source` `0.9945`, vs. `content` `0.5879`). Within-route M1 could not run under the sample guard (`62` rows with `29` credible in the fact-check route; `90` rows with `1` not credible in the no-link route). Thus, `source_type` is partly part of the label and collection definition rather than an independent predictor of misinformation.

**Table 7.** Collection-route check on the `152` labeled Taglish posts.

| Check | Route ROC AUC | Fact-Check Route (`n = 62`) | No-Link Route (`n = 90`) |
|---|---|---|---|
| Label counts (Credible / Not credible) | — | `29` / `33` (`53.2%` NC) | `89` / `1` (`1.1%` NC) |
| Platform (Facebook / X) | — | `39` / `23` | `0` / `90` |
| `source_type = unknown` / Missing any engagement | — | `60` / `46` | `0` / `11` |
| Content block route AUC | `0.5879` | — | — |
| Source block route AUC | `0.9871` | — | — |
| Content + Source route AUC | `0.9945` | — | — |
| Within-route M1 ROC AUC | — | Not enough data (`29 < 30`) | Not enough data (`1 < 30`) |

[Figure: results/taglish/predictors/fig_M1_content.png]
**Figure 19.** M1 (content) permutation importance and odds ratios.

[Figure: results/taglish/predictors/fig_M3_content_source.png]
**Figure 20.** M3 (content + source) permutation importance and odds ratios.

[Figure: results/taglish/predictors/fig_M4_content_roberta-tagalog.png]
**Figure 21.** M4 (content + RoBERTa-Tagalog score) permutation importance and odds ratios.

[Figure: results/taglish/predictors/fig_M4_content_mbert.png]
**Figure 22.** M4 (content + mBERT score) permutation importance and odds ratios.

[Figure: results/taglish/predictors/fig_M4_content_xlmr.png]
**Figure 23.** M4 (content + XLM-RoBERTa score) permutation importance and odds ratios.

### 5. Model-Side Audits: IG Faithfulness, Category Enrichment, Name Swap, Scorecard, and Subgroups

On the `220` core Taglish posts, IG completeness error stayed within `0.05` for `220/220` posts in RoBERTa-Tagalog and mBERT and `218/220` in XLM-RoBERTa (`2` unconverged). Because the frozen models predicted not credible on `199/220` (RoBERTa-Tagalog), `214/220` (mBERT), and `213/220` (XLM-RoBERTa) posts, Table 8 reports faithfulness separately for predicted-not-credible and predicted-credible posts. On predicted-not-credible posts, masking top IG words lowered `P(NC)` more than masking random words at `k = 10%`, `20%`, and `30%` for RoBERTa-Tagalog (`+0.036`, `+0.054`, `+0.065`) and mBERT (`+0.029`, `+0.033`, `+0.037`), and at `k = 20%` and `30%` for XLM-RoBERTa (`+0.021`, `+0.018`), with negative sufficiency differences showing that top words retained `P(NC)` better than random words. Drops were much larger on the small predicted-credible sets (`n = 21`, `6`, `7`).

**Table 8.** Integrated Gradients faithfulness on core Taglish posts (`n = 220`, top words vs. random baseline).

| Model | Pred. Group ($n$) | $k$ | Comp. Top Drop [95% CI] | Comp. Paired Diff (Top − Rand) [95% CI] | Suff. Paired Diff (Top − Rand) [95% CI] |
|---|---|---|---|---|---|
| RoBERTa-Tagalog | Not Credible (`199`) | `10%` | `0.040` [`0.019, 0.065`] | `+0.036` [`+0.014, +0.062`] | `-0.020` [`-0.027, -0.014`] |
| RoBERTa-Tagalog | Not Credible (`199`) | `20%` | `0.060` [`0.032, 0.091`] | `+0.054` [`+0.026, +0.085`] | `-0.021` [`-0.028, -0.014`] |
| RoBERTa-Tagalog | Not Credible (`199`) | `30%` | `0.076` [`0.044, 0.112`] | `+0.065` [`+0.036, +0.098`] | `-0.019` [`-0.028, -0.010`] |
| mBERT | Not Credible (`214`) | `10%` | `0.030` [`0.014, 0.049`] | `+0.029` [`+0.016, +0.045`] | `-0.025` [`-0.036, -0.014`] |
| mBERT | Not Credible (`214`) | `20%` | `0.034` [`0.018, 0.054`] | `+0.033` [`+0.018, +0.050`] | `-0.019` [`-0.027, -0.011`] |
| mBERT | Not Credible (`214`) | `30%` | `0.035` [`0.019, 0.052`] | `+0.037` [`+0.025, +0.052`] | `-0.021` [`-0.030, -0.014`] |
| XLM-RoBERTa | Not Credible (`213`) | `10%` | `0.009` [`0.001, 0.020`] | `+0.006` [`-0.003, +0.017`] | `-0.009` [`-0.012, -0.006`] |
| XLM-RoBERTa | Not Credible (`213`) | `20%` | `0.024` [`0.009, 0.044`] | `+0.021` [`+0.007, +0.041`] | `-0.003` [`-0.006, -0.000`] |
| XLM-RoBERTa | Not Credible (`213`) | `30%` | `0.025` [`0.011, 0.043`] | `+0.018` [`+0.002, +0.038`] | `-0.005` [`-0.013, +0.005`] |
| RoBERTa-Tagalog | Credible (`21`) | `10%` | `0.409` [`0.249, 0.576`] | `+0.281` [`+0.121, +0.447`] | `-0.053` [`-0.134, +0.007`] |
| mBERT | Credible (`6`) | `10%` | `0.180` [`0.068, 0.271`] | `+0.136` [`+0.040, +0.228`] | `-0.262` [`-0.525, -0.010`] |
| XLM-RoBERTa | Credible (`7`) | `10%` | `0.622` [`0.298, 0.894`] | `+0.347` [`+0.131, +0.569`] | `-0.048` [`-0.263, +0.118`] |

[Figure: results/faithfulness/fig_faithfulness_drops.png]
**Figure 24.** Integrated Gradients comprehensiveness and sufficiency drops vs. random baselines.

Table 9 shows IG category enrichment (`share of |attribution| / share of words`). Across all three models, `links_tags` (`3.11`, `3.04`, `1.97`), `emphasis` (`1.79`, `2.29`, `1.60`), `candidate_names` (`1.55`, `1.72`, `1.93`), and `news_outlets` (`1.47`, `2.45`, `2.07`) received significantly more attribution per word than `1.0`, whereas `english_function` (`0.81`, `0.69`, `0.68`) and `tagalog_function` (`0.87`, `0.67`, `0.70`) were below `1.0`.

**Table 9.** Integrated Gradients category enrichment (`|attr|` share / word share [95% CI], `n = 220`).

| Category | RoBERTa-Tagalog | mBERT | XLM-RoBERTa |
|---|---|---|---|
| `links_tags` | `3.11` [`2.66, 3.63`] (`+0.9158`) | `3.04` [`2.60, 3.49`] (`+0.1134`) | `1.97` [`1.69, 2.26`] (`-0.0172`) |
| `emphasis` | `1.79` [`1.46, 2.15`] (`+0.2326`) | `2.29` [`1.51, 3.11`] (`-0.0460`) | `1.60` [`1.32, 1.89`] (`-0.0100`) |
| `candidate_names` | `1.55` [`1.31, 1.84`] (`+0.2221`) | `1.72` [`1.47, 1.96`] (`+0.0821`) | `1.93` [`1.52, 2.54`] (`-0.0108`) |
| `news_outlets` | `1.47` [`1.04, 2.02`] (`+0.1256`) | `2.45` [`1.71, 3.32`] (`+0.0040`) | `2.07` [`1.54, 2.67`] (`+0.0544`) |
| `election_terms` | `0.94` [`0.78, 1.10`] (`+0.0233`) | `1.33` [`1.08, 1.63`] (`+0.0439`) | `1.37` [`1.13, 1.64`] (`+0.0932`) |
| `numbers_dates` | `1.29` [`1.04, 1.62`] (`+0.1477`) | `1.34` [`1.05, 1.66`] (`+0.0031`) | `1.26` [`0.93, 1.77`] (`+0.0018`) |
| `hearsay_attribution` | `1.12` [`0.65, 1.54`] (`-0.1044`) | `0.71` [`0.40, 0.96`] (`+0.0343`) | `1.44` [`0.73, 2.37`] (`+0.0606`) |
| `accusation_verdict` | `0.61` [`0.45, 0.79`] (`+0.0908`) | `1.26` [`0.53, 2.10`] (`-0.0370`) | `0.60` [`0.39, 0.83`] (`+0.0661`) |
| `english_function` | `0.81` [`0.71, 0.93`] (`-0.0010`) | `0.69` [`0.59, 0.82`] (`+0.0171`) | `0.68` [`0.61, 0.78`] (`+0.0426`) |
| `tagalog_function` | `0.87` [`0.82, 0.92`] (`+0.1910`) | `0.67` [`0.63, 0.72`] (`+0.0307`) | `0.70` [`0.67, 0.74`] (`+0.0175`) |
| `other` | `0.93` [`0.90, 0.95`] (`+0.1107`) | `0.97` [`0.92, 1.02`] (`+0.0271`) | `1.03` [`1.00, 1.06`] (`+0.0458`) |

*(Parentheses show signed mean attribution toward not credible.)*

[Figure: results/faithfulness/fig_category_enrichment.png]
**Figure 25.** Integrated Gradients category enrichment across models on core Taglish posts.

[Figure: results/figures/fig_i_ig_top_words.png]
**Figure 26.** Top Integrated Gradients words attributed toward not credible on the internal sample.

In the counterfactual name mask/swap test (`91/220` core posts containing matched candidate names inside `128` tokens; Table 10), masking or swapping names caused modest overall flips in RoBERTa-Tagalog (`0.055` mask and swap) and mBERT (`0.011` mask and swap). In XLM-RoBERTa, however, cyclic swapping flipped `0.110` of all matched posts (`mean dP(NC) = -0.084`), driven by Robredo mentions (`n = 43`): replacing Robredo with Duterte flipped `0.209` (95% CI `[0.116, 0.326]`) of posts—all toward *credible* (`mean dP(NC) = -0.205` [`-0.308, -0.116`])—compared with `0.023` flips under Robredo masking and `0.022` under Marcos swapping (`n = 45`).

**Table 10.** Candidate-name mask and swap effects on matched Taglish posts (`n = 91`; `marcos` `n = 45`, `robredo` `n = 43`).

| Model | Slice ($n$) | Cond. | Flip Rate [95% CI] | To NC / To Cr | Mean $\Delta P(\text{NC})$ [95% CI] |
|---|---|---|---|---|---|
| RoBERTa-Tagalog | Overall (`91`) | Mask / Swap | `0.055` [`0.011, 0.110`] / `0.055` [`0.011, 0.110`] | `0.033` / `0.022` (both) | `-0.001` [`-0.035, 0.031`] / `-0.000` [`-0.036, 0.032`] |
| RoBERTa-Tagalog | Marcos (`45`) | Mask / Swap | `0.022` [`0.000, 0.067`] / `0.022` [`0.000, 0.067`] | `0.022` / `0.000` (both) | `+0.010` [`-0.022, 0.060`] / `+0.019` [`-0.005, 0.061`] |
| RoBERTa-Tagalog | Robredo (`43`) | Mask / Swap | `0.047` [`0.000, 0.116`] / `0.047` [`0.000, 0.116`] | `0.023` / `0.023` (both) | `+0.002` [`-0.051, 0.063`] / `-0.011` [`-0.067, 0.052`] |
| mBERT | Overall (`91`) | Mask / Swap | `0.011` [`0.000, 0.033`] / `0.011` [`0.000, 0.033`] | `0.011` / `0.000` (both) | `+0.006` [`-0.001, 0.019`] / `+0.000` [`-0.004, 0.005`] |
| mBERT | Marcos (`45`) | Mask / Swap | `0.022` [`0.000, 0.067`] / `0.022` [`0.000, 0.067`] | `0.022` / `0.000` (both) | `+0.010` [`-0.002, 0.032`] / `+0.004` [`-0.000, 0.010`] |
| mBERT | Robredo (`43`) | Mask / Swap | `0.000` [`0.000, 0.000`] / `0.000` [`0.000, 0.000`] | `0.000` / `0.000` (both) | `-0.001` [`-0.003, 0.000`] / `-0.007` [`-0.011, -0.003`] |
| XLM-RoBERTa | Overall (`91`) | Mask / Swap | `0.022` [`0.000, 0.055`] / `0.110` [`0.055, 0.176`] | `0.022`/`0.000` vs. `0.011`/`0.099` | `+0.015` [`-0.001, 0.042`] / `-0.084` [`-0.145, -0.031`] |
| XLM-RoBERTa | Marcos (`45`) | Mask / Swap | `0.000` [`0.000, 0.000`] / `0.022` [`0.000, 0.067`] | `0.000`/`0.000` vs. `0.000`/`0.022` | `-0.002` [`-0.005, 0.000`] / `-0.026` [`-0.079, 0.001`] |
| XLM-RoBERTa | Robredo (`43`) | Mask / Swap | `0.023` [`0.000, 0.070`] / `0.209` [`0.116, 0.326`] | `0.023`/`0.000` vs. `0.000`/`0.209` | `+0.003` [`-0.009, 0.020`] / `-0.205` [`-0.308, -0.116`] |

*(Remaining candidate slices had $n < 30$: Pangilinan `12`, Duterte `6`, Moreno `4`, Lacson `3`, Pacquiao `2`, Sotto `1`.)*

On the full `448`-post Taglish scorecard (Table 11), the three frozen models showed significant concordance over the `8` ranked categories (`n >= 30`; Kendall's $W = 0.714$, $\chi^2 = 15.00$, $p = 0.0360$; RoBERTa-Tagalog vs. mBERT Spearman $\rho = 0.786, p = 0.0208$; RoBERTa-Tagalog vs. XLM-R $\rho = 0.429, p = 0.2894$; mBERT vs. XLM-R $\rho = 0.500, p = 0.2070$). Consensus top ranks in Taglish were `#1` `emphasis`, `#2` `links_tags`, and `#3` `candidate_names` (`#1` in XLM-RoBERTa), whereas Line C on formal news (`17,746` rows, CV ROC AUC `0.7737`) ranked `#1` `tagalog_function` (`dAUC = +0.0884`), `#2` `numbers_dates` (`+0.0678`), and `#3` `hearsay_attribution` (`+0.0429`).

**Table 11.** Merged predictor scorecard across Taglish model sensitivity (`n = 448`), formal-news training association (`n = 17,746`), and Taglish label ranking (`n = 152`).

| Category | Taglish $n$ | RoBERTa-Tagalog | mBERT | XLM-RoBERTa | Taglish Consensus | Training-Corpus Rank (`dAUC`) | Taglish Label Rank |
|---|---|---|---|---|---|---|---|
| `emphasis` | `198` | `#1` (`+0.0689`) | `#1` (`+0.0354`) | `#5` (`+0.0015`) | `1.0` | `#7` (`+0.0094`) | — |
| `links_tags` | `194` | `#2` (`+0.0504`) | `#2` (`+0.0173`) | `#2` (`+0.0145`) | `2.0` | `#5` (`+0.0172`) | — |
| `candidate_names` | `184` | `#3` (`+0.0126`) | `#3` (`+0.0030`) | `#1` (`+0.0221`) | `3.0` | `#4` (`+0.0307`) | `#7` (`mentions_politician`) |
| `numbers_dates` | `144` | `#6` (`+0.0011`) | `#4` (`-0.0007`) | `#4` (`+0.0046`) | `4.0` | `#2` (`+0.0678`) | — |
| `election_terms` | `272` | `#4` (`+0.0058`) | `#5` (`-0.0010`) | `#6` (`-0.0008`) | `5.0` | `#10` (`+0.0001`) | — |
| `english_function` | `305` | `#7` (`-0.0054`) | `#7` (`-0.0030`) | `#3` (`+0.0141`) | `7.0` | `#8` (`+0.0075`) | — |
| `tagalog_function` | `438` | `#5` (`+0.0055`) | `#8` (`-0.0048`) | `#7` (`-0.0052`) | `7.0` | `#1` (`+0.0884`) | — |
| `news_outlets` | `41` | `#8` (`-0.0142`) | `#6` (`-0.0027`) | `#8` (`-0.0097`) | `8.0` | `#6` (`+0.0108`) | — |
| `accusation_verdict` | `28` | unranked (`-0.0128`) | unranked (`+0.0004`) | unranked (`-0.0008`) | — | `#9` (`+0.0029`) | — |
| `hearsay_attribution` | `26` | unranked (`+0.0384`) | unranked (`+0.0062`) | unranked (`+0.0577`) | — | `#3` (`+0.0429`) | `#4` (`has_hearsay`) |

[Figure: results/taglish/scorecard/scorecard_figure.png]
**Figure 27.** Merged predictor scorecard comparing Taglish model sensitivity and formal-news associations.

Finally, internal subgroup analysis (`n = 3,803`; Table 12) showed that model predictions mirrored candidate-level source base rates in the training split (`0.6657` not credible for `pacquiao`, `0.5417` for `robredo`, `0.3705` for `marcos`, `0.3244` for `duterte`, `0.2615` for `pangilinan`, `0.2526` for `sotto`, `0.1183` for `lacson`). Across every candidate subgroup with `n >= 30`, predicted not-credible shares closely tracked true not-credible shares (`Diff` between `-0.014` and `+0.029` across transformers, and `+0.059` for mBERT on Pangilinan `n = 68`). By language subgroup, accuracy remained `0.952`–`0.961` on `tl_ratio = 0` (`n = 872`) but fell to `0.846` for mBERT and `0.816` for TF-IDF on `tl_ratio` in `[0.5, 1]` (`n = 474`), vs. `0.926` for RoBERTa-Tagalog and `0.905` for XLM-RoBERTa.

**Table 12.** Internal subgroup name-bias check (`n = 3,803`): predicted vs. true not-credible share per candidate (`n >= 30`; Moreno `n = 12` omitted).

| Candidate Group | $n$ | True NC Share | RoBERTa-Tagalog Pred (Diff) | mBERT Pred (Diff) | XLM-RoBERTa Pred (Diff) | TF-IDF Pred (Diff) |
|---|---|---|---|---|---|---|
| `robredo` | `224` | `0.585` | `0.603` (`+0.018`) | `0.571` (`-0.013`) | `0.589` (`+0.004`) | `0.612` (`+0.027`) |
| `pacquiao` | `78` | `0.564` | `0.577` (`+0.013`) | `0.590` (`+0.026`) | `0.564` (`+0.000`) | `0.615` (`+0.051`) |
| `marcos` | `277` | `0.440` | `0.458` (`+0.018`) | `0.466` (`+0.025`) | `0.440` (`+0.000`) | `0.462` (`+0.022`) |
| `duterte` | `1,302` | `0.318` | `0.332` (`+0.014`) | `0.339` (`+0.021`) | `0.309` (`-0.009`) | `0.329` (`+0.012`) |
| `sotto` | `72` | `0.250` | `0.264` (`+0.014`) | `0.236` (`-0.014`) | `0.250` (`+0.000`) | `0.264` (`+0.014`) |
| `pangilinan` | `68` | `0.206` | `0.235` (`+0.029`) | `0.265` (`+0.059`) | `0.221` (`+0.015`) | `0.235` (`+0.029`) |
| `lacson` | `89` | `0.112` | `0.124` (`+0.011`) | `0.135` (`+0.022`) | `0.112` (`+0.000`) | `0.135` (`+0.022`) |

[Figure: data_report/figures/fig_name_base_rates.png]
**Figure 28.** Candidate-mention not-credible base rates in the formal-news training split.

[Figure: subgroups/out/fig_candidate_named.png]
**Figure 29.** Internal test set accuracy across candidate-named subgroups.

[Figure: subgroups/out/fig_language.png]
**Figure 30.** Internal test set accuracy across `tl_ratio` language subgroups.

[Figure: subgroups/out/fig_length.png]
**Figure 31.** Internal test set accuracy across article word-count quartiles.

[Figure: subgroups/out/fig_true_class.png]
**Figure 32.** Internal test set accuracy split by true class.

---

## (C) Chapter V Conclusions and Recommendations

### 1. Answering the Title Question

Answering the title question directly, the strongest apparent "predictors" of credibility in the `152`-post Taglish test set are **source provenance features** (`source_type` and `platform`, raising nested CV ROC AUC from `0.6270` to `0.9035`), which mirror the two-route collection pipeline rather than intrinsic properties of misinformation (`53.2%` not credible with a fact-check link vs. `1.1%` without; route ROC AUC `0.9871` from source features alone). Among post-content cues (**M1**), signal is weak though statistically above chance (`ROC AUC = 0.6270`, label-shuffle `p = 0.0480`), led by higher Tagalog function-word share (`tl_ratio`, OR `0.818`, CI `[0.454, 0.979]`) and presence of an external URL (`has_url`, OR `0.493`, CI `[0.015, 0.770]`), both associated with lower odds of not-credible labels. Engagement counts could not be evaluated because complete-case rows (`n = 95`, `14` not credible) fell below pre-set sample guards.

Frozen transformers trained on formal news (`RoBERTa-Tagalog`, `mBERT`, and `XLM-RoBERTa`) do not transfer to Taglish election posts: all three models and the TF-IDF baseline predict not credible on nearly every social post (`0.2434`–`0.2829` accuracy vs. `0.7763` majority rate; `0.8824`–`0.9706` NC recall), show no pairwise McNemar differences after Holm correction, and add zero predictive gain over content features in **M4**. Model-side audits show that the frozen transformers give above-proportional attribution to surface emphasis (`emphasis`), links/tags (`links_tags`), outlet names (`news_outlets`), and candidate names, and that XLM-RoBERTa changed its verdict on `0.209` of Robredo-mentioning posts when that name was replaced with another candidate's. This pattern is consistent with source-style and entity shortcuts learned from formal-news training data (Cruz et al., 2020; Zhu et al., 2022; Verma, 2026); these audits describe what drives model verdicts, not what makes a post true or false.

### 2. Recommendations

1. **Complete independent human verification:** Finish dual human annotation and third-person tiebreaks on the Taglish batch against the pre-set $\kappa \ge 0.61$ threshold to replace or validate the current AI-generated labels.
2. **Decouple sampling from collection route:** Future corpora should sample claims independently of fact-checker links and platform provenance so `source_type` and missingness do not confound credibility labels (Verma, 2026).
3. **Train on in-domain social-media Taglish data:** Replace or supplement formal-news training sets with claim-verified social posts, multi-seed runs, longer sequence limits beyond `128` tokens, and entity-debiased training objectives (Cruz et al., 2020; Zhu et al., 2022).
4. **Collect reply threads and near-time engagement ethically:** Future studies should capture post-level comments, reply sentiment, and real-time diffusion during an election rather than retrospective engagement years later (Shu et al., 2019; Suryadikara et al., 2020).

---

## (D) Limitations

1. **Association, not cause:** Logistic regression weights, permutation drops, and Integrated Gradients attributions measure statistical association or frozen-model sensitivity, not causal mechanisms (Fisher et al., 2019; Debeer & Strobl, 2020).
2. **AI-generated labels without human verification:** The `152` Taglish labels are AI-generated; `1` of `20` sampled evidence quotes could not be loaded during lead verification, and human verification has not yet run (`0` human files), leaving AI-human agreement unknown.
3. **Small sample size and low power:** With `n = 152` and only `34` not-credible posts (`< 40`), confidence intervals are wide, M2 (`n = 95`, `14` not credible) and within-route M1 (`n = 62` and `n = 90`) could not be fitted, and only `1` post had `100+` words.
4. **Collection-route confounding:** The `with_factcheck_link` (`53.2%` NC, `60/62` `source_type = unknown`, `39/62` Facebook) and `without_factcheck_link` (`1.1%` NC, `0/90` `source_type = unknown`, `90/90` X) strata are nearly separable by source metadata (route AUC `0.9871`).
5. **Retrospective engagement and missingness:** Engagement counts were captured in `2026`—four years after the `2022` election—and are missing on `57/152` test posts (`46/62` with fact-check links vs. `11/90` without), reflecting post survival and takedowns rather than `2022` reach (Shu et al., 2019; Hoy & Koulouri, 2025).
6. **128-token truncation and domain mismatch:** Transformers read at most `128` tokens, whereas full-text TF-IDF reached `0.9508` (`95.08%`) internally (`0.9258` at `128` words). Training news was `84.00%` English and `271` words median vs. `34` words in eligible Taglish posts, with internal labels following source outlets (`12`-word leakage accuracy `0.8188` and `0.8307` vs. `0.6421` majority).
7. **Single seed and no tuning:** Each transformer used a single seed (`42`) without hyperparameter tuning or Taglish calibration fitting; RoBERTa-Tagalog and XLM-RoBERTa are statistically tied internally (McNemar `p = 0.5499`) and on Taglish (Holm-adjusted `p = 1.0000`).
8. **No comments collected:** Reply threads and comment sentiment were excluded from the dataset (Shu et al., 2019).

---

## (E) AI-Use Statement

The 152 Taglish test labels were produced by an AI agent (model recorded as "Gemini 4 Hydrogen (High)", run in Google Antigravity, 2026-12-01/02), each from an evidence page it opened in that run (fact-check, news or official source, never the post itself) with an exact quote of 15 words or fewer; rows without opened evidence were skipped; blocked pages were reached only through web.archive.org copies or republished versions, never by bypassing bot checks. Lead checks verified that all `0`/`1` rows met the rule and that `19` of `20` sampled quotes matched the live page, while `1` could not be loaded. Human verification of the labels is planned and not yet done; no human labels exist yet, so AI-human agreement is not reported.

In addition, under the thesis group's direction, **Claude (Anthropic, via Claude Code)** planned the post-defense analyses, wrote the task specifications, checked the outputs (re-running selected commands and spot-checking evidence quotes), and edited this text. **Gemini models in Google Antigravity** wrote the post-defense analysis code (feature extraction, predictor ranking, scorecard, IG faithfulness and name swap, subgroup analysis, evaluation pipeline), produced the AI labels described above, and drafted this text. Every reported number was produced by the project code and is traced to a saved output file (Table 14). [Group to add: any other AI use in earlier chapters.]

---

## (F) Panel Comment to Action Mapping

**Table 13.** Panel comments and concerns mapped to completed analyses and manuscript sections.

| Panel Comment / Concern | What Was Done | Where in Text |
|---|---|---|
| Title says "Top Predictors," yet earlier draft used only IG attributions and names are weak evidence | Separated statistical prediction of Taglish labels (nested CV L2 logistic regression M1–M4) from frozen-model audits; showed content signals are weak (`AUC = 0.6270`, `p = 0.0480`) and `mentions_politician` has OR `0.996` (`[0.515, 1.888]`) while XLM-R changes `0.209` of verdicts when Robredo's name is replaced | Ch. III.3–4; Ch. IV.4–5; Ch. V.1 |
| Include post metadata (engagement, platform, source type, links) and justify missing comment sentiment | Added frozen `M1`–`M4` blocks covering content, `platform`, `source_type`, `has_url`, and 2026 engagement; documented why M2 could not run (`n = 95`, `14` NC) and why replies/comments were excluded | Ch. III.3; Ch. IV.4; Ch. V.2; Limitations |
| Source cues and collection routes may drive results rather than misinformation itself | Contrasted M1 (`0.6270`) vs. M3 (`0.9035`) and added the collection-route check (`53.2%` NC with link vs. `1.1%` without; source route AUC `0.9871`); refused to call `source_type` an independent predictor | Ch. III.3; Ch. IV.4; Ch. V.1; Limitations |
| Internal models may rely on candidate names or outlet style rather than claim truth | Ran IG faithfulness vs. random baselines (`10%–30%`), `11`-category enrichment, counterfactual name mask/swap (`91` posts), frozen scorecard (`448` posts + Line C `17,746` rows), and internal subgroup checks (`3,803` rows) | Ch. III.4; Ch. IV.1, IV.5 |
| Small sample size, collinearity, and missing engagement data | Used L2 regularization, `20 x 5` nested CV, `500` OOB bootstraps, `1,000` label shuffles, and pre-set guards (`n >= 100`, `>= 30` per class) that skipped M2 and within-route M1 | Ch. III.3; Ch. IV.4; Limitations |
| Transparency of Taglish labeling and AI assistance | Documented exact AI-agent evidence-URL + `<= 15`-word quote protocol, lead audit (`19/20` quotes verified), absence of human verification (`0` files), and Claude (Anthropic) supervision | Ch. III.1; Ch. IV.2; Limitations; AI-Use Statement |

---

## (G) Number Sources Table

**Table 14.** Exact file and JSON key provenance for every number appearing in Sections (A)–(F).

| Location | Exact Value(s) in Text | File | JSON Key / Command |
|---|---|---|---|
| A.1 | `895`, `834`, `718`, `448`, `98`, `350`, `220`, `122`, `228`, `10` words | `data_report/out/candidate_funnel.json` | `stages.all_merged_candidates.n`, `with_text.n`, `screening_csv.n_usable`, `t05_eligible.{n, has_factcheck_link, no_factcheck_link, rules.min_words}`, `core_batch.{n, has_factcheck_link, no_factcheck_link, spares_available}` |
| A.1, B.2, D, E | `2022-02-08`, `2022-05-09`, `2022`, `2026` | `data_report/out/collected_posts_description.json` | `eligible_subset_t05.post_dates.in_window_2022_02_08_to_2022_05_09`, `eligible_subset_t05.engagement_captured_in` |
| A.1, D, E | `15` words max quote; `19`, `20`, `1`; `2026-12-01/02`; `0.61` kappa target | `.tmp/TASK.md` Decision 4; `research/T04_paper_draft.md` line 54 | Lead verification record and frozen protocol |
| A.1, B.2, D | `668`, `448`, `31`, `291`, `5` (`27`, `111`, `121`, `165`, `177`), `152`, `34`, `118`, `0`, `1`, `100`, `30`; `n = 0` (`status = "no_human_files"`) | `results/taglish/taglish_test.report.json`; `results/taglish/agreement.json` | `total_ai_rows_read`, `unique_ai_post_ids`, `added_passages_removed`, `pre_filter_rejects.*`, `inputs.drop_orders`, `rows_out`, `label_counts.*`, `t03_guard.{min_usable, min_per_class}`; `subsets.all_orders.n` |
| A.2 | `42`, `128`, `1–2`, `2,000`, `3`, `4`, `20`, `39`, `40`, `99`, `100`, `3,803`, `95%` | `results/taglish/external_bootstrap_ci.json`; `results/taglish/external_length_bins.json`; `results/taglish/external_mcnemar_holm.json`; `results/calibration_report.json` | `seed`, `resamples`, `n`; `bins_words`; `correction`; `models.roberta-tagalog.n_val`; `results/baseline-tfidf/metrics.json`: `base_model` |
| A.3 | `2026-12-01`, `8`, `3`, `2`, `1`, `5`, `{0.01, 0.03, 0.1, 0.3, 1.0, 3.0}`, `20`, `500`, `1,000`, `40` | `results/taglish/predictors/ranking.json` | `config.{C_grid, outer_folds, outer_repeats, inner_folds, n_boot, n_perm, min_level_count, guard_min_n, guard_min_class, warn_small_class}`, `features_definition.*`, `seed` |
| A.4 | `220`, `31`, `28`, `100`, `800`, `0.05`, `128`, `10%`, `20%`, `30%`, `5`, `1,000`, `11`, `8`, `91` | `results/faithfulness/faithfulness.json` | `meta.{dataset_stats.n_evaluated_posts, removals.{passages_removed,posts_modified}, ig_n_steps, ig_max_steps, ig_tol, max_length, pct_levels, random_repeats, n_bootstrap, categories, candidate_order}`, `models.xlmr.name_swap.n_matched_in_truncated` |
| A.4, B.5 | `448`, `10`, `5`, `30`, `17,746`, `3,803` | `results/taglish/scorecard/scorecard.json`; `subgroups/out/subgroups.json` | `corpus_a_meta.n_total_posts`, `corpus_a_meta.agreement.min_n_for_rank`, `line_c_meta.n_rows`, `rows` length `10`; `verification.roberta-tagalog.n_test` |
| B.1 | `21,088`, `46`, `25,352`, `16,283`, `9,069`, `0.3577`, `70/15/15`, `17,746`, `3,803` | `data_report/out/training_funnel.json` | `cleaning.{rows_modified_by_text_repair_and_regex, total_dropped}`, `final_cleaned.*`, `splits.{train,val,test}.n` |
| B.1 | `21,295`, `84.00%`, `2,622`, `1,435`; `271`, `335`, `179`, `34` | `results/language_id_train.json`; `results/profile_train.json`; `data_report/out/collected_posts_description.json` | `overall.*`; `words_per_post.median`, `words_per_post_by_label.{1,0}.median`; `eligible_subset_t05.length.words_summary.median`; `python -c "print(round(21295/25352*100, 2))"` -> `84.0` |
| B.1, Tbl 1 | `0.9450` [`0.9377, 0.9519`], `0.9103`, `0.9390`, `0.9244`, `0.9406`, `0.9452` [`0.9379, 0.9521`] | `results/roberta-tagalog/metrics.json`; `results/bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`; `per_model.roberta-tagalog.*` |
| B.1, Tbl 1 | `0.9427` [`0.9350, 0.9500`], `0.9150`, `0.9258`, `0.9204`, `0.9378`, `0.9428` [`0.9350, 0.9501`] | `results/xlmr/metrics.json`; `results/bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`; `per_model.xlmr.*` |
| B.1, Tbl 1 | `0.9301` [`0.9219, 0.9379`], `0.8810`, `0.9302`, `0.9049`, `0.9248`, `0.9305` [`0.9224, 0.9383`] | `results/mbert/metrics.json`; `results/bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`; `per_model.mbert.*` |
| B.1, Tbl 1 | `0.9258` [`0.9172, 0.9345`], `0.8739`, `0.9265`, `0.8994`, `0.9204`, `0.9263` [`0.9177, 0.9348`] | `results/baseline-tfidf/metrics.json`; `results/bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`; `per_model.baseline-tfidf.*` |
| B.1, Tbl 1, D | `0.9508`, `95.08%`, `0.9099`, `0.9574`, `0.9330`, `0.9471`, `0.9511` | `results/baseline-tfidf/metrics_fulltext.json`; `.tmp/TASK.md` Dec. 7 | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1` |
| B.1, D | McNemar `p = 0.5499`; diff `+0.0024`, CI `[-0.0045, +0.0092]` | `results/comparison.md`; `results/bootstrap_ci.json` | `results/comparison.md` line 19; `paired_accuracy_difference.roberta-tagalog minus xlmr` |
| B.1, D | `12`, `0.6421`, `0.8188`, `0.8307`, `0.9479` | `results/leakage_probe.json` | `majority_class_accuracy`, `first_12_words.accuracy`, `last_12_words.accuracy`, `full_text.accuracy` |
| B.1 | `15`, `0.6876`, `0.7131`, `0.6976`, `0.4537`, `0.4091`, `0.4390` | `results/domain_shift.json` | `models.<model>.length.first_15_words.{accuracy, credible_called_not_credible}` |
| B.1 | `0.9730`, `0.8816`, `0.9844`, `1.9681`, `1.3610`, `1.8441`, `0.8607`, `0.8138`, `0.9044`, `0.0398`, `0.0200`, `0.0265`, `0.0160`, `0.0444`, `0.0165`, `100%` | `results/confidence_check.json`; `results/calibration_report.json` | `models.<model>.{median_confidence_when_wrong, calibrated.*}`; `models.<model>.{before,after}.ece_15_bins`, `predictions_identical` |
| B.2, Tbl 2, C, D | `0.7763`, `0.2237`, `62`, `33`, `29`, `0.5323`, `53.2%`, `90`, `1`, `89`, `0.0111`, `1.1%` | `results/taglish/predictors/ranking.json`; `results/taglish/predictors/ranking.md` | `models.M1_content.metrics.majority_class_accuracy`, `collection_route_check.label_counts_per_route.*`; `python -c "print(round(34/152, 4))"` -> `0.2237` |
| B.3, Tbl 3 | `0.2829` [`0.2105, 0.3553`], `0.2263`, `0.9118`, `0.3626` [`0.2675, 0.4481`], `0.2715`, `0.2212` [`0.1458, 0.2960`], `12`, `106`, `3`, `31` | `results/taglish/roberta-tagalog/external_metrics.json`; `results/taglish/external_bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`; `per_model.roberta-tagalog.*` |
| B.3, Tbl 3 | `0.2434` [`0.1776, 0.3158`], `0.2207`, `0.9412`, `0.3575` [`0.2659, 0.4421`], `0.2188`, `0.1421` [`0.0817, 0.2123`], `5`, `113`, `2`, `32` | `results/taglish/mbert/external_metrics.json`; `results/taglish/external_bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`; `per_model.mbert.*` |
| B.3, Tbl 3 | `0.2632` [`0.1974, 0.3291`], `0.2292`, `0.9706`, `0.3708` [`0.2771, 0.4550`], `0.2409`, `0.1692` [`0.0986, 0.2410`], `7`, `111`, `1`, `33` | `results/taglish/xlmr/external_metrics.json`; `results/taglish/external_bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`; `per_model.xlmr.*` |
| B.3, Tbl 3 | `0.2632` [`0.1974, 0.3355`], `0.2174`, `0.8824`, `0.3488` [`0.2576, 0.4358`], `0.2502`, `0.1957` [`0.1243, 0.2697`], `10`, `108`, `4`, `30` | `results/taglish/baseline-tfidf/external_metrics.json`; `results/taglish/external_bootstrap_ci.json` | `accuracy`, `precision_not_credible`, `recall_not_credible`, `f1_not_credible`, `macro_f1`, `weighted_f1`, `confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible`; `per_model.baseline-tfidf.*` |
| B.3, Tbl 4 | `10`, `4`, `0.1796`, `0.5387`, `+0.0388`, `-0.0066`, `+0.0855`; `9`, `6`, `0.6072`, `1.0000`, `+0.0201`, `-0.0263`, `+0.0724`; `4`, `7`, `0.5488`, `-0.0187`, `-0.0592`, `+0.0263`; `16`, `13`, `0.7103`, `-0.0461`; `8`, `11`, `0.6476`, `-0.0188`, `-0.0724`, `+0.0395`; `11`, `1.0000`, `-0.0000`, `+0.0592` | `results/taglish/external_mcnemar_holm.json`; `results/taglish/external_bootstrap_ci.json` | `tests[0..5].{b, c, p, p_holm}`; `paired_accuracy_difference.*.{mean, ci95}` |
| B.3 | `0.8983`, `0.9576`, `0.9407`; `n=15` (`6/6`, `0.4667`, `0.6000`), `n=86` (`0.2907`, `0.2093`, `0.2326`), `n=50` (`0.2200`, `0.2400`, `0.2200`), `n=1` (`0.0000`) | `results/taglish/external_length_bins.json` | `models.<model>.{all_posts.credible_called_not_credible, under_20_words, 20_to_39_words, 40_to_99_words, 100_plus_words}` |
| B.3 | `0.9983`, `109`, `82`, `0.9896`, `115`, `54`, `0.9965`, `112`, `86`, `0.99`, `0`, `0.9621`, `0.9659`, `0.9551` | `results/taglish/external_confidence_check.json` | `models.<model>.{errors, median_confidence_when_wrong, errors_with_confidence_at_least_0.99, calibrated.*}` |
| B.4, Tbl 5 | M1 `0.6270`, `0.1736`, `0.5347`, `0.7724`, `0.0480`, `47`; M2 `95`, `14`, `81`; M3 `0.9035`, `0.0977`, `0.3250`, `0.8527`, `0.0010`, `+0.2953` [`+0.1606, +0.4486`]; M4 `0.6262`, `0.1748`, `0.5396`, `0.7714`, `-0.0080` [`-0.0588, +0.0211`]; `0.6243`, `0.1742`, `0.5472`, `-0.0035` [`-0.0558, +0.0332`]; `0.6288`, `0.1723`, `0.5293`, `0.7751`, `-0.0124` [`-0.0613, +0.0155`] | `results/taglish/predictors/ranking.json` | `models.{M1_content, M2_content_engagement, M3_content_source, M4_content_*}.{counts, metrics}`, `label_shuffle_tests.{M1_content, M3_content_source}.{count_ge_observed, p_value}`, `block_comparisons[0,1,3,5].{bootstrap_mean_diff, ci95}` |
| B.4, Tbl 6 | M1 ranks `1`–`8`: `tl_ratio` `+0.0831` [`-0.0558, +0.1690`], `91.0%`, `0.818` [`0.454, 0.979`]; `has_url` `+0.0622` [`+0.0031, +0.1256`], `99.2%`, `0.493` [`0.015, 0.770`]; `has_question` `+0.0273` [`-0.0398, +0.0812`], `78.2%`, `1.423` [`0.769, 4.992`]; `has_hearsay` `+0.0231` [`-0.0298, +0.0670`], `82.0%`, `0.695` [`0.028, 1.363`]; `log_words` `+0.0042` [`-0.0864, +0.0638`], `58.6%`, `0.909` [`0.592, 1.147`]; `has_exclaim` `-0.0105` [`-0.0782, +0.0250`], `36.8%`, `1.099` [`0.337, 3.355`]; `mentions_politician` `-0.0151` [`-0.0895, +0.0211`], `27.4%`, `0.996` [`0.515, 1.888`]; `caps_word_ratio` `-0.0227` [`-0.1009, +0.0329`], `26.8%`, `1.076` [`0.666, 1.624`] | `results/taglish/predictors/ranking.json`; `results/taglish/predictors/ranking.md` | `models.M1_content.ranking[0..7].{rank, importance_auc_drop, importance_ci95, top5_share, odds_ratios}` |
| B.4, Tbl 6 | M3 ranks `1`–`10`: `source_type` `+0.2743` [`+0.1531, +0.4302`], `100.0%`, `0.02` [`0.00, 0.12`], `0.07` [`0.01, 0.25`], `0.08` [`0.01, 0.24`], `0.05` [`0.00, 0.19`]; `has_url` `+0.0230` [`+0.0000, +0.0525`], `90.2%`, `0.075` [`0.014, 0.230`]; `has_question` `+0.0086` [`-0.0241, +0.0369`], `55.8%`, `3.071` [`0.709, 24.058`]; `platform` `+0.0061` [`-0.0178, +0.0487`], `49.4%`, `2.14` [`0.56, 10.57`]; `5–10`: `+0.0016`, `+0.0015`, `+0.0009`, `+0.0004`, `-0.0025`, `-0.0028` | `results/taglish/predictors/ranking.json`; `results/taglish/predictors/ranking.md` | `models.M3_content_source.ranking[0..9].{rank, importance_auc_drop, importance_ci95, top5_share, odds_ratios}` (2-decimal `source_type` ORs from `ranking.md` line 61) |
| B.4, Tbl 7, D | `60`, `39`, `23`, `46`, `53`, `15`, `14`, `6`, `2`, `11`, `57`; route AUCs `0.5879`, `0.9871`, `0.9945` | `results/taglish/predictors/ranking.json` | `collection_route_check.label_counts_per_route.*`, `collection_route_check.predicting_route.{content, source, content+source}.metrics.roc_auc` (`57` = `46 + 11` from `n_missing_any_engagement`) |
| B.5, Tbl 8 | `220`, `218`, `2`; `199`, `214`, `213`, `21`, `6`, `7`; comp. drops, paired diffs, suff. paired diffs at `10%, 20%, 30%` (`0.040`, `0.019`, `0.065`, `+0.036`, `+0.014`, `+0.062`, `-0.020`, `-0.027`, `-0.014`; `0.060`, `0.032`, `0.091`, `+0.054`, `+0.026`, `+0.085`, `-0.021`, `-0.028`; `0.076`, `0.044`, `0.112`, `+0.065`, `+0.036`, `+0.098`, `-0.019`, `-0.010`; `0.030`, `0.049`, `+0.029`, `+0.016`, `+0.045`, `-0.025`, `-0.036`; `0.034`, `0.018`, `+0.033`, `+0.050`; `0.035`, `0.052`, `+0.037`, `+0.025`, `-0.030`; `0.009`, `0.001`, `0.020`, `+0.006`, `-0.003`, `+0.017`, `-0.009`, `-0.012`, `-0.006`; `0.024`, `+0.021`, `+0.007`, `+0.041`, `-0.000`; `0.025`, `0.011`, `0.043`, `+0.018`, `+0.002`, `+0.038`, `-0.005`, `-0.013`, `+0.005`; `0.409`, `0.249`, `0.576`, `+0.281`, `+0.121`, `+0.447`, `-0.053`, `-0.134`, `+0.007`; `0.180`, `0.068`, `0.271`, `+0.136`, `+0.040`, `+0.228`, `-0.262`, `-0.525`; `0.622`, `0.298`, `0.894`, `+0.347`, `+0.131`, `+0.569`, `-0.048`, `-0.263`, `+0.118`) | `results/faithfulness/faithfulness.json`; `results/faithfulness/summary.md` | `models.<model>.completeness.{converged_count, unconverged_count}`, `models.<model>.{n_pred_not_credible, n_pred_credible}`, `models.<model>.faithfulness.{pred_not_credible, pred_credible}.by_k.*` |
| B.5, Tbl 9 | `1.0`, enrichment ratios, CIs, signed means (`3.11`, `2.66`, `3.63`, `+0.9158`, `3.04`, `2.60`, `3.49`, `+0.1134`, `1.97`, `1.69`, `2.26`, `-0.0172`; `1.79`, `1.46`, `2.15`, `+0.2326`, `2.29`, `1.51`, `3.11`, `-0.0460`, `1.60`, `1.32`, `1.89`, `-0.0100`; `1.55`, `1.31`, `1.84`, `+0.2221`, `1.72`, `1.47`, `1.96`, `+0.0821`, `1.93`, `1.52`, `2.54`, `-0.0108`; `1.47`, `1.04`, `2.02`, `+0.1256`, `2.45`, `1.71`, `3.32`, `+0.0040`, `2.07`, `1.54`, `2.67`, `+0.0544`; `0.94`, `0.78`, `1.10`, `+0.0233`, `1.33`, `1.08`, `1.63`, `+0.0439`, `1.37`, `1.13`, `1.64`, `+0.0932`; `1.29`, `1.62`, `+0.1477`, `1.34`, `1.05`, `1.66`, `+0.0031`, `1.26`, `0.93`, `1.77`, `+0.0018`; `1.12`, `0.65`, `1.54`, `-0.1044`, `0.71`, `0.40`, `0.96`, `+0.0343`, `1.44`, `0.73`, `2.37`, `+0.0606`; `0.61`, `0.45`, `0.79`, `+0.0908`, `1.26`, `0.53`, `2.10`, `-0.0370`, `0.60`, `0.39`, `0.83`, `+0.0661`; `0.81`, `0.71`, `-0.0010`, `0.69`, `0.59`, `0.82`, `+0.0171`, `0.68`, `0.61`, `0.78`, `+0.0426`; `0.87`, `0.82`, `0.92`, `+0.1910`, `0.67`, `0.63`, `0.72`, `+0.0307`, `0.70`, `0.67`, `0.74`, `+0.0175`; `0.93`, `0.90`, `0.95`, `+0.1107`, `0.97`, `0.92`, `1.02`, `+0.0271`, `1.03`, `1.00`, `1.06`, `+0.0458`) | `results/faithfulness/faithfulness.json`; `results/faithfulness/summary.md` | `models.<model>.category_enrichment.<cat>.{enrichment, enrichment_ci95, signed_mean_attr}` |
| B.5, Tbl 10 | `91`, `45`, `43`, `12`, `6`, `4`, `3`, `2`, `1`; flip rates, To NC/Cr, mean dP(NC), CIs (`0.055`, `0.011`, `0.110`, `0.033`, `0.022`, `-0.001`, `-0.035`, `0.031`, `-0.000`, `-0.036`, `0.032`; `0.000`, `0.067`, `+0.010`, `-0.022`, `0.060`, `+0.019`, `-0.005`, `0.061`; `0.047`, `0.116`, `0.023`, `+0.002`, `-0.051`, `0.063`, `-0.011`, `-0.067`, `0.052`; `0.000`, `0.033`, `+0.006`, `+0.000`, `-0.004`, `0.005`; `+0.004`, `-0.000`, `0.010`; `-0.003`, `-0.007`; `0.110`, `0.176`, `0.099`, `+0.015`, `0.042`, `-0.084`, `-0.145`, `-0.031`; `-0.002`, `-0.026`, `-0.079`, `0.001`; `0.209`, `0.070`, `0.326`, `+0.003`, `-0.009`, `0.020`, `-0.205`, `-0.308`, `-0.116`) | `results/faithfulness/faithfulness.json`; `results/faithfulness/summary.md` | `models.<model>.name_swap.{overall, per_candidate.<cand>}.{n, mask, swap}.*` |
| B.5, Tbl 11 | `0.714`, `15.00`, `0.0360`, `0.786`, `0.0208`, `0.429`, `0.2894`, `0.500`, `0.2070`; `0.7737`; ranks `1–10`, `1.0`, `2.0`, `3.0`, `4.0`, `5.0`, `7.0`, `8.0`; `198`, `+0.0689`, `+0.0354`, `+0.0015`, `+0.0094`; `194`, `+0.0504`, `+0.0173`, `+0.0145`, `+0.0172`; `184`, `+0.0126`, `+0.0030`, `+0.0221`, `+0.0307`; `144`, `+0.0011`, `-0.0007`, `+0.0046`, `+0.0678`; `272`, `+0.0058`, `-0.0010`, `-0.0008`, `+0.0001`; `305`, `-0.0054`, `-0.0030`, `+0.0141`, `+0.0075`; `438`, `+0.0055`, `-0.0048`, `-0.0052`, `+0.0884`; `41`, `-0.0142`, `-0.0027`, `-0.0097`, `+0.0108`; `28`, `-0.0128`, `+0.0004`, `+0.0029`; `26`, `+0.0384`, `+0.0062`, `+0.0577`, `+0.0429` | `results/taglish/scorecard/scorecard.json`; `results/taglish/scorecard/scorecard.md` | `corpus_a_meta.agreement.{kendall_w, pairwise_spearman}`, `line_c_meta.cv_roc_auc_mean`, `rows[0..9].*` |
| B.5, Tbl 12 | `0.6657`, `0.5417`, `0.3705`, `0.3244`, `0.2615`, `0.2526`, `0.1183`; `224`, `78`, `277`, `1,302`, `72`, `68`, `89`, `12`; `0.585`, `0.603`, `+0.018`, `0.571`, `-0.013`, `0.589`, `+0.004`, `0.612`, `+0.027`; `0.564`, `0.577`, `+0.013`, `0.590`, `+0.026`, `0.615`, `+0.051`; `0.440`, `0.458`, `0.466`, `+0.025`, `0.462`, `+0.022`; `0.318`, `0.332`, `+0.014`, `0.339`, `+0.021`, `0.309`, `-0.009`, `0.329`, `+0.012`; `0.250`, `0.264`, `0.236`, `-0.014`; `0.206`, `0.235`, `+0.029`, `0.265`, `+0.059`, `0.221`, `+0.015`; `0.112`, `0.124`, `+0.011`, `0.135`; `0.952`, `0.961`, `872`, `0.846`, `0.816`, `0.5`, `474`, `0.926`, `0.905` | `data_report/out/name_base_rates.json`; `subgroups/out/subgroups.json`; `subgroups/out/subgroups.md` | `per_candidate[*].share_not_credible`; `name_bias.<cand>.{n, true_share_not_credible, per_model.<m>}`; `subgroups.language.*` |

---

## References

- Cruz, J. C. B., Tan, J. A., & Cheng, C. (2020). Localization of fake news detection via multitask transfer learning. *LREC 2020*, 2589–2597. https://arxiv.org/abs/1910.09295
- Debeer, D., & Strobl, C. (2020). Conditional permutation importance revisited. *BMC Bioinformatics*, 21, 307. https://doi.org/10.1186/s12859-020-03622-2
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020). ERASER: A benchmark to evaluate rationalized NLP models. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, 4443–4458. https://doi.org/10.18653/v1/2020.acl-main.408
- Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research*, 20(177), 1–81. https://arxiv.org/abs/1801.01489
- Flores, J. D. (2026). Fake news in the digital age: understanding Cebuano voters' acceptance and use of misinformation during elections. *Frontiers in Political Science*, 8, 1779500. https://doi.org/10.3389/fpos.2026.1779500
- Hoy, N., & Koulouri, T. (2025). An exploration of features to improve the generalisability of fake news detection models. *arXiv:2502.20299*. https://arxiv.org/abs/2502.20299
- Ji, J., Chao, N., Wei, S., & Barnett, G. A. (2021). Microblog credibility indicators regarding misinformation of genetically modified food on Weibo. *PLOS ONE*, 16(6), e0252392. https://doi.org/10.1371/journal.pone.0252392
- Puhr, R., Heinze, G., Nold, M., Lusa, L., & Geroldinger, A. (2017). Firth's logistic regression with rare events: accurate effect estimates AND predictions? *Statistics in Medicine*, 36(14), 2302–2317. https://arxiv.org/abs/2101.07620
- Shu, K., Mahudeswaran, D., Wang, S., Lee, D., & Liu, H. (2019). FakeNewsNet: A data repository with news content, social context and spatiotemporal information for studying fake news on social media. *arXiv:1809.01286*. https://arxiv.org/abs/1809.01286
- Suryadikara, R., Verberne, S., & Takes, F. W. (2020). False news classification and dissemination: The case of the 2019 Indonesian presidential election. *CIKM 2020 Workshops*, CEUR-WS 2699, Paper 37. https://ceur-ws.org/Vol-2699/paper37.pdf
- Vabalas, A., Gowen, E., Poliakoff, E., & Casson, A. J. (2019). Machine learning algorithm validation with a limited sample size. *PLOS ONE*, 14(11), e0224365. https://doi.org/10.1371/journal.pone.0224365
- Verma, Y. (2026). What does 99% accuracy measure? A reproducible audit of shortcut learning in a widely used fake news corpus. *arXiv:2609.25006*. https://arxiv.org/abs/2609.25006
- Zhu, Y., Sheng, Q., Cao, J., Li, S., Wang, D., & Zhuang, F. (2022). Generalizing to the future: Mitigating entity bias in fake news detection. *SIGIR '22*. https://arxiv.org/abs/2204.09484
