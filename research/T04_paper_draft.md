# Draft Paper Revisions and Additions (T04 — No Taglish Results)

> **Status:** Draft suggestions before Taglish labeling or audit runs. Taglish and new audit cells remain `[pending]`. Internal numbers come strictly from `results/*.json`.

## Title (Unchanged)

Determining the Top Predictors of Taglish Election Misinformation Through a Comparative Detection and Corpus Analysis Using RoBERTa-Tagalog, mBERT, and XLM-RoBERTa

---

## Chapter I. THE PROBLEM AND ITS BACKGROUND

### C. Objectives of the Study (Proposed Edits)

*Note: The manuscript uses Objectives of the Study rather than separate Research Questions. Objectives 1–3 are unchanged.*

- **Introductory aim (proposed edit):**
  - *Old sentence:* "This study aims to evaluate RoBERTa-Tagalog, mBERT, and XLM-RoBERTa in classifying Taglish election-related posts as credible or not credible, and to identify whether political entities, candidate names, election-related terms, and informal Taglish expressions serve as influential features in the models' classifications."
  - *Proposed edit:* "This study evaluates RoBERTa-Tagalog, mBERT, and XLM-RoBERTa on Taglish election posts, ranks pre-specified post features (content, source, engagement) by out-of-sample prediction of human credibility labels, and audits what each frozen transformer relies on."

- **Objective 4 (proposed edit):**
  - *Old sentence:* "Investigate the consistency with which election-related terminology, candidate names, political entities, and informal Taglish phrases appear among the primary attribution features across all tested transformer models through the application of Integrated Gradients, and analyze the patterns of candidate visibility, political targeting, and election-related misinformation reflected in the dataset's influential features based on the top predictor rankings and corpus-level findings."
  - *Proposed edit:* "Rank pre-specified content, source, and engagement predictors by held-out prediction of human credibility labels on the Taglish set (association, not cause), and separately audit the frozen transformers via Integrated Gradients word categories and counterfactual candidate-name masking and swapping."

### E. Scope and Limitation — Scope (Proposed Edit)

- *Old sentence:* *(new paragraph after the existing five scope conditions)*
- *Proposed edit:* "**Operational Scope of Predictors.** A predictor is a pre-specified post feature (content, source, or engagement) measured by how much it improves out-of-sample prediction of the human credibility label; top predictors are those ranked highest. Integrated Gradients attributions and candidate-name audits provide a second, separate kind of evidence showing what each frozen transformer relies on. Both reflect association, not cause."

### G. Operational Definition of Terms (Proposed Additions and Edits)

- **Predictor (proposed addition):** A pre-specified post feature (content, source, or engagement) measured by how much it improves out-of-sample prediction of the human credibility label (association, not cause).
- **Top Predictors (proposed edit):**
  - *Old sentence:* "Top Predictors - The particular words or textual markers with the highest cumulative attribution score from model classification and those with the strongest association with either credible or non-credible posts in the additional Taglish data."
  - *Proposed edit:* "Top Predictors – Pre-specified post features ranked highest by held-out ROC AUC drop under permutation when predicting human credibility labels on the Taglish test set. Integrated Gradients rankings are reported separately as model-attribution evidence."
- **Model Attribution (Integrated Gradients) (proposed addition):** A separate audit of the frozen transformers (padding baseline) showing which tokens each model relies on, distinct from predictors of human labels (Zhu et al., 2022).

---

## Chapter III. METHODOLOGY (Planned and Frozen Procedure)

All procedures below are frozen before any human labels exist; nothing has been run on labeled Taglish posts, and the three transformers remain frozen.

### 1. Priority-Batch Selection

Before annotation, eligible posts (`screen != drop`, `language_check != english`, $\ge 10$ whitespace words in `text`, valid `http` URL) are ordered by `labeling/make_batch.py`. Posts are stratified by `factcheck_link` presence (`http...` vs. none), shuffled per stratum (seed 42) placing `ready` before `check`, and ordered within the no-link stratum so prefixes preserve `source_type` proportions. The output alternates link and no-link posts until one stratum ends, appending the rest; rows 1–220 form the core batch, with remaining rows as spares.

To prevent bias, `batch.csv` includes only `order`, `core`, `post_id`, `url`, `text`, `platform`, `post_date`, and `factcheck_link`—excluding hints, verdicts, source types, and labels. Posts are labeled one at a time in a self-contained offline page (`labeler.html`) with no network requests on load, no AI hints, and no peer labels.

### 2. Annotation Procedure

Two independent human annotators label each post `1 = Credible`, `0 = Not credible`, or `Skip` (requiring a reason: opinion/no claim, post gone/altered, fully English, off-topic, outside Feb 8–May 9, 2022, or unsure). Every `0` or `1` label requires a supporting evidence URL (`label_source` starting with `http`) from Vera Files, Tsek.ph, COMELEC, or corroborated news.

`labeling/merge_labels.py` combines both exports. Pre-adjudication agreement is computed on doubly-labeled rows via unweighted Cohen's kappa ($\kappa$) with 2,000-bootstrap 95% CIs (seed 42; `src/annotation_kappa.py`), requiring $\kappa \ge 0.61$. Disagreements pass independently to a third person (`--tiebreak`) who reviews the post, both labels, and both evidence URLs to assign `final_label`; the script never guesses labels, and unresolved or skipped rows are dropped by `src/clean_annotations.py`.

### 3. Predictor Features and Ranking

Pre-specified features are extracted via `src/build_features.py` (`predictors/FEATURES.md`) before viewing labels, excluding `NEVER_FEATURES` (fact-check links/verdicts/ratings, `label_source`, hints, `screen`, annotator notes), collector metadata, and `post_id`:
- **Content:** `log_words`, `has_exclaim`, `has_question`, `caps_word_ratio`, `has_hearsay`, `mentions_politician`, `tl_ratio`, `has_url` (Hoy & Koulouri, 2025).
- **Engagement (captured in 2026):** `reactions_log1p`, `shares_log1p`, `comments_log1p` (Shu et al., 2019).
- **Source:** `platform`, `source_type` (blank mapped to `unknown`; levels $< 5$ rows collapsed to `other`) (Verma, 2026).
- **Optional model score:** each frozen transformer's `P(not credible)`.

Targeting $y = 1$ (*not credible*, `label = 0`), unweighted L2 logistic regression fits **M1** (content, all rows), **M2** (content + engagement, complete-engagement rows), **M3** (content + source, all rows), and **M4** (content + one model score), plus matched M2-subset comparisons. Standardization and median imputation (`tl_ratio`) occur inside training folds only; $C \in \{0.01, 0.03, 0.1, 0.3, 1, 3\}$ is tuned via inner 5-fold CV on log loss inside 20-times repeated stratified 5-fold outer CV (seed 42; Vabalas et al., 2019). Importance ranks features by mean outer-fold ROC AUC drop under permutation (grouping dummy columns), with 500 out-of-bag bootstraps for 95% CIs, top-5 share, and standardized odds ratios (Fisher et al., 2019; Debeer & Strobl, 2020). Significance uses 1,000 label shuffles ($p = (1+\text{count})/(1+n)$) for M1–M3, guarded by $n \ge 100$ and $\ge 30$ per class (warning under 40). A collection-route check reports block AUCs predicting route (fact-check vs. no-link), label counts per route, and within-route M1 where permitted.

### 4. Name Audit and Integrated Gradients Categories

Because internal top-20 IG tokens include candidate names (`results/ig_internal/ig_overlap.json`) and 12-word excerpts predict internal source labels above `0.6421` (`0.8188` first 12, `0.8307` last 12; `results/leakage_probe.json`), a frozen-model audit runs on the internal test split ($n = 3{,}803$; `name_audit/`).

First, capitalized/all-caps whole-word aliases for eight candidates (`marcos`, `robredo`, `duterte` [*sara* only before *Duterte*], `pacquiao`, `moreno`, `lacson`, `sotto`, `pangilinan`) inside the 128-token input undergo: (a) **mask** (`kandidato`), (b) **swap** (next candidate's surname cyclically), and (c) **control** (equal count of non-name capitalized words replaced with `kandidato`, avoiding sentence-initial tokens where possible, averaged over 5 seed-42 draws; Zhu et al., 2022). Outputs report $n$, flip rate and direction, mean absolute/signed $\Delta P(\text{NC})$, accuracy before/after, 1,000-bootstrap 95% CIs, paired differences vs. control, and per-candidate splits ($n < 30$ flagged).

Second, on a stratified 600-article internal sample (300 per class, seed 42), Captum IG (padding baseline, 100–800 adaptive steps, $\le 5\%$ completeness error) is aggregated across `politician_name`, `news_outlet_or_wire`, `hearsay`, `function_word`, `number`, and `other`, reporting attribution share, word share, ratio, signed mean attribution toward `not credible`, bootstrap CIs, completeness error, and unconverged counts.

---

## Chapter IV. RESULTS AND DISCUSSION (Shells)

### 1. Corpus and Agreement

|Metric|Overall|Fact-Check Route|No-Link Route|
|---|---|---|---|
|Eligible / core / labeled ($n$)|`[pending]`|`[pending]`|`[pending]`|
|Credible / Not credible|`[pending]`|`[pending]`|`[pending]`|
|Cohen's $\kappa$ [95% CI]|`[pending]`|`[pending]`|`[pending]`|
|Disagreements resolved / excluded|`[pending]`|`[pending]`|`[pending]`|

*How to read:* Finalized sample sizes, route balance, and pre-adjudication agreement against $\kappa \ge 0.61$.

### 2. Model Performance (Taglish Test Set)

|Model|Accuracy [95% CI]|Prec. (NC)|Rec. (NC)|F1 (NC)|Macro F1|Weighted F1 [95% CI]|
|---|---|---|---|---|---|---|
|RoBERTa-Tagalog|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|mBERT|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|XLM-RoBERTa|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|TF-IDF + LogReg|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|

*How to read:* Out-of-domain Taglish metrics (NC positive), interpreted via McNemar-Holm significance tests.

### 3. Name Audit (Internal Test Set, $n = 3{,}803$)

|Model|Condition|Matched $n$|Flip Rate [95% CI]|Mean $|\Delta P(\text{NC})|$|$\Delta$ vs. Control [95% CI]|Acc. Before $\to$ After|
|---|---|---|---|---|---|---|
|RoBERTa-Tagalog|Mask / Swap / Control|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|mBERT|Mask / Swap / Control|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|XLM-RoBERTa|Mask / Swap / Control|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|

*How to read:* Prediction shifts from masking/swapping candidate names vs. matched capitalized controls (Zhu et al., 2022).

### 4. Integrated Gradients Categories ($n = 600$ Internal Sample)

|Category|RoBERTa-Tagalog|mBERT|XLM-RoBERTa|
|---|---|---|---|
|`politician_name`|`[pending]`|`[pending]`|`[pending]`|
|`news_outlet_or_wire`|`[pending]`|`[pending]`|`[pending]`|
|`hearsay`|`[pending]`|`[pending]`|`[pending]`|
|`function_word`|`[pending]`|`[pending]`|`[pending]`|
|`number`|`[pending]`|`[pending]`|`[pending]`|
|`other`|`[pending]`|`[pending]`|`[pending]`|

*How to read:* Attribution share, attribution-to-word ratio, and signed attribution (NC) per category, with convergence counts.

### 5. Predictor Ranking (Human-Labeled Taglish Set)

|Model Block|$n$ (NC / Cred.)|ROC AUC|Brier / Log Loss|Perm. $p$|Top Features (AUC Drop [95% CI], Top-5 Share, OR)|
|---|---|---|---|---|---|
|M1: Content|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|M2: Content + Engagement|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|M3: Content + Source|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|
|M4: Content + Model Score|`[pending]`|`[pending]`|`[pending]`|`[pending]`|`[pending]`|

*How to read:* Pre-specified features ranked by outer-fold ROC AUC drop (association, not cause); M2 uses complete-engagement rows.

### 6. Collection-Route Check

|Check|Route AUC|Fact-Check Route|No-Link Route|
|---|---|---|---|
|Label counts (Credible / NC)|—|`[pending]`|`[pending]`|
|Content block route AUC|`[pending]`|—|—|
|Source / Engagement route AUC|`[pending]`|—|—|
|Within-route M1 ROC AUC|—|`[pending]`|`[pending]`|

*How to read:* Checks whether platform, `source_type`, and missingness separate routes and whether content cues hold within routes (Verma, 2026).

---

## Limitations

Predictor weights and IG attributions establish statistical association rather than cause (Fisher et al., 2019; Debeer & Strobl, 2020). Taglish candidates come from two collection routes (with vs. without fact-check links) that differ in platform, `source_type`, and missing engagement. Engagement counts were captured in 2026—four years post-election—and are about 40% missing, reflecting takedowns and survival rather than 2022 diffusion (Shu et al., 2019; Hoy & Koulouri, 2025). Source provenance partly defines labels: internally, 12-word excerpts reach `0.8188` and `0.8307` accuracy vs. `0.6421` majority class (`results/leakage_probe.json`), while Taglish labels separate fact-checked claims from corroborated news-outlet posts (Cruz et al., 2020; Verma, 2026). The small selected batch (220 core posts) limits subgroup power and exposes models to short-text drift (`results/domain_shift.json`: full-text accuracy of `0.9450`, `0.9301`, and `0.9427` falls to `0.6876`, `0.7131`, and `0.6976` at 15 words, with high error confidence in `results/confidence_check.json`). Each transformer used a single seed (42) without tuning, so internal gaps like RoBERTa-Tagalog minus XLM-R (`+0.0024`, 95% CI `[-0.0045, +0.0092]`, `results/bootstrap_ci.json`) are statistically tied. Finally, no comments were collected, excluding reply text and sentiment (Shu et al., 2019).

---

## Chapter V. SUMMARY, CONCLUSIONS, AND RECOMMENDATIONS (Skeleton)

- **Classification:** On the Taglish set ($n = \underline{\quad}$, $\kappa = \underline{\quad}$), RoBERTa-Tagalog reached weighted F1 = $\underline{\quad}$, mBERT $\underline{\quad}$, and XLM-RoBERTa $\underline{\quad}$ vs. $\underline{\quad}$ for the TF-IDF baseline; McNemar-Holm tests showed $\underline{\quad}$.
- **Predictors (if above chance):** Nested CV achieved ROC AUC = $\underline{\quad}$ ($p = \underline{\quad}$) for M1, $\underline{\quad}$ ($p = \underline{\quad}$) for M2, and $\underline{\quad}$ ($p = \underline{\quad}$) for M3, led by $\underline{\quad}$ (route AUC = $\underline{\quad}$).
- **Alternative conclusion (if no predictor beat chance):** Across all pre-specified content, source, and engagement blocks, no feature set predicted human credibility labels significantly above chance in nested cross-validation ($p \ge 0.05$ on 1,000 shuffles), showing that these post cues and 2026 engagement counts do not reliably separate credible from not credible Taglish posts in this sample.
- **Audits:** Candidate-name masking/swapping shifted predictions by $\underline{\quad}$ points vs. controls; IG assigned $\underline{\quad}\%$ of attribution to politician names and $\underline{\quad}\%$ to outlet/wire terms.
- **Future work:** Collect replies and near-time engagement ethically, expand long-form Taglish samples, run multi-seed training, and test entity-debiased objectives (Zhu et al., 2022; Suryadikara et al., 2020).

---

## Panel Response Table

|Panel Concern|What Was Done|Where in the Paper|
|---|---|---|
|Title says "Top Predictors," but draft used only IG|Defined predictors via out-of-sample prediction of human labels; kept IG as separate model audit|Ch. I; Ch. III.3|
|IG may capture politician names instead of falsehoods|Added name masking/swapping vs. controls and 6-category IG audit (`results/ig_internal/ig_overlap.json`)|Ch. III.4; Ch. IV.3–4|
|Missing metadata and comment sentiment|Added engagement, `platform`, `source_type`, and `has_url` (`M1`–`M4`); justified excluding comments|Ch. III.3; Ch. IV.5; Limitations; Ch. V|
|Source cues partly define labels (`results/leakage_probe.json`)|Contrasted `M1` vs. `M3` and added a collection-route check|Ch. III.3; Ch. IV.5–6; Limitations|
|Small sample, collinearity, ~40% missing 2026 engagement|Used L2 regression, nested CV, complete-case M2, 500 bootstraps, 1,000 shuffles, guards|Ch. III.3; Ch. IV.5; Limitations|
|Annotation blinding and reliability|Froze priority batch (`make_batch.py`), blinded `labeler.html`, dual labels, tiebreak, evidence URLs, $\kappa \ge 0.61$|Ch. III.1–2; Ch. IV.1|

---

## AI-assistance statement (group to complete)

[list the tools used and what each did]

---

## References (from `research/T00_predictors_literature.md`)

- Cruz, J. C. B., Tan, J. A., & Cheng, C. (2020). Localization of fake news detection via multitask transfer learning. *LREC 2020*, 2589–2597. https://arxiv.org/abs/1910.09295
- Debeer, D., & Strobl, C. (2020). Conditional permutation importance revisited. *BMC Bioinformatics*, 21, 307. https://doi.org/10.1186/s12859-020-03622-2
- Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *JMLR*, 20(177), 1–81. https://arxiv.org/abs/1801.01489
- Hoy, N., & Koulouri, T. (2025). An exploration of features to improve the generalisability of fake news detection models. *arXiv:2502.20299*. https://arxiv.org/abs/2502.20299
- Shu, K., Mahudeswaran, D., Wang, S., Lee, D., & Liu, H. (2019). FakeNewsNet: A data repository with news content, social context and spatiotemporal information for studying fake news on social media. *arXiv:1809.01286*. https://arxiv.org/abs/1809.01286
- Suryadikara, R., Verberne, S., & Takes, F. W. (2020). False news classification and dissemination: The case of the 2019 Indonesian presidential election. *CIKM 2020 Workshops*, CEUR-WS 2699, Paper 37. https://ceur-ws.org/Vol-2699/paper37.pdf
- Vabalas, A., Gowen, E., Poliakoff, E., & Casson, A. J. (2019). Machine learning algorithm validation with a limited sample size. *PLOS ONE*, 14(11), e0224365. https://doi.org/10.1371/journal.pone.0224365
- Verma, Y. (2026). What does 99% accuracy measure? A reproducible audit of shortcut learning in a widely used fake news corpus. *arXiv:2609.25006*. https://arxiv.org/abs/2609.25006
- Zhu, Y., Sheng, Q., Cao, J., Li, S., Wang, D., & Zhuang, F. (2022). Generalizing to the future: Mitigating entity bias in fake news detection. *SIGIR '22*. https://arxiv.org/abs/2204.09484
