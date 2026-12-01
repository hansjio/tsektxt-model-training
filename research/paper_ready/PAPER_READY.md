# Paper-Ready Blocks for Manuscript Integration

This document contains drop-in replacement and insertion blocks ordered to match the manuscript. Each block begins with a WHERE: instruction specifying the exact target location and wording in the paper export.

---

## 1. Abstract (Taglish Slot)

WHERE: Replace the line "Abstract—" in the Abstract (immediately before "Keywords—Taglish, misinformation, code-switching, transformers, RoBERTa-Tagalog, XLM-RoBERTa, mBERT, Integrated Gradients, 2022 Philippine election").

Abstract—This study compared RoBERTa-Tagalog, mBERT, and XLM-RoBERTa on binary credibility classification of Taglish election-related social media posts, ranked pre-specified post features associated with credibility labels, and audited what each frozen transformer relies on. All three models and a 128-word TF-IDF logistic regression baseline were fine-tuned once (seed 42, 128-token limit) on 25,352 formal Philippine news articles labeled by publishing source (84.00% English; median 271 words) and evaluated without retraining on 152 AI-labeled Taglish posts from the February 8 to May 9, 2022 Philippine presidential election campaign (34 not credible, 118 credible; human verification pending). Internally, RoBERTa-Tagalog (0.9450 accuracy) and XLM-RoBERTa (0.9427) were statistically tied and outperformed mBERT (0.9301), although 12-word excerpts already predicted internal labels at 0.8188–0.8307 accuracy. On the Taglish test set, all models collapsed toward predicting not credible (0.2434–0.2829 accuracy vs. 0.7763 majority rate; 0.8824–0.9706 not-credible recall), with no significant pairwise differences after Holm adjustment (p >= 0.5387). Nested cross-validation showed weak content signal (ROC AUC 0.6270, permutation p = 0.0480) led by Tagalog function-word share (OR 0.818) and external URL presence (OR 0.493), zero gain from adding frozen transformer scores, and an apparent jump to 0.9035 ROC AUC when adding source metadata that instead reflected two-route collection confounding (route ROC AUC 0.9871; 53.2% vs. 1.1% not credible). Integrated Gradients, candidate-name swapping (0.209 verdict flips in XLM-RoBERTa on Robredo mentions), and scorecard audits showed frozen models relied on surface emphasis, links/tags, outlet names, and candidate names learned from news-source style rather than claim veracity.

---

## 2. Chapter I: Scope and Limitation Updates

WHERE: Replace the two scope items starting with "2022 Philippine Presidential Election Period." and "300–500 Supplementary Taglish Election Test Set." in Section I.E (Scope and Limitation — Scope).

2022 Philippine Presidential Election Period. The study was confined to publicly accessible social media content pertaining to the 2022 Philippine presidential election campaign period from February 8 to May 9, 2022. Although Reddit was included in the initial collection plan, all eligible and labeled posts in the finalized supplementary test set came from Facebook and X.

152-Post AI-Labeled Supplementary Taglish Election Test Set. From 895 merged candidate posts (834 with text, 718 usable after screening, 448 meeting eligibility rules, and 220 assigned to the core priority batch), 152 posts received verified evidence-grounded credibility labels from an AI agent (34 not credible, 118 credible). This dataset was withheld entirely from model training and validation.

WHERE: Insert immediately after "This serves as the supervised learning resource for model fine-tuning, not as a basis for evaluating real-world performance." and before "- Limitations" in Section I.E (Scope and Limitation — Scope).

Operational Scope of Predictors. In this study, a predictor is a pre-specified post feature (covering content, source, or engagement) evaluated by how much it improves out-of-sample prediction of the Taglish credibility label in nested cross-validation. Integrated Gradients attributions, category enrichment, counterfactual candidate-name masking and swapping, and the frozen-model scorecard provide a separate form of evidence showing what each fine-tuned transformer relies on. Both analyses reflect statistical association or model sensitivity rather than causal mechanisms.

WHERE: Replace the two limitation items starting with "300–500 Supplementary Test Set." and "Research Team as Annotators." in Section I.E (Scope and Limitation — Limitations).

Small AI-Labeled Supplementary Test Set (n = 152). With 152 labeled posts and only 34 not-credible cases (fewer than 40 in the smaller class), statistical power is limited, confidence intervals are wide, and only one post exceeded 100 words. In addition, complete-case engagement modeling (n = 95, 14 not credible) and within-route content modeling (n = 62 and n = 90) could not be fitted under pre-set sample-size guards (at least 100 total posts and at least 30 per class).

AI-Generated Labels Without Human Verification. As a documented change from the original dual-annotator plan, the 152 Taglish test labels were produced by an AI agent (Gemini 4 Hydrogen (High) in Google Antigravity, December 1–2, 2026) grounded in opened external evidence pages and exact quotes of at most 15 words. Lead spot-checking verified that all 0/1 labels complied with the rule and 19 of 20 sampled quotes matched the live evidence page (1 could not be loaded), but independent human verification has not yet been completed (0 human label files; Cohen's kappa not reported).

WHERE: Replace the "Small Test Set." paragraph in Section I.E (Scope and Limitation — Limitations).

Small Test Set Uncertainty. With 152 test posts, small differences in accuracy between models fall within sampling error; accordingly, pairwise differences on the Taglish test set were not statistically significant after Holm correction, and a statistical tie was observed.

WHERE: Insert at the end of Section I.E (Scope and Limitation — Limitations), immediately after the "Predominantly English Training Text." paragraph ending with "this was not tested and is not claimed as a shortcut".

Collection-Route Confounding. The supplementary Taglish test set spans two distinct collection strata—posts sourced with a fact-check link (n = 62; 53.2% not credible, 60 with unknown source type, 39 from Facebook) and posts sourced without a fact-check link (n = 90; 1.1% not credible, 0 with unknown source type, 90 from X). Because source metadata predicts collection route at ROC AUC 0.9871, source-type predictors reflect sampling provenance rather than independent properties of misinformation [34].

Retrospective 2026 Engagement and Missingness. Engagement counts were captured in 2026, four years after the 2022 election, and are missing on 57 of 152 test posts (46 of 62 with fact-check links versus 11 of 90 without). Surviving counts reflect post retention, deletions, and takedowns rather than real-time 2022 reach [19], [35].

Association, Not Cause. Logistic regression weights, permutation importance drops, and Integrated Gradients attributions measure statistical association or frozen-model sensitivity within this dataset, not causal drivers of misinformation or truth [36], [37].

No Comments Collected. Post-level reply threads and comment sentiment were excluded from data collection and modeling [19].

---

## 3. Chapter III: Labelling, Data, and Methodology Additions

WHERE: Replace the subsections from "-  Supplementary Taglish Presidential Election Test Set" through "No private accounts, closed groups, direct messages, or restricted-access materials will be used in the construction of this dataset." in Section III.B (Dataset Preparation).

- Supplementary Taglish Presidential Election Test Set

The supplementary dataset was reserved strictly for external model evaluation, predictor ranking, and model-side interpretability audits, without being used at any stage of transformer fine-tuning or validation. To test whether models trained on formal Philippine news transferred to 2022 social media discourse, candidate posts from February 8 to May 9, 2022 were merged, deduplicated, and screened, yielding 895 merged candidates, 834 posts with text, and 718 usable posts after screening.

Applying pre-specified eligibility rules—passing screening, not flagged as English-only, containing at least 10 whitespace-separated words, and having a valid HTTP URL—yielded 448 eligible posts (98 with a fact-check link and 350 without). A stratified priority batch alternated the two strata (seed 42) into 220 core posts (98 with a fact-check link and 122 without) and 228 spares.

- Platforms and Collection Window

Posts were collected from public Facebook and X content spanning the official campaign window from February 8 to May 9, 2022; although Reddit was part of the initial target scope, no Reddit posts entered the final 152-post test set. Posts were located via keyword searches, public hashtags, and fact-checking reports from Vera Files [3] and Tsek.ph [4], and each post was reviewed individually for eligibility without accessing private accounts, closed groups, or restricted materials.

- Eligible Post Types and Engagement Recording

Each unit of analysis was a single public post or repost caption containing a self-contained claim. For each collected post, the researchers recorded the platform, date, public URL, source type, and surviving engagement counts (reactions, shares or reposts, and comments) captured in 2026. Engagement indicators were excluded from credibility labeling and transformer training, and were evaluated only as retrospective covariates in the pre-specified predictor models described in Section G.5.

WHERE: Replace Section III.C.2 ("#### C.2 Annotation Procedure", including "1. Annotation Guide and Labeling Rules" and "2. Inter-Annotator Agreement", through "alongside the finalized dataset's composition statistics.").

#### C.2 Annotation Procedure

The supplementary Taglish labeling was conducted after candidate screening and before model evaluation, ensuring all labels were finalized without inspecting model predictions. As an explicit change from the originally planned dual-human annotation with a Cohen's kappa threshold of kappa >= 0.61 [25], the 152 usable Taglish test labels were generated using an AI-assisted labeling protocol because human annotation had not yet been completed at the time of evaluation.

1. AI-Assisted Evidence-Grounded Labeling Protocol

The 152 Taglish test labels were produced by an AI agent (Gemini 4 Hydrogen (High), executed in Google Antigravity on December 1–2, 2026). For every assigned binary label—1 for credible and 0 for not credible—the agent was required to open an external evidence page during that run (a fact-check report, verified news article, or official COMELEC or government source, never the social media post itself) and extract an exact supporting quote of 15 words or fewer. Rows lacking an opened evidence page or verifiable factual claim were skipped, and pages behind anti-bot blocks were accessed only via archived copies on web.archive.org or republished versions, never by bypassing access checks.

Lead verification confirmed that 100% of binary-labeled rows satisfied the external-URL and quote-length rule, and spot-checking found that 19 of 20 sampled quotes matched the live evidence page verbatim while 1 page could not be loaded. From 668 AI-labeled row entries spanning 448 unique post IDs, 31 appended fact-checker editorial or translation passages were stripped prior to evaluation, 291 AI-skipped or unlabeled rows were removed, and 5 excluded batch orders (27, 111, 121, 165, and 177) were dropped. The resulting external test set comprised 152 usable posts (34 not credible and 118 credible), passing the pre-set sample-size guard of at least 100 total posts and at least 30 posts per class.

2. Human Verification and Inter-Annotator Agreement Status

Independent human verification of the Taglish batch (dual human labeling and third-person tiebreaks against the pre-set kappa >= 0.61 standard [25]) remains planned and has not yet been executed. Because 0 human label files currently exist, AI-human agreement and Cohen's kappa are not reported.

WHERE: Replace the final paragraph of Section III.C.3 ("The final output of this stage will be a clean, manually verified supplementary Taglish presidential election test set of 300 to 500 samples, reserved exclusively for model evaluation and predictor extraction and never used for model training.").

The final output of this stage was a cleaned, AI-labeled supplementary Taglish presidential election test set of 152 usable posts (34 not credible, 118 credible), reserved strictly for external evaluation and predictor analysis and never used for model training.

WHERE: Replace the "External Test" row in TABLE III ("DATASET SPLIT") in Section III.E.3.

| External Test | Supplementary Taglish social media test set (AI-labeled posts) | Held out entirely | 152 |

WHERE: Insert Sections G.5 and G.6 at the end of Section III.G (Top Predictor Extraction and Model Interpretability Analysis), after "a possibility that is analytically interesting and will be discussed accordingly." and before "### H. Model Demonstration (Simulation)".

#### G.5 Pre-Specified Predictor Features and Ranking

To evaluate which post-level attributes are associated with Taglish credibility labels independently of the frozen transformers, pre-specified post features were frozen on December 1, 2026 and extracted while strictly excluding fact-check links, verdicts, ratings, annotator hints or notes, evidence URLs, screening flags, collector metadata, and post IDs. Four feature blocks were defined:
- Content (8 features): log word count (log_words), exclamation mark presence (has_exclaim), question mark presence (has_question), all-caps word ratio (caps_word_ratio), hearsay marker presence (has_hearsay), politician mention indicator (mentions_politician), Tagalog function-word ratio (tl_ratio), and external URL presence in text (has_url) [35].
- Engagement (3 features, captured in 2026): log(1 + x) transformed reactions (reactions_log1p), shares (shares_log1p), and comments (comments_log1p) evaluated on complete cases [19].
- Source (2 features): platform and source type (source_type), with blanks mapped to unknown and category levels appearing in fewer than 5 rows of a training fold collapsed to other [34].
- Model score (1 feature per model): each frozen transformer's predicted P(not credible).

Targeting y = 1 (not credible), unweighted L2-regularized logistic regression fitted M1 (content only), M2 (content plus engagement), M3 (content plus source), and M4 (content plus one frozen transformer score), alongside matched M2-subset comparisons. Feature standardization and median imputation of tl_ratio were performed strictly inside training folds. Regularization strength C in {0.01, 0.03, 0.1, 0.3, 1.0, 3.0} was tuned by inner 5-fold cross-validation on log loss inside 20-times repeated stratified 5-fold outer cross-validation (seed 42) [38]. Feature importance ranked predictors by mean outer-fold ROC AUC drop under permutation (grouping dummy-encoded levels), accompanied by 500 out-of-bag bootstrap 95% confidence intervals, top-5 selection shares, and standardized odds ratios [36], [37]. Block-level significance used 1,000 label-shuffle permutations for M1 through M3, guarded by requirements of n >= 100 and at least 30 cases in the smaller class (with a small-class warning below 40). Finally, a collection-route check evaluated nested cross-validation ROC AUC when predicting whether a post originated from the fact-check link route or the no-link route, and attempted within-route M1 modeling where sample guards permitted.

#### G.6 Model-Side Audits: Faithfulness, Category Enrichment, Name Swap, Scorecard, and Subgroups

Four frozen-model audits examined what drives each transformer's verdicts rather than factual truth:
1. Integrated Gradients (IG) faithfulness and category enrichment: On the 220 core Taglish posts (after stripping 31 appended fact-checker passages across 28 posts), Captum IG [29] used the padding baseline and adaptive-step protocol of Section G.1 (100 to 800 steps, 0.05 completeness tolerance, 128 tokens) targeting logit(not credible) minus logit(credible). Faithfulness was measured using ERASER comprehensiveness and sufficiency drops at k = 10%, 20%, and 30% top-attributed tokens against 5 random-token baselines (seed 42, 1,000 bootstraps) [39]. Category enrichment divided each category's share of absolute attribution by its share of words across 11 categories: candidate names, election terms, news outlets, hearsay attribution, accusation or verdict terms, numbers and dates, emphasis, links and tags, English function words, Tagalog function words, and other.
2. Counterfactual candidate-name mask and swap: Capitalized and all-caps whole-word aliases for 8 candidates (Marcos, Robredo, Duterte, Pacquiao, Moreno, Lacson, Sotto, and Pangilinan, matching Sara only before Duterte) inside the 128-token window were masked to a neutral placeholder (kandidato) or cyclically swapped to the next candidate across 91 matched posts (1,000 bootstraps) [40].
3. Frozen predictor scorecard: Across all 448 eligible Taglish posts (after stripping 31 fact-checker passages across 28 posts), 10 content categories were removed or normalized (emphasis) and compared against 5-repeat non-category word controls by excess mean absolute change in P(not credible). Categories with n >= 30 were ranked per model and combined via median consensus rank, testing cross-model concordance with Kendall's W and pairwise Spearman rho. For contrast, 5-fold cross-validated L2 logistic regression was run on the 17,746 formal-news training articles to rank association with source-based labels.
4. Internal subgroup analysis: Saved predictions on the internal formal-news test set (n = 3,803) were stratified by tl_ratio, candidate mentions (n >= 30), word-count quartiles, and true class (1,000 paired bootstraps, seed 42), alongside a name-bias comparison of predicted versus true not-credible shares per candidate.

---

## 4. Chapter IV.C: Supplementary Taglish Test Set and Corpus Analysis

WHERE: Replace the placeholder paragraph starting with "[To be completed after annotation of the supplementary Taglish test set is finalized (Cohen’s kappa κ ≥ 0.61)." and ending with "never after seeing results.]" in "### C. Supplementary Taglish Test Set and Corpus Analysis".

From 895 merged candidate social media posts collected within the February 8 to May 9, 2022 campaign window, 834 contained text, 718 passed initial screening, and 448 met all eligibility criteria (98 sourced with a fact-check link and 350 without). Stratification produced 220 core priority posts (98 with a fact-check link, 122 without) and 228 spares. Whereas cleaned formal-news training articles (n = 25,352) had a median length of 271 words (335 credible versus 179 not credible), screened collected social media posts (n = 715 snapshot; median 33 words) and eligible Taglish posts (n = 448; median 34 words) were substantially shorter (Fig. 12).

[IMAGE]

Fig. 12. Word-count distributions of cleaned formal-news training articles (n = 25,352) versus screened collected social-media posts (n = 715, median 33 words).

After AI-assisted evidence-grounded labeling and pre-evaluation filtering (668 AI rows across 448 unique post IDs, removing 31 appended fact-checker passages, 291 skipped or unlabeled rows, and 5 excluded batch orders), the finalized Taglish test set comprised 152 usable posts. Credible posts formed the majority (118 of 152, or 0.7763), and 34 posts (0.2237) were not credible. Across platforms, 39 test posts came from Facebook and 113 from X (0 from Reddit). By fixed word-count bins, 15 posts contained under 20 words (6 credible, 9 not credible), 86 contained 20 to 39 words (68 credible, 18 not credible), 50 contained 40 to 99 words (43 credible, 7 not credible), and only 1 post contained 100 or more words (1 credible, 0 not credible). Because human verification has not yet been performed (0 human files), Cohen's kappa is not reported.

Table XV summarizes the 152-post test corpus by collection route. Class balance differed sharply between routes: 33 of 62 posts in the fact-check link route (0.5323, or 53.2%) were not credible, compared with only 1 of 90 posts in the no-link route (0.0111, or 1.1%). The two routes also separated sharply on platform (39 Facebook and 23 X posts with a link versus 90 X posts without), unknown source type (60 of 62 versus 0 of 90), and missing 2026 engagement counts (46 of 62 versus 11 of 90), patterns illustrated across all 448 eligible posts in Fig. 13.

TABLE XV

TAGLISH TEST CORPUS COMPOSITION AND LABEL COUNTS BY COLLECTION ROUTE (N = 152)

| Metric | Overall | Fact-Check Route | No-Link Route |
|---|---|---|---|
| Eligible / core / usable test (n) | 448 / 220 / 152 | 98 / 98 / 62 | 350 / 122 / 90 |
| Credible / Not credible | 118 / 34 | 29 / 33 | 89 / 1 |
| Share not credible | 0.2237 | 0.5323 (53.2%) | 0.0111 (1.1%) |
| Platform (Facebook / X) | 39 / 113 | 39 / 23 | 0 / 90 |
| Unknown source type / Missing engagement | 60 / 57 | 60 / 46 | 0 / 11 |
| AI-human Cohen's kappa | Not reported (n = 0) | Not reported (n = 0) | Not reported (n = 0) |

Note. Labels are AI-generated from opened evidence URLs and exact quotes; human verification is pending.

[IMAGE]

Fig. 13. Comparison of the fact-check link (n = 98) and no-link (n = 350) collection routes across the 448 eligible Taglish posts by platform, missing 2026 engagement, word length bins, and source type.

---

## 5. Chapter IV (New Subsection after IV.F): Taglish Test Set Evaluation Results

WHERE: Insert as a new subsection after Section IV.F (Error Analysis), following "The models therefore do not depend strongly on the presence of a link, although mBERT is the most affected.", and before Section IV.G (Top Predictor and Interpretability Analysis). (Renumber subsequent subsections IV.G–IV.J upon final manuscript assembly.)

### Taglish Test Set Evaluation Results

When evaluated without retraining or threshold adjustment on the 152 Taglish posts, all three frozen transformers and the 128-word TF-IDF baseline collapsed toward predicting nearly every post as not credible (Table XVI, Fig. 14). Recall for the not-credible class was high (0.8824 to 0.9706), but precision hovered near the 0.2237 base rate (0.2174 to 0.2292) because 0.8983 (106 of 118, RoBERTa-Tagalog), 0.9576 (113 of 118, mBERT), 0.9407 (111 of 118, XLM-RoBERTa), and 108 of 118 (TF-IDF) credible posts were misclassified as not credible. Overall accuracy ranged from 0.2434 to 0.2829, far below the 0.7763 majority-class baseline, and weighted F1 ranged from 0.1421 to 0.2212. Fig. 15 displays the Taglish confusion matrices alongside Table XVI.

TABLE XVI

TAGLISH TEST SET CLASSIFICATION METRICS (N = 152; NOT CREDIBLE = POSITIVE CLASS)

| Model | Accuracy [95% CI] | Prec. (NC) | Rec. (NC) | F1 (NC) [95% CI] | Macro F1 | Weighted F1 [95% CI] | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| RoBERTa-Tagalog | 0.2829 [0.2105, 0.3553] | 0.2263 | 0.9118 | 0.3626 [0.2675, 0.4481] | 0.2715 | 0.2212 [0.1458, 0.2960] | [[12, 106], [3, 31]] |
| mBERT | 0.2434 [0.1776, 0.3158] | 0.2207 | 0.9412 | 0.3575 [0.2659, 0.4421] | 0.2188 | 0.1421 [0.0817, 0.2123] | [[5, 113], [2, 32]] |
| XLM-RoBERTa | 0.2632 [0.1974, 0.3291] | 0.2292 | 0.9706 | 0.3708 [0.2771, 0.4550] | 0.2409 | 0.1692 [0.0986, 0.2410] | [[7, 111], [1, 33]] |
| TF-IDF + LogReg | 0.2632 [0.1974, 0.3355] | 0.2174 | 0.8824 | 0.3488 [0.2576, 0.4358] | 0.2502 | 0.1957 [0.1243, 0.2697] | [[10, 108], [4, 30]] |

Note. Confidence intervals use 2,000 paired bootstrap resamples (seed 42). Majority-class accuracy is 0.7763 (118/152).

[IMAGE]

Fig. 14. Taglish test set accuracy, not-credible F1, and weighted F1 with 95% bootstrap confidence intervals (n = 152).

[IMAGE]

Fig. 15. Taglish test set confusion matrices across models (n = 152).

Exact two-sided McNemar tests [27] and 2,000-resample paired bootstrap accuracy differences [31] showed no statistically significant difference between any pair of models on the Taglish test set (Table XVII). After Holm correction [30] across the three transformer pairs, Holm-adjusted p was 0.5387 for RoBERTa-Tagalog versus mBERT and 1.0000 for the remaining two pairs, and all six paired bootstrap confidence intervals spanned zero.

TABLE XVII

PAIRWISE MCNEMAR TESTS AND PAIRED BOOTSTRAP ACCURACY DIFFERENCES ON TAGLISH (N = 152)

| Pair | b / c | Raw McNemar p | Holm-adj. p | Paired Acc. Diff [95% CI] |
|---|---|---|---|---|
| RoBERTa-Tagalog vs. mBERT | 10 / 4 | 0.1796 | 0.5387 | +0.0388 [-0.0066, +0.0855] |
| RoBERTa-Tagalog vs. XLM-RoBERTa | 9 / 6 | 0.6072 | 1.0000 | +0.0201 [-0.0263, +0.0724] |
| mBERT vs. XLM-RoBERTa | 4 / 7 | 0.5488 | 1.0000 | -0.0187 [-0.0592, +0.0263] |
| RoBERTa-Tagalog vs. TF-IDF | 16 / 13 | 0.7103 | — (uncorrected) | +0.0201 [-0.0461, +0.0855] |
| mBERT vs. TF-IDF | 8 / 11 | 0.6476 | — (uncorrected) | -0.0188 [-0.0724, +0.0395] |
| XLM-RoBERTa vs. TF-IDF | 11 / 11 | 1.0000 | — (uncorrected) | -0.0000 [-0.0592, +0.0592] |

Note. b counts posts classified correctly by the first model and incorrectly by the second; c counts the reverse. Baseline pairs are outside the Holm family.

Low accuracy persisted across every post word-count bin: under 20 words (n = 15: 0.4667 RoBERTa-Tagalog, 0.4667 mBERT, 0.6000 XLM-RoBERTa, where 6 of 6 credible posts were called not credible), 20 to 39 words (n = 86: 0.2907, 0.2093, 0.2326), 40 to 99 words (n = 50: 0.2200, 0.2400, 0.2200), and 100 or more words (n = 1: 0.0000). Errors were accompanied by extreme confidence: raw median confidence on wrong predictions was 0.9983 (109 errors, 82 at 0.99 or higher) for RoBERTa-Tagalog, 0.9896 (115 errors, 54 at 0.99 or higher) for mBERT, and 0.9965 (112 errors, 86 at 0.99 or higher) for XLM-RoBERTa. Applying the validation temperature scalars [28] (Section F) eliminated predictions at 0.99 or higher (0 errors at 0.99 or higher), yet median wrong confidence remained 0.9621, 0.9659, and 0.9551. Together with the 12-word leakage probe (Section B) and 15-word truncation collapse (Section F), these outcomes reflect severe domain shift from long, source-labeled formal news to short Taglish social media posts.

---

## 6. Chapter IV.G Additions: Taglish Integrated Gradients, Name Swap, Scorecard, and Subgroups

WHERE: Replace the placeholder paragraph starting with "[To be completed after annotation of the supplementary Taglish test set. This section will report the Integrated Gradients results:" and ending with "does not replace the Taglish analysis.]" in "### G. Top Predictor and Interpretability Analysis".

[IG TOP-WORD BLOCK]

Integrated Gradients Faithfulness and Category Enrichment. On the 220 core Taglish posts, Integrated Gradients completeness error stayed within the 0.05 tolerance for 220 of 220 posts in RoBERTa-Tagalog and mBERT and 218 of 220 posts in XLM-RoBERTa (2 unconverged). Because the frozen models predicted not credible on 199 of 220 (RoBERTa-Tagalog), 214 of 220 (mBERT), and 213 of 220 (XLM-RoBERTa) posts, ERASER faithfulness [39] was evaluated separately for predicted-not-credible and predicted-credible sets. On predicted-not-credible posts, masking the top Integrated Gradients words lowered P(not credible) more than masking random words at k = 10%, 20%, and 30% for RoBERTa-Tagalog (+0.036, +0.054, and +0.065) and mBERT (+0.029, +0.033, and +0.037), and at k = 20% and 30% for XLM-RoBERTa (+0.021 and +0.018), while negative sufficiency differences (-0.019 to -0.021 for RoBERTa-Tagalog, -0.019 to -0.025 for mBERT, and -0.003 to -0.009 for XLM-RoBERTa) indicated that top tokens retained P(not credible) better than random tokens. Drops were substantially larger on the small predicted-credible sets (n = 21, 6, and 7, with k = 10% comprehensiveness paired differences of +0.281, +0.136, and +0.347). Across the 11 word categories (Fig. 16), links and tags (enrichment 3.11, 3.04, and 1.97), emphasis (1.79, 2.29, and 1.60), candidate names (1.55, 1.72, and 1.93), and news outlets (1.47, 2.45, and 2.07) received significantly above-proportional attribution (95% CIs above 1.0) in all three models, whereas English function words (0.81, 0.69, and 0.68) and Tagalog function words (0.87, 0.67, and 0.70) fell below 1.0.

[IMAGE]

Fig. 16. Integrated Gradients category attribution enrichment (share of absolute attribution divided by share of words, with 95% bootstrap CIs) across models on the 220 core Taglish posts.

Counterfactual Candidate-Name Mask and Swap. Across 91 of the 220 core Taglish posts containing matched candidate names inside the 128-token window (Marcos n = 45, Robredo n = 43; remaining candidate slices had n < 30: Pangilinan 12, Duterte 6, Moreno 4, Lacson 3, Pacquiao 2, Sotto 1), masking or cyclically swapping candidate names caused modest overall verdict flips in RoBERTa-Tagalog (0.055 for both mask and swap) and mBERT (0.011 for both; Table XVIII). In XLM-RoBERTa, however, cyclic swapping flipped 0.110 of all matched posts (mean change in P(not credible) = -0.084), driven by Robredo mentions: replacing Robredo with Duterte flipped 0.209 (95% CI [0.116, 0.326]) of posts—all toward credible (mean change in P(not credible) = -0.205 [-0.308, -0.116])—compared with 0.023 flips under Robredo masking and 0.022 under Marcos swapping [40].

TABLE XVIII

CANDIDATE-NAME MASK AND SWAP EFFECTS ON MATCHED TAGLISH POSTS (N = 91)

| Model | Slice (n) | Condition | Flip Rate [95% CI] | To NC / To Cr | Mean dP(NC) [95% CI] |
|---|---|---|---|---|---|
| RoBERTa-Tagalog | Overall (91) | Mask / Swap | 0.055 [0.011, 0.110] / 0.055 [0.011, 0.110] | 0.033 / 0.022 (both) | -0.001 [-0.035, 0.031] / -0.000 [-0.036, 0.032] |
| RoBERTa-Tagalog | Marcos (45) | Mask / Swap | 0.022 [0.000, 0.067] / 0.022 [0.000, 0.067] | 0.022 / 0.000 (both) | +0.010 [-0.022, 0.060] / +0.019 [-0.005, 0.061] |
| RoBERTa-Tagalog | Robredo (43) | Mask / Swap | 0.047 [0.000, 0.116] / 0.047 [0.000, 0.116] | 0.023 / 0.023 (both) | +0.002 [-0.051, 0.063] / -0.011 [-0.067, 0.052] |
| mBERT | Overall (91) | Mask / Swap | 0.011 [0.000, 0.033] / 0.011 [0.000, 0.033] | 0.011 / 0.000 (both) | +0.006 [-0.001, 0.019] / +0.000 [-0.004, 0.005] |
| mBERT | Marcos (45) | Mask / Swap | 0.022 [0.000, 0.067] / 0.022 [0.000, 0.067] | 0.022 / 0.000 (both) | +0.010 [-0.002, 0.032] / +0.004 [-0.000, 0.010] |
| mBERT | Robredo (43) | Mask / Swap | 0.000 [0.000, 0.000] / 0.000 [0.000, 0.000] | 0.000 / 0.000 (both) | -0.001 [-0.003, 0.000] / -0.007 [-0.011, -0.003] |
| XLM-RoBERTa | Overall (91) | Mask / Swap | 0.022 [0.000, 0.055] / 0.110 [0.055, 0.176] | 0.022 / 0.000 vs. 0.011 / 0.099 | +0.015 [-0.001, 0.042] / -0.084 [-0.145, -0.031] |
| XLM-RoBERTa | Marcos (45) | Mask / Swap | 0.000 [0.000, 0.000] / 0.022 [0.000, 0.067] | 0.000 / 0.000 vs. 0.000 / 0.022 | -0.002 [-0.005, 0.000] / -0.026 [-0.079, 0.001] |
| XLM-RoBERTa | Robredo (43) | Mask / Swap | 0.023 [0.000, 0.070] / 0.209 [0.116, 0.326] | 0.023 / 0.000 vs. 0.000 / 0.209 | +0.003 [-0.009, 0.020] / -0.205 [-0.308, -0.116] |

Note. dP(NC) denotes the change in predicted P(not credible) after masking or cyclic swapping inside 128 tokens (1,000 bootstraps).

Frozen Predictor Scorecard and Internal Subgroup Context. Across all 448 Taglish posts (Table XIX, Fig. 17), the three frozen models showed significant concordance over the 8 ranked categories with n >= 30 (Kendall's W = 0.714, chi-squared = 15.00, p = 0.0360; RoBERTa-Tagalog versus mBERT Spearman rho = 0.786, p = 0.0208; RoBERTa-Tagalog versus XLM-RoBERTa rho = 0.429, p = 0.2894; mBERT versus XLM-RoBERTa rho = 0.500, p = 0.2070). Consensus top sensitivity ranks in Taglish were #1 emphasis, #2 links and tags, and #3 candidate names (#1 in XLM-RoBERTa). By contrast, L2 logistic regression on the 17,746 formal-news training articles (CV ROC AUC 0.7737) ranked #1 Tagalog function words (dAUC = +0.0884), #2 numbers and dates (+0.0678), and #3 hearsay attribution (+0.0429). Internal subgroup checks on the 3,803 formal-news test articles confirmed that predicted not-credible rates closely tracked candidate-level training base rates (0.6657 for Pacquiao, 0.5417 for Robredo, 0.3705 for Marcos, 0.3244 for Duterte, 0.2615 for Pangilinan, 0.2526 for Sotto, and 0.1183 for Lacson), with predicted minus true test shares ranging from -0.014 to +0.029 across transformers (+0.059 for mBERT on Pangilinan, n = 68). By language subgroup, internal accuracy remained 0.952–0.961 at Tagalog ratio 0 (n = 872) but fell to 0.846 for mBERT and 0.816 for TF-IDF at Tagalog ratios in [0.5, 1] (n = 474), versus 0.926 for RoBERTa-Tagalog and 0.905 for XLM-RoBERTa.

TABLE XIX

MERGED PREDICTOR SCORECARD ACROSS TAGLISH SENSITIVITY (N = 448), TRAINING NEWS (N = 17,746), AND TAGLISH LABELS (N = 152)

| Category | Taglish n | RoBERTa-Tagalog | mBERT | XLM-RoBERTa | Taglish Consensus | Training-Corpus Rank (dAUC) | Taglish Label Rank |
|---|---|---|---|---|---|---|---|
| Emphasis | 198 | #1 (+0.0689) | #1 (+0.0354) | #5 (+0.0015) | 1.0 | #7 (+0.0094) | — |
| Links and tags | 194 | #2 (+0.0504) | #2 (+0.0173) | #2 (+0.0145) | 2.0 | #5 (+0.0172) | — |
| Candidate names | 184 | #3 (+0.0126) | #3 (+0.0030) | #1 (+0.0221) | 3.0 | #4 (+0.0307) | #7 (mentions_politician) |
| Numbers and dates | 144 | #6 (+0.0011) | #4 (-0.0007) | #4 (+0.0046) | 4.0 | #2 (+0.0678) | — |
| Election terms | 272 | #4 (+0.0058) | #5 (-0.0010) | #6 (-0.0008) | 5.0 | #10 (+0.0001) | — |
| English function words | 305 | #7 (-0.0054) | #7 (-0.0030) | #3 (+0.0141) | 7.0 | #8 (+0.0075) | — |
| Tagalog function words | 438 | #5 (+0.0055) | #8 (-0.0048) | #7 (-0.0052) | 7.0 | #1 (+0.0884) | — |
| News outlets | 41 | #8 (-0.0142) | #6 (-0.0027) | #8 (-0.0097) | 8.0 | #6 (+0.0108) | — |
| Accusation or verdict | 28 | unranked (-0.0128) | unranked (+0.0004) | unranked (-0.0008) | — | #9 (+0.0029) | — |
| Hearsay attribution | 26 | unranked (+0.0384) | unranked (+0.0062) | unranked (+0.0577) | — | #3 (+0.0429) | #4 (has_hearsay) |

Note. Model columns report excess mean |dP(not credible)| versus 5-repeat non-category controls. Categories with n < 30 are unranked. Taglish label ranks correspond to M1 in the next subsection.

[IMAGE]

Fig. 17. Merged predictor scorecard comparing frozen-model Taglish sensitivity (n = 448) and formal-news training associations (n = 17,746).

---

## 7. Chapter IV (New Subsection after IV.G): Predictor Ranking and Collection-Route Check

WHERE: Insert as a new subsection after "### G. Top Predictor and Interpretability Analysis" and before "### H. Model Demonstration".

### Predictor Ranking and Collection-Route Check

Table XX summarizes nested cross-validation performance across the pre-specified predictor blocks on the 152 labeled Taglish posts (34 not credible, 118 credible). Content features alone (M1) reached ROC AUC 0.6270 (Brier 0.1736, log loss 0.5347, accuracy 0.7724 versus majority 0.7763), which exceeded chance in the 1,000-permutation label-shuffle test (p = 0.0480; 47 null AUCs >= 0.6270) but remained weak. Adding each frozen transformer's probability score (M4) yielded zero gain over M1: every M4 minus M1 out-of-bag bootstrap 95% confidence interval spanned zero (-0.0588 to +0.0211 for RoBERTa-Tagalog, -0.0558 to +0.0332 for mBERT, and -0.0613 to +0.0155 for XLM-RoBERTa). Model M2 (content plus engagement) and all M2-subset comparisons could not be fitted because only 95 posts had complete 2026 engagement counts with 14 not-credible cases, failing the pre-set sample guard (n >= 100 and smaller class >= 30).

TABLE XX

NESTED CROSS-VALIDATION PREDICTOR MODEL SUMMARY ON TAGLISH POSTS (N = 152; 20 x 5-FOLD OUTER CV)

| Model Block | Status | n (NC / Cred.) | ROC AUC | Brier | Log Loss | Acc. | Shuffle p | Diff vs. M1 [95% Boot CI] |
|---|---|---|---|---|---|---|---|---|
| M1: Content | Fitted | 152 (34 / 118) | 0.6270 | 0.1736 | 0.5347 | 0.7724 | 0.0480 | — |
| M2: Content + Engagement | Not enough data | 95 (14 / 81) | — | — | — | — | — | — |
| M3: Content + Source | Fitted | 152 (34 / 118) | 0.9035 | 0.0977 | 0.3250 | 0.8527 | 0.0010 | +0.2953 [+0.1606, +0.4486] |
| M4: Content + RoBERTa-Tagalog | Fitted | 152 (34 / 118) | 0.6262 | 0.1748 | 0.5396 | 0.7714 | — | -0.0080 [-0.0588, +0.0211] |
| M4: Content + mBERT | Fitted | 152 (34 / 118) | 0.6243 | 0.1742 | 0.5472 | 0.7714 | — | -0.0035 [-0.0558, +0.0332] |
| M4: Content + XLM-RoBERTa | Fitted | 152 (34 / 118) | 0.6288 | 0.1723 | 0.5293 | 0.7751 | — | -0.0124 [-0.0613, +0.0155] |

Note. Target is y = 1 (not credible). Guard required n >= 100 and at least 30 rows per class.

Table XXI and Figs. 18–19 present the feature importance rankings and odds ratios for M1 and M3. In M1, Tagalog function-word ratio (tl_ratio) and external URL presence (has_url) ranked #1 and #2 and were the only content features whose odds-ratio 95% confidence intervals excluded 1 (tl_ratio OR 0.818 [0.454, 0.979] per 1 SD; has_url OR 0.493 [0.015, 0.770] for 1 versus 0), both associated with lower odds of a not-credible label. Only has_url also had a permutation AUC-drop 95% CI excluding zero (+0.0622 [+0.0031, +0.1256], top-5 share 99.2%). All six remaining content features—question mark, hearsay marker, log word count, exclamation mark, politician mention (OR 0.996 [0.515, 1.888]), and all-caps word ratio—had AUC-drop CIs spanning zero and odds-ratio CIs spanning 1.

TABLE XXI

PREDICTOR IMPORTANCE RANKINGS AND ODDS RATIOS IN M1 AND M3 (N = 152; 34 NOT CREDIBLE)

| Model | Rank | Feature | AUC Drop [95% Boot CI] | Top-5 Share | Odds Ratio [95% Boot CI] |
|---|---|---|---|---|---|
| M1 | 1 | tl_ratio | +0.0831 [-0.0558, +0.1690] | 91.0% | 0.818 [0.454, 0.979] (per 1 SD; CI excludes 1) |
| M1 | 2 | has_url | +0.0622 [+0.0031, +0.1256] | 99.2% | 0.493 [0.015, 0.770] (1 vs. 0; CI excludes 1) |
| M1 | 3 | has_question | +0.0273 [-0.0398, +0.0812] | 78.2% | 1.423 [0.769, 4.992] (1 vs. 0) |
| M1 | 4 | has_hearsay | +0.0231 [-0.0298, +0.0670] | 82.0% | 0.695 [0.028, 1.363] (1 vs. 0) |
| M1 | 5 | log_words | +0.0042 [-0.0864, +0.0638] | 58.6% | 0.909 [0.592, 1.147] (per 1 SD) |
| M1 | 6 | has_exclaim | -0.0105 [-0.0782, +0.0250] | 36.8% | 1.099 [0.337, 3.355] (1 vs. 0) |
| M1 | 7 | mentions_politician | -0.0151 [-0.0895, +0.0211] | 27.4% | 0.996 [0.515, 1.888] (1 vs. 0) |
| M1 | 8 | caps_word_ratio | -0.0227 [-0.1009, +0.0329] | 26.8% | 1.076 [0.666, 1.624] (per 1 SD) |
| M3 | 1 | source_type | +0.2743 [+0.1531, +0.4302] | 100.0% | vs. unknown: news_outlet 0.02 [0.00, 0.12]; ordinary_user 0.07 [0.01, 0.25]; other 0.08 [0.01, 0.24]; politician_or_official 0.05 [0.00, 0.19]; public_figure_or_influencer 0.05 [0.00, 0.19]; page_or_group n/a |
| M3 | 2 | has_url | +0.0230 [+0.0000, +0.0525] | 90.2% | 0.075 [0.014, 0.230] (1 vs. 0; CI excludes 1) |
| M3 | 3 | has_question | +0.0086 [-0.0241, +0.0369] | 55.8% | 3.071 [0.709, 24.058] (1 vs. 0) |
| M3 | 4 | platform | +0.0061 [-0.0178, +0.0487] | 49.4% | facebook vs. x: 2.14 [0.56, 10.57] |

Note. M3 ranks 5–10 (log_words +0.0016, tl_ratio +0.0015, has_exclaim +0.0009, caps_word_ratio +0.0004, mentions_politician -0.0025, has_hearsay -0.0028) all had AUC-drop CIs spanning 0 and odds-ratio CIs spanning 1.

[IMAGE]

Fig. 18. M1 (content) permutation ROC AUC drop importance with 95% out-of-bag bootstrap CIs on Taglish posts (n = 152).

[IMAGE]

Fig. 19. M3 (content plus source) permutation ROC AUC drop importance with 95% out-of-bag bootstrap CIs on Taglish posts (n = 152).

Adding source features (M3) raised ROC AUC from 0.6270 to 0.9035 (p = 0.0010), driven by source_type (AUC drop +0.2743 [+0.1531, +0.4302]). However, the collection-route check demonstrates that source_type cannot be interpreted as an independent predictor of misinformation. As shown in Table XV (Section IV.C), 60 of 62 posts in the fact-check link route had unknown source type (versus 0 of 90 in the no-link route, which comprised 53 news outlets, 15 ordinary users, 14 public figures or influencers, 6 politicians or officials, and 2 pages or groups). Source features alone predicted collection route with ROC AUC 0.9871 (content plus source 0.9945, versus content alone 0.5879). Within-route M1 modeling could not run under the sample guard (62 rows with 29 credible in the fact-check route; 90 rows with 1 not credible in the no-link route). Consequently, source_type reflects how posts were collected and labeled rather than an independent predictor of claim veracity.

---

## 8. Chapter IV.I: Taglish Findings

WHERE: Replace the placeholder "[Taglish findings to be added after annotation.]" at the end of Section IV.I (Summary of Key Findings).

(6) On the 152 AI-labeled Taglish posts (34 not credible, 118 credible; human verification pending), all three frozen transformers and the TF-IDF baseline failed to transfer (0.2434–0.2829 accuracy versus 0.7763 majority baseline; 0.8824–0.9706 not-credible recall), with no significant pairwise differences after Holm correction (p >= 0.5387) and high error confidence even after validation temperature scaling (median 0.9551–0.9659).

(7) Across pre-specified predictor blocks, content cues alone (M1) carried weak signal above chance (ROC AUC 0.6270, permutation p = 0.0480), led by Tagalog function-word share (OR 0.818) and external URL presence (OR 0.493), while adding frozen transformer scores (M4) provided zero gain.

(8) Adding source metadata (M3) raised ROC AUC to 0.9035 (p = 0.0010), but the collection-route check showed that source features predicted collection route at ROC AUC 0.9871 (53.2% not credible with a fact-check link versus 1.1% without), indicating collection-route confounding rather than an independent predictor; engagement (M2) could not be tested due to missingness (n = 95, 14 not credible).

(9) Integrated Gradients faithfulness exceeded random baselines on predicted-not-credible core posts (n = 220), and all three models gave above-proportional attribution to links and tags, emphasis, candidate names, and news outlets.

(10) Swapping Robredo for Duterte flipped 0.209 of XLM-RoBERTa verdicts toward credible, and the 448-post scorecard (Kendall's W = 0.714, p = 0.0360) showed frozen Taglish sensitivity led by emphasis, links/tags, and candidate names rather than the Tagalog function words, numbers/dates, and hearsay cues that predicted formal-news training labels.

---

## 9. Chapter IV.J: Discussion

WHERE: Replace the placeholder "[To be completed after the Taglish results are available.]" in Section IV.J (Discussion).

The central finding of this study is a sharp disconnect between in-domain news classification and out-of-domain Taglish social media detection. Although RoBERTa-Tagalog and XLM-RoBERTa reached 0.9450 and 0.9427 accuracy on the formal-news test set, all three frozen transformers and the TF-IDF baseline collapsed to 0.2434–0.2829 accuracy on the 152 Taglish posts, flagging 89.8% to 95.8% of credible posts as not credible with high confidence. Three converging pieces of evidence explain why the models failed on Taglish. First, the primary training corpus was predominantly formal English news (84.00% English, median 271 words), whereas Taglish posts were short, code-switched social updates (median 34 words; only 1 of 152 test posts reached 100 words). When internal news articles were truncated to 15 words at inference, accuracy fell to 0.6876–0.7131 primarily because credible articles were misclassified as not credible, showing that the models associated brevity with non-credibility. Second, internal training labels reflected publishing outlets rather than claim verification [6], allowing 12-word excerpts to predict internal labels at 0.8188–0.8307 accuracy. Third, frozen-model audits showed that on Taglish posts, transformers relied on surface emphasis, links/tags, outlet names, and candidate names rather than truth cues, and XLM-RoBERTa flipped 0.209 of Robredo-mentioning verdicts toward credible when her name was swapped to Duterte [40].

The collection-route check further clarifies why metadata cannot be mistaken for intrinsic misinformation signals. Although adding source type and platform raised nested cross-validation ROC AUC from 0.6270 in M1 to 0.9035 in M3, source metadata alone predicted whether a post entered via the fact-check link route or the no-link route at ROC AUC 0.9871. Posts collected through fact-check links were 53.2% not credible and overwhelmingly had unknown source types (60 of 62) and missing 2026 engagement (46 of 62), whereas no-link posts were 98.9% credible and came entirely from X with populated source types. Because within-route content models lacked sufficient sample sizes under pre-set guards, M3's high AUC reflects the two-route sampling pipeline rather than a generalizable predictor of falsehood [34].

Answering the title question directly, no single linguistic or transformer feature strongly predicts Taglish election misinformation once provenance confounding is separated. Among post-content cues (M1), predictive signal is weak though above chance (ROC AUC 0.6270, p = 0.0480), led by higher Tagalog function-word share (OR 0.818) and external URL presence (OR 0.493), both associated with lower odds of not-credible labels, while politician mentions had no independent association with label status (OR 0.996). Frozen transformers trained on formal news are statistical ties on Taglish, add zero predictive value over basic content features, and rely on entity and stylistic shortcuts rather than claim veracity.

---

## 10. Chapter V: Summary, Conclusions, Recommendations, Limitations, and AI-Use Statement

WHERE: Replace the paragraph under "### A. Summary of the Study" starting with "This study fine-tuned RoBERTa-Tagalog, mBERT, and XLM-RoBERTa under identical settings".

This study fine-tuned RoBERTa-Tagalog, mBERT, and XLM-RoBERTa under identical settings (single run, seed 42, 128-token limit) alongside a 128-word TF-IDF logistic regression baseline on 25,352 formal Philippine news articles labeled by publishing source credibility. The frozen models were evaluated on a held-out internal test set (n = 3,803) and on a supplementary test set of 152 AI-labeled Taglish posts from the February 8 to May 9, 2022 Philippine presidential election campaign (34 not credible, 118 credible; human verification pending). In addition, nested cross-validation L2 logistic regression ranked pre-specified content, source, and engagement features alongside a collection-route check, while Integrated Gradients faithfulness, category enrichment, counterfactual candidate-name masking and swapping, a 448-post predictor scorecard, and internal subgroup audits examined what the frozen models relied on.

WHERE: Replace the placeholder "[Findings on the supplementary Taglish test set and the Integrated Gradients predictors to be added after annotation.]" in Section V.B (Summary of Findings).

On the 152 AI-labeled Taglish posts, all three frozen transformers and the TF-IDF baseline failed to transfer (0.2434–0.2829 accuracy versus 0.7763 majority accuracy; 0.8824–0.9706 not-credible recall), with no significant pairwise differences after Holm correction (p >= 0.5387) and persistent high error confidence even after temperature scaling (median 0.9551–0.9659). In nested cross-validation, content features alone (M1) achieved weak above-chance prediction (ROC AUC 0.6270, p = 0.0480) led by Tagalog function-word ratio (OR 0.818) and external URL presence (OR 0.493), while adding frozen transformer scores (M4) added zero gain. Adding source metadata (M3) lifted ROC AUC to 0.9035, but the collection-route check showed that source features predicted collection route at ROC AUC 0.9871 (53.2% not credible with a fact-check link versus 1.1% without), and engagement (M2) could not be evaluated due to missingness (n = 95, 14 not credible). Finally, Integrated Gradients faithfulness exceeded random baselines on predicted-not-credible posts, attributed disproportionately to links and tags, emphasis, candidate names, and news outlets, and counterfactual swapping of Robredo to Duterte flipped 0.209 of XLM-RoBERTa verdicts toward credible, diverging from the formal-news cues ranked on the training corpus.

WHERE: Replace items "(3) [Taglish conclusion after the results.]" and "(4) [Integrated Gradients conclusion after the results.]" in Section V.C (Conclusions).

(3) Frozen transformers trained on formal Philippine news do not generalize to short Taglish election posts, collapsing toward predicting not credible at 0.2434–0.2829 accuracy with no statistically significant difference among architectures. Answering the title question, apparent source-type dominance in M3 (ROC AUC 0.9035) reflects two-route collection confounding (route ROC AUC 0.9871) rather than an independent predictor of misinformation, while intrinsic post-content cues carry only weak association led by Tagalog function-word share and external URL presence.

(4) Integrated Gradients, counterfactual name swapping, and the 448-post scorecard show that frozen transformers rely on surface emphasis, links and tags, outlet names, and candidate names—including asymmetric entity sensitivity in XLM-RoBERTa—reflecting source-style and entity shortcuts learned from formal-news training data rather than factual verification [6], [40].

WHERE: Replace the paragraph under "### D. Implications" starting with "For Filipino NLP, a language-specific model did not outperform".

For Filipino NLP, a language-specific model did not outperform a large multilingual model on either formal news or Taglish social media posts, demonstrating that model choice must be validated on target-domain text rather than assumed from pre-training coverage. For misinformation tool builders, high accuracy on source-labeled news corpora is a poor guide to real-world social media performance, and raw or news-calibrated softmax confidence should never be presented as proof of falsehood. For benchmark designers, sampling from fact-checker repositories versus open social searches introduces severe provenance confounding unless collection routes and missingness are decoupled from credibility labels [34].

WHERE: Replace the paragraph under "### E. Recommendations" starting with "Future work should fine-tune on short social media Taglish text".

Future work should: (1) complete independent dual human annotation and third-person tiebreaks on the Taglish batch against the pre-set kappa >= 0.61 standard [25] to validate or replace the current AI-generated labels; (2) decouple dataset sampling from collection route and platform provenance so source metadata and missingness do not confound credibility labels [34]; (3) replace or supplement formal-news training corpora with claim-verified, in-domain Taglish social media posts, run multiple random seeds, evaluate input limits beyond 128 tokens for long threads, collect a long-form Taglish stratum to separate length from register, calibrate confidence on target-domain data, and apply entity-debiasing training objectives [6], [40]; and (4) capture post-level reply threads, comment sentiment, and near-time diffusion ethically during election periods rather than relying on retrospective engagement years later [19], [41].

WHERE: Replace the paragraph under Section V.F (Limitations and Future Work) starting with "This study has several limitations. Each model was trained only once.".

This study has eight principal limitations. First, logistic regression weights, permutation importance drops, and Integrated Gradients attributions measure statistical association or frozen-model sensitivity rather than causal mechanisms [36], [37]. Second, the 152 Taglish labels are AI-generated rather than human-verified; 1 of 20 sampled evidence quotes could not be loaded during lead verification, and human annotation has not yet run (0 human files), leaving AI-human agreement unknown. Third, with n = 152 and only 34 not-credible posts (fewer than 40), statistical power is low, confidence intervals are wide, M2 (n = 95, 14 not credible) and within-route M1 (n = 62 and n = 90) could not be fitted, and only 1 post exceeded 100 words. Fourth, collection routes are nearly separable by source metadata (route ROC AUC 0.9871; 53.2% not credible with a fact-check link versus 1.1% without). Fifth, engagement counts were captured in 2026—four years after the 2022 election—and are missing on 57 of 152 test posts, reflecting post survival and takedowns rather than 2022 reach [19], [35]. Sixth, transformers were truncated at 128 tokens and trained on 84.00% English news (median 271 words) with source-based labels (12-word leakage accuracy 0.8188–0.8307), whereas Taglish posts averaged 34 words median. Seventh, each transformer used a single seed (42) without hyperparameter tuning or Taglish calibration fitting, and RoBERTa-Tagalog and XLM-RoBERTa remained statistically tied internally and on Taglish. Eighth, reply threads and comment sentiment were excluded from the dataset [19].

WHERE: Insert as a new section immediately after Section V.F (Limitations and Future Work) and before "## APPENDIX A. VALIDATION LETTER FOR THE ANNOTATION GUIDE".

## AI-USE STATEMENT

The 152 Taglish test labels were produced by an AI agent (model recorded as Gemini 4 Hydrogen (High), executed in Google Antigravity on December 1–2, 2026), each grounded in an external evidence page opened during that run (a fact-check, news report, or official source, never the social media post itself) accompanied by an exact supporting quote of 15 words or fewer. Rows without opened evidence were skipped, and bot-protected pages were accessed only through archived copies on web.archive.org or republished versions, never by bypassing access controls. Lead checks verified that all binary-labeled rows met the rule and that 19 of 20 sampled quotes matched the live evidence page, while 1 page could not be loaded. Human verification of the labels remains planned and not yet completed; because no human label files exist yet, AI-human agreement is not reported.

In addition, under the thesis group's direction, Claude (Anthropic, via Claude Code) planned the post-defense analyses, wrote task specifications, verified outputs (re-running selected commands and spot-checking evidence quotes), and edited manuscript text. Gemini models in Google Antigravity wrote the post-defense analysis code (feature extraction, predictor ranking, scorecard, Integrated Gradients faithfulness and name swap, subgroup analysis, and evaluation pipeline), produced the AI labels described above, and drafted text blocks. All reported numbers were generated by the project pipeline and traced to saved repository outputs. [Group to add: any additional AI tool disclosures from earlier chapters.]

---

## 11. New References

WHERE: Append to the end of "## REFERENCES", immediately after reference [33].

[34] Y. Verma, "What does 99% accuracy measure? A reproducible audit of shortcut learning in a widely used fake news corpus," arXiv preprint arXiv:2609.25006, 2026.

[35] N. Hoy and T. Koulouri, "An exploration of features to improve the generalisability of fake news detection models," arXiv preprint arXiv:2502.20299, 2025.

[36] A. Fisher, C. Rudin, and F. Dominici, "All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously," Journal of Machine Learning Research, vol. 20, no. 177, pp. 1–81, 2019.

[37] D. Debeer and C. Strobl, "Conditional permutation importance revisited," BMC Bioinformatics, vol. 21, no. 1, Art. no. 307, 2020. doi: 10.1186/s12859-020-03622-2.

[38] A. Vabalas, E. Gowen, E. Poliakoff, and A. J. Casson, "Machine learning algorithm validation with a limited sample size," PLOS ONE, vol. 14, no. 11, Art. no. e0224365, 2019. doi: 10.1371/journal.pone.0224365.

[39] J. DeYoung, S. Jain, N. F. Rajani, E. Lehman, C. Xiong, R. Socher, and B. C. Wallace, "ERASER: A benchmark to evaluate rationalized NLP models," in Proc. 58th Annual Meeting of the Association for Computational Linguistics (ACL), 2020, pp. 4443–4458. doi: 10.18653/v1/2020.acl-main.408.

[40] Y. Zhu, Q. Sheng, J. Cao, S. Li, D. Wang, and F. Zhuang, "Generalizing to the future: Mitigating entity bias in fake news detection," arXiv preprint arXiv:2204.09484, 2022.

[41] R. Suryadikara, S. Verberne, and F. W. Takes, "False news classification and dissemination: The case of the 2019 Indonesian presidential election," in Proc. CIKM 2020 Workshops, CEUR-WS vol. 2699, Paper 37, 2020. [Online]. Available: https://ceur-ws.org/Vol-2699/paper37.pdf

---

## Index of New Tables and Figures

### New Tables (TABLE XV to TABLE XXI)
- TABLE XV: Taglish Test Corpus Composition and Label Counts by Collection Route (N = 152) — Section IV.C
- TABLE XVI: Taglish Test Set Classification Metrics (N = 152; Not Credible = Positive Class) — Section IV (Taglish Test Set Evaluation Results)
- TABLE XVII: Pairwise McNemar Tests and Paired Bootstrap Accuracy Differences on Taglish (N = 152) — Section IV (Taglish Test Set Evaluation Results)
- TABLE XVIII: Candidate-Name Mask and Swap Effects on Matched Taglish Posts (N = 91) — Section IV.G
- TABLE XIX: Merged Predictor Scorecard Across Taglish Sensitivity (N = 448), Training News (N = 17,746), and Taglish Labels (N = 152) — Section IV.G
- TABLE XX: Nested Cross-Validation Predictor Model Summary on Taglish Posts (N = 152; 20 x 5-Fold Outer CV) — Section IV (Predictor Ranking and Collection-Route Check)
- TABLE XXI: Predictor Importance Rankings and Odds Ratios in M1 and M3 (N = 152; 34 Not Credible) — Section IV (Predictor Ranking and Collection-Route Check)

### New Figures (Fig. 12 to Fig. 19)
- Fig. 12.: Word-count distributions of cleaned formal-news training articles versus screened collected social-media posts — Section IV.C
- Fig. 13.: Comparison of the fact-check link and no-link collection routes across the 448 eligible Taglish posts — Section IV.C
- Fig. 14.: Taglish test set accuracy, not-credible F1, and weighted F1 with 95% bootstrap confidence intervals — Section IV (Taglish Test Set Evaluation Results)
- Fig. 15.: Taglish test set confusion matrices across models — Section IV (Taglish Test Set Evaluation Results)
- Fig. 16.: Integrated Gradients category attribution enrichment across models on the 220 core Taglish posts — Section IV.G
- Fig. 17.: Merged predictor scorecard comparing frozen-model Taglish sensitivity and formal-news training associations — Section IV.G
- Fig. 18.: M1 (content) permutation ROC AUC drop importance with 95% out-of-bag bootstrap CIs on Taglish posts — Section IV (Predictor Ranking and Collection-Route Check)
- Fig. 19.: M3 (content plus source) permutation ROC AUC drop importance with 95% out-of-bag bootstrap CIs on Taglish posts — Section IV (Predictor Ranking and Collection-Route Check)
