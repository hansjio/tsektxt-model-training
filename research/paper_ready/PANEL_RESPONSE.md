# Panel Comment to Action Mapping

This table maps each defense panel comment and concern to the completed analyses and the corresponding locations in the updated manuscript.

TABLE A1

PANEL COMMENTS AND CONCERNS MAPPED TO COMPLETED ANALYSES AND MANUSCRIPT SECTIONS

| Panel Comment / Concern | What Was Done | Where in Manuscript |
|---|---|---|
| Title says "Top Predictors," yet the earlier draft relied only on Integrated Gradients attributions and candidate names are weak evidence | Separated statistical prediction of Taglish labels (nested cross-validation L2 logistic regression M1–M4) from frozen-model audits; showed content signal is weak (ROC AUC 0.6270, p = 0.0480) and politician mention has OR 0.996 ([0.515, 1.888]) while XLM-RoBERTa flips 0.209 of verdicts when Robredo's name is replaced with Duterte | Ch. I.E; Ch. III.G.5–G.6; Ch. IV.G (TABLE XVIII–XIX); Ch. IV (Predictor Ranking, TABLE XX–XXI); Ch. IV.J; Ch. V.C |
| Include post metadata (engagement, platform, source type, links) and justify missing comment sentiment | Added pre-specified M1–M4 models covering content, platform, source type, external URL presence, and 2026 engagement; documented why M2 could not run under sample guards (n = 95, 14 not credible) and why reply threads and comments were excluded | Ch. I.E; Ch. III.B; Ch. III.G.5; Ch. IV (Predictor Ranking, TABLE XX–XXI); Ch. V.E–V.F |
| Source cues and collection routes may drive results rather than misinformation itself | Contrasted M1 (ROC AUC 0.6270) versus M3 (0.9035) and conducted the collection-route check (53.2% not credible with a fact-check link versus 1.1% without; source route ROC AUC 0.9871); explicitly refused to treat source type as an independent predictor of misinformation | Ch. I.E; Ch. IV.C (TABLE XV, Fig. 13); Ch. IV (Predictor Ranking); Ch. IV.J; Ch. V.C–V.F |
| Internal models may rely on candidate names or outlet style rather than claim truth | Ran Integrated Gradients faithfulness versus random baselines (10%–30%), 11-category attribution enrichment, counterfactual candidate-name masking and swapping (91 matched posts), frozen predictor scorecard (448 Taglish posts plus 17,746 formal-news training rows), and internal subgroup checks (3,803 test articles) | Ch. III.G.6; Ch. IV.G (TABLE XVIII–XIX, Fig. 16–17); Ch. IV.J; Ch. V.C |
| Small sample size, collinearity, and missing engagement data | Used L2 regularization, 20 x 5 repeated nested cross-validation, 500 out-of-bag bootstraps, 1,000 label-shuffle permutations, and pre-set sample guards (n >= 100 and >= 30 per class) that withheld M2 and within-route M1 | Ch. I.E; Ch. III.G.5; Ch. IV (Predictor Ranking, TABLE XX–XXI); Ch. V.F |
| Transparency of Taglish labeling and AI assistance | Documented the AI-agent external-evidence URL and <= 15-word quote protocol, lead audit (100% rule compliance; 19 of 20 sampled quotes verified against live pages, 1 unable to load), absence of human verification (0 human files; Cohen's kappa not reported), and AI supervision roles | Ch. I.E; Ch. III.C.2; Ch. IV.C (TABLE XV); Ch. IV.I; Ch. V.F; AI-Use Statement |
