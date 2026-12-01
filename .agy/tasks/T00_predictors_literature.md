# T00: literature on predictors beyond words, plus a critique of our plan

- Allow: research/*

## Why
The defense panel said our title's "top predictors" is unsupported: word-level Integrated Gradients (IG) can pick up politician names that happen to co-occur with a label. We need published evidence on which non-word signals (engagement, source, links) predict misinformation and how others rank them, plus an independent critique of our plan, before we build anything.

## Our plan (to critique)
Three frozen classifiers (RoBERTa-Tagalog, mBERT, XLM-R) were fine-tuned on Filipino/English news. The test set is a few hundred human-labelled 2022 Philippine election posts from X and Facebook (Taglish/Tagalog). Labels: 1 = credible, 0 = not credible, grounded in fact-checks.

"Top predictors" at three levels:
- (a) content: IG summed into fixed word categories (names, numbers, hearsay markers like *daw/umano*, intensifiers, punctuation, code-switching), plus an entity-swap test (mask or swap politician names, count prediction flips);
- (b) source: poster type, platform, link in post;
- (c) engagement: reactions, shares and comments in fixed bins, captured in 2026, about 40% missing.

These are ranked with a regularised logistic regression (about 10 features, cross-validated, odds ratios with CIs, label-shuffle test, ranking shown with and without source features). No retraining. Comments are not collected.

## Decisions
1. Find 10 to 15 sources from 2017 to 2026, peer-reviewed or arXiv, in these groups:
   - (A) misinformation detection using social-context, engagement, user or source features, including the FakeNewsNet line of work;
   - (B) Philippine, Southeast Asian, Tagalog/Taglish or other low-resource election misinformation;
   - (C) shortcut learning, spurious entity or source cues in fake-news classifiers, and entity masking or counterfactual tests;
   - (D) at least two on feature importance with small samples (regularised logistic regression, permutation tests).
2. For each source give: the full reference; a DOI or link you opened; dataset and n; which features; how importance was measured; the main finding in at most 2 sentences; one limitation relevant to us.
3. Write a critique of our plan with these headings: strengths; weaknesses; missing features we could compute from what we already have; problems with n of a few hundred and with 40% missing engagement; whether "predictors" is defensible wording or should be reworded (give 2 or 3 title or wording options).
4. End with a ranked list of at most 6 concrete recommendations, each tied to a source.
5. Output: `research/T00_predictors_literature.md`, at most 2,500 words, with one summary table of the sources.

## Must not
- Invent sources, numbers or quotes. Anything not opened is marked UNVERIFIED.
- Recommend SHAP (the group dropped it) or retraining the transformers.
- Change any file outside `research/`.

## Acceptance
1. The file exists, has at least 10 sources, and each has a DOI or a working link.
2. Every group A–D has at least two sources.
3. The critique and recommendation sections exist; each recommendation cites a source from the table.
