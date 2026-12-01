# T02: name-swap audit and IG word categories on the internal test set (Colab)

- Allow: name_audit/*

## Why
The panel said word-level "predictors" may just be politician names that co-occur with a label. This task measures that on the three frozen models. No Taglish labels needed. No training.

## Decisions
1. All new files go in `name_audit/`. Reuse `src/interpret.py` and `src/evaluate_external.py` loading and attribution code by import; do not edit them.
2. Data: the internal test split (3,803 rows). The local copy is `E:\repos\tsektxt-model-training\data\processed\test.csv` (read only, never commit it). Find how the existing Colab notebooks obtain it and do the same.
3. Models: `hansjio/tsektxt-xlmr`, `-roberta-tagalog`, `-mbert`, same max length and preprocessing as evaluation.
4. Fixed alias list per candidate: marcos (marcos, bongbong, BBM), robredo (robredo, leni), duterte (duterte, digong, rodrigo, and "sara" only when directly followed by Duterte), pacquiao (pacquiao), moreno (moreno, isko), lacson (lacson), sotto (sotto), pangilinan (pangilinan, kiko). Whole word; match capitalised or all-caps forms only. Report how many articles match and show 20 sample matches per name.
5. Conditions, on articles with at least one match inside the model's truncated input: (a) mask: every match replaced by `kandidato`; (b) swap: each candidate's names replaced by the surname of the next candidate in the list order above (last wraps to first); (c) control: the same number of capitalised non-name words per article replaced by `kandidato`, chosen with seed 42, not sentence-initial where possible, repeated 5 times and averaged.
6. Report per model and condition: n, share of predictions flipped (with direction), mean absolute and mean signed change in P(not credible), accuracy before and after; bootstrap 95% intervals (1000); paired difference mask-minus-control and swap-minus-control; the same per candidate with n (mark n < 30 as too small).
7. IG categories: stratified sample of 600 test articles (300 per label, seed 42, same for all models). Fixed word categories: politician_name (list above), news_outlet_or_wire (write the list in the code and report it), hearsay (`HEARSAY_TERMS` from `src/build_features.py`), function_word (the two lists there), number, other. Per model: share of total absolute word attribution per category, share of words per category, their ratio, and signed mean attribution toward not credible; bootstrap intervals over articles; report completeness error and unconverged count.
8. Outputs: `results/name_audit/*.json` plus a markdown summary table, written by the script when run in Colab (you do not commit real results). Resume after a Colab disconnect (cache per model and condition).
9. `name_audit/colab_name_audit.ipynb`: T4, run top to bottom, one zip download at the end. It clones the public GitHub repo `hansjio/tsektxt-model-training`; also give a fallback cell that accepts an uploaded zip of `src/` and `name_audit/` (the new code may not be pushed). Estimate the T4 runtime.
10. `name_audit/test_name_audit.py` with a tiny local model or stub (see `tests/test_interpret.py`): matching, swap, control counts, category assignment, a small end-to-end run.

## Must not
- Train or fine-tune anything; use SHAP; touch the Taglish files; write into `results/` or `data/` of the main repo; push.

## Acceptance
1. `python -m pytest name_audit/test_name_audit.py -q` passes.
2. A dry run on at least 20 real test rows with one real model, or an exact statement of why it was impossible.
3. The notebook cells match the script's command-line flags.
