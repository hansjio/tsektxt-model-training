# T26: Name-swap (counterfactual entity substitution) test on the internal test set, with control names

- Allow: name_audit/*; results/name_audit/*

## Why
The panel worried that models link a candidate's name to a label. On Taglish we ran a name swap on only 91 posts (T10). The internal test set has 3,803 articles with far more names, so the test is much stronger there. We also need a control: swapping in a neutral name shows whether the effect is about candidates or about any name change. Inference only, no training. URGENT (deadline 12-06).

## Decisions
1. Read `name_audit/` (code from task T02, tested but never run on real data) and `faithfulness/` (the Taglish name swap: same 8 candidates, alias rules, mask word `kandidato`, cyclic swap map in `results/faithfulness/faithfulness.json` meta). Reuse them; change them only if broken, and say what you changed.
2. Input (read only): `E:\repos\tsektxt-model-training\data\processed\test.csv` (3,803 articles; label 1 = credible, 0 = not credible; not credible is the positive class). Models: the three frozen fine-tuned models as in `src/interpret.py` and the T10 run (max_length 128; only names inside the first 128 tokens count). Python `E:\repos\tsektxt-app\.venv\Scripts\python.exe`, CPU, `torch.set_num_threads(6)` (other jobs run). Cache per article so a rerun resumes. Never write in `data\`.
3. Conditions per article that contains a matched name inside the window: original; mask (name to `kandidato`); cyclic swap (the T10 map); control swap (the candidate name replaced by a fixed neutral name: use "Juan Dela Cruz" for full names and "Dela Cruz" for surnames only, and a second control "Maria Santos" / "Santos"; report both). Keep case style (capitalised or all-caps) as in T10.
4. Per model and condition: flip rate with 95% bootstrap CI over articles (1,000 resamples, seed 42), direction of flips (to not credible / to credible), mean change of P(not credible) with CI, accuracy before and after. Slices: overall, each candidate with n of at least 30, and by true label. Then the key contrast: candidate swap minus control swap (paired, with CI), so effects that exceed a neutral name change are visible.
5. Also report, per candidate, the model's mean P(not credible) on original articles against the true not-credible share in the training split (`data_report/out/name_base_rates.json`), as a descriptive check of the name base rate.
6. Check: the number of articles with matches per candidate must be printed; articles with several different candidates are listed as their own group, not double counted.
7. Outputs in `results/name_audit/` (aggregates only, no article text or IDs): `name_audit_internal.json`, `name_audit_internal.md` (all tables), one figure (png and pdf: flip rate per candidate and model, candidate swap versus control), and `PAPER_BLOCK.md`: at most 400 words, past tense, plus one table, for the paper section on the name test. Name the test with the formal terms "counterfactual entity substitution" (name swap) and "name masking", and say it checks name sensitivity, not truth, association not cause, single seed. Do not cite any source you did not open; if you cite CheckList (Ribeiro et al., 2020, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020) or Zhu et al. (2022, arXiv 2204.09484), open the page and give the link in the report, else write UNVERIFIED.
8. Tests: extend `name_audit/test_name_audit.py` for the control swap and the case-style rule. Commit only the Allow areas.

## Must not
- Retrain or fine-tune; mention SHAP; claim that one model beats another; include article text or IDs; edit other code or results.

## Acceptance
1. Per candidate match counts printed and in the JSON. 2. A rerun from cache gives identical JSON. 3. Tests pass. 4. The report lists runtime and any article that could not be processed.
