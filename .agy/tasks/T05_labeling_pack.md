# T05: labeling pack (priority batch, offline labeling page, merge script)

- Allow: labeling/*

## Why
Two human annotators must label about 220 Taglish posts each by Friday 2026-12-04. Nothing is labeled yet. They need a fixed priority order, a fast one-post-at-a-time page and a safe merge into the existing pipeline. URGENT: do this simply, with the standard library (pandas allowed).

## Decisions
1. All new files go in `labeling/` (scripts, tests, README). Read-only input: `E:\repos\tsektxt-model-training\data\external\annotation_tab_import.csv` (git-ignored, not in your copy). Never write under `E:\repos\tsektxt-model-training\data\`.
2. `labeling/make_batch.py`: eligible = `screen` != `drop`, `language_check` != `english`, at least 10 words in `text`, `url` starts with http. Flags `--min-words` (10) and `--keep-english`.
3. Two strata: HAS fact-check link (`factcheck_link` starts with http) and NOT. Shuffle each with seed 42, `screen`=`ready` before `check`. Inside the no-link stratum, order so that any prefix is roughly proportional across `source_type`.
4. Output ALL eligible posts in one order: alternate link / no-link while both last, then the rest. Rows 1-220 are the core batch (`--core 220`), later rows are spares for skipped posts.
5. `batch.csv` columns ONLY: `order, core, post_id, url, text, platform, post_date, factcheck_link`. No hint, verdict, screen, source_type or label column. Also `batch_report.json`: filters, excluded counts per reason, counts per stratum overall and in the core. Default output folder `data/external/labeling/`; `--out-dir` to change. In your own run use `.tmp/labeling/`.
6. `labeling/build_tool.py`: reads `batch.csv` and writes ONE self-contained offline `labeler.html` (no external scripts, fonts or requests on load) with the posts embedded safely (post text must never run as HTML or script, including `</script>` inside text).
7. The page: choose "Annotator 1" or "Annotator 2" and type a name; one post at a time with order number; post text; "Open post" link; fact-check link if present, headed "Where to look (not the answer)"; two search links (a Google search limited to verafiles.org, tsek.ph, rappler.com, comelec.gov.ph using the first 12 words; a plain Google search), links open in a new tab.
8. Buttons: `1 = Credible`, `0 = Not credible`, `Skip`. For 0 or 1 an evidence URL (starts with http) is required before it counts. For skip a reason is required: opinion or no claim, post gone or text differs, fully English, off topic, outside Feb 8 - May 9 2022, unsure. Optional note. Back / next / jump to number / next unlabeled; progress "done x of 220 core".
9. Autosave to localStorage (key includes annotator number), survive reload; "Export CSV" (file `labels_a1.csv` or `labels_a2.csv`) and "Import CSV" to resume on another computer. Export columns: `post_id, annotator, annotator_name, label (1, 0 or skip), label_source, skip_reason, notes, labelled_at`. Remind the user to export after each session.
10. The page shows no AI hint, no model output, no other annotator's work, and suggests no label.
11. `labeling/merge_labels.py --batch --a1 --a2 [--tiebreak] --out-dir`: writes `annotated.csv` with `post_id,url,text,platform,post_date,factcheck_link,label_source,annotator_1_label,annotator_2_label,final_label,annotator_notes,label_source_1,label_source_2`, usable as-is by `src/annotation_kappa.py` and `src/clean_annotations.py` (do not change them). `final_label` is filled ONLY from the third person's tiebreak file. `label_source`: tiebreaker's evidence if there is one, else annotator 1's, else annotator 2's. It also writes `disagreements.csv` (post, both labels, both evidence URLs, empty `final_label` and `label_source`, `decided_by`) which the third person fills and passes back as `--tiebreak`. The script never invents or guesses a label.
12. `labeling/README.md`: one page, plain English, for the annotators: how to open the page, the label rules (copy the substance of `E:\repos\tsektxt-thesis\docs\LABELLING_GUIDE.md`, read only), the 10-word and English rules, work in order, work alone, export and send the file, what the third person does, and the two commands for the person who merges.
13. Tests in `labeling/test_labeling.py` with synthetic rows only: filters, column whitelist, prefix balance, HTML escaping, merge, and an end-to-end pass through `annotation_kappa.analyse` and `clean_annotations.clean`.

## Must not
- Label, pre-label, rank by predicted label, or add any verdict hint to any post. Labels are made by humans only.
- Change anything outside `labeling/`. Commit real post text or any file under `.tmp/`.

## Acceptance
1. `python -m pytest labeling/test_labeling.py -q` passes.
2. Real-data run: report states eligible total (lead expects 448, with 98 having a fact-check link); explain any difference.
3. `batch.csv` has exactly the columns in decision 5.
4. Open `labeler.html` in a browser if you can: label, reload, export. Say whether you did.
