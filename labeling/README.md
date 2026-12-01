# Taglish Election Post Labeling Guide (One Page)

Labels: **1 = Credible**, **0 = Not credible** (not credible is the positive class).

## 1. Opening and using `labeler.html`
- Double-click `labeler.html` to open it in your web browser (works offline; you only need internet to open post links and verify claims).
- Click **Annotator 1** or **Annotator 2** and type your name.
- **Work in order** starting at Post #1. Posts **1–220** are the core batch; posts after 220 are spares for skipped posts.
- **Work alone**: do not look at, discuss, or share labels with the other annotator.

## 2. How to label each post
1. Click **Open post** and check that the text on the page matches the real post and was posted during **Feb 8 – May 9, 2022**.
   - If the post is gone, the text differs, or it is outside Feb 8 – May 9, 2022 -> click **Skip** and choose the matching reason.
   - Many texts under a "Where to look" link are **quotes taken from the fact-check** (words said in a video or image), sometimes with an English translation in brackets. If the post contains that statement, it **matches**; ignore the bracketed translation and do not skip for it.
   - Another language (for example Ilocano or Cebuano) -> **Skip** (`unsure`) and write `other language` in the note.
   - A **Skip by either annotator removes the post** from the test set.
2. Decide **1 = Credible**, **0 = Not credible**, or **Skip** using the rules below.
3. For **1** or **0**, paste a real **Evidence URL** (starting with `http`, e.g., fact-check article, COMELEC page, or independent news report). A label does **not** count until an evidence URL is entered.
4. **Unsure?** Click **Skip** and choose `unsure`. Never guess.

## 3. Labeling rules
- **Posts with a link under "Where to look (not the answer)"**: first decide **"is this post the false claim, or the debunk?"** The link checks a claim, and the post may be the false claim, a report of it, or the correction:
  - Spreads or endorses the false claim -> **0**.
  - Is the debunk, a correction, or a report accurately stating the claim is false -> **1**.
  - Repeats the claim to question or mock it -> judge what the post asserts, then label.
- **Posts without a fact-check link**: label **1** only if you can confirm the claim from an independent source you paste in the evidence URL box. A news outlet or official account alone is not proof.
- Judge the **claim made in the post**, not its tone, party, or whether you like the candidate. Do not label by writing style, language, or length.
- Opinions, jokes, and questions with no checkable claim -> **Skip** (`opinion or no claim`).

## 4. 10-word and language rules
- Posts under **10 words** are already excluded from the batch.
- Both **Taglish** and **Tagalog / Filipino** posts are in scope.
- Posts that are **fully English** or unrelated to the 2022 Philippine elections -> **Skip** (`fully English` or `off topic`).

## AI-assisted part (agreed with the adviser, 2026-12-01; the paper states it)
- **Posts 1–60:** label them on your own. Do **not** open or ask about any AI suggestion for these posts.
- **Posts 61–220:** the coordinator sends a sheet of AI suggestions with evidence links. **Both annotators** still decide independently: open the evidence, check that it says what the quote says and that it is about this post, then enter **your own** label and evidence URL in the page. Disagree freely. If the evidence does not open or does not fit, find your own or **Skip**.
- Never copy a suggestion without opening its evidence.

## 5. Saving, exporting, and sending your file
- Your browser autosaves as you go, **but always click `Export CSV` at the end of every session** (`labels_a1.csv` or `labels_a2.csv`) and send the exported file to the coordinator.
- To continue on another computer, open `labeler.html`, select your annotator number, and click **Import CSV**.

- **With four annotators (two pairs):** pair A takes posts 1–110 and pair B takes 111–220. Each pair has its own Annotator 1 and 2, and settles the **other** pair's disagreements. The coordinator lists both files after `--a1` (and after `--a2`).

## 6. Third-person tiebreak
- A **third person** (neither Annotator 1 nor Annotator 2) opens `disagreements.csv` (only rows where Annotator 1 and Annotator 2 gave different `0`/`1` labels), reads both evidence links and notes, fills `final_label` (`0` or `1`), `label_source` (evidence URL), and `decided_by`, and returns the file.

## 7. Commands for the coordinator who merges
1. Merge annotator exports (add `--tiebreak disagreements_resolved.csv` once the third person finishes):
   ```bash
   python labeling/merge_labels.py --batch data/external/labeling/batch.csv --a1 labels_a1.csv --a2 labels_a2.csv --out-dir data/external/labeling
   ```
2. Run agreement (`annotation_kappa.py`) and build the clean test set (`clean_annotations.py`):
   ```bash
   python src/annotation_kappa.py --csv data/external/labeling/annotated.csv --out-dir results
   python src/clean_annotations.py --csv data/external/labeling/annotated.csv --out data/external/taglish_test.csv
   ```
