# TsekTxt Model Training

Corpus audit, `v2` / `v3` fine-tuning, temperature scaling, external `Taglish-245` calibration, Phrase Integrated Gradients (IG), and manuscript figure/table generation for **TsekTxt** — evaluating **RoBERTa-Tagalog**, **mBERT**, and **XLM-RoBERTa** on Tagalog and Taglish credibility assessment.

4-person undergraduate thesis; I was the technical lead.

- **Sibling repositories (expected side by side under the same parent directory, e.g., `E:\repos\`):**
  - `tsektxt-thesis` (private) — IEEE manuscript, Colab guides, and project notes. The paper is available on request.
  - [`tsektxt-app`](https://github.com/hansjio/tsektxt-app) — FastAPI + Next.js live demo backed by pinned `v2` checkpoints

---

## Core Conventions (`configs/config.yaml`)

- **Random seed:** `42`
- **Maximum sequence length:** `128` subword tokens
- **Label encoding (`positive_label: 0`):** `0` = *not credible* (positive detection target for precision/recall/F1), `1` = *credible*
- **External test set labels (`Taglish-245`):** human-labelled. Two team members independently labelled all 300 posts (96.7% agreement, Cohen's κ = 0.9246), then settled disagreements against evidence. The 245 Taglish posts form the main external test set, and the reported v2 Taglish results use these final labels.
- **Revision v2 Pinned Hugging Face Checkpoints:**
  - `roberta-tagalog` (`jcblaise/roberta-tagalog-base`): [`hansjio/tsektxt-roberta-tagalog`](https://huggingface.co/hansjio/tsektxt-roberta-tagalog) @ `b0ae851645fa55bdaea983d9cdca2a3e1c80660e`
  - `mbert` (`bert-base-multilingual-cased`): [`hansjio/tsektxt-mbert`](https://huggingface.co/hansjio/tsektxt-mbert) @ `f9b77fe071f908e89066148e25f35e9a2b38174e`
  - `xlmr` (`xlm-roberta-base`): [`hansjio/tsektxt-xlmr`](https://huggingface.co/hansjio/tsektxt-xlmr) @ `f31062124cb8754b52899dd180b1af3eca3f3958`

---

## What Is Not in Git (Downloads & Private Data)

Per `.gitignore`, large model checkpoints and raw/processed dataset splits are **not** committed:

1. **Fine-tuned checkpoints (`models/`):**
   - Local inference (`src/predict.py`, `src/interpret.py`) automatically looks in `models/revision_v2_2026-12-07/` first and falls back to downloading the pinned revisions from **Hugging Face Hub** above (~1.5–2.5 GB total, cached in the Hugging Face cache directory).
   - Training and tokenization download base architectures automatically from Hugging Face Hub (`jcblaise/roberta-tagalog-base`, `bert-base-multilingual-cased`, `xlm-roberta-base`).
2. **Master corpus & local splits (`data/raw/`, `data/processed/`, `data/external/`):**
   - Dataset splits are excluded to protect source corpus redistribution terms.
   - To re-run Stage 1–2 corpus preparation from scratch, obtain the audited master workbook `[WHOLESAM] Thesis Datasets_update1.xlsx` (SHA-256: `55ce299368b4bf563f6e4ef058f642d9cd321c2a768bb0e1c3c2ce5ee54ec6e9`) under `../tsektxt-thesis/data/` and run the `revision/` scripts below.

---

## Setup

**Recommended Python:** **3.12** (3.11/3.13 compatible; Python `3.14`/`3.15` lack prebuilt `pyyaml`/`sentencepiece` wheels in some environments). On **macOS (Apple Silicon & Intel)**, install Python 3.12 with Homebrew (`brew install python@3.12`) before creating `.venv`. GPU training and corpus-level Integrated Gradients were run on **Google Colab T4**; local Windows/macOS CPU setup is sufficient for corpus audits, TF-IDF baselines, external calibration metrics, figure/table/Word export generation, and the full 14-test `pytest` suite.

```bash
git clone https://github.com/hansjio/tsektxt-model-training.git
cd tsektxt-model-training
python3.12 -m venv .venv
```

Activate `.venv` and install dependencies:

```bash
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> Optional: install `python-docx` if you also want to re-export `TsekTxt_Manuscript_V2.docx` via `revision/export_manuscript_docx.py`.

---

## Reproduction Pipeline

### 1. Corpus Audit & Split Freeze (requires master workbook in `../tsektxt-thesis/data/`)

Run in sequence from `tsektxt-model-training`:

```bash
python revision/prepare_candidates.py
python revision/trace_primary_labels.py
python revision/resolve_held_sources.py
python revision/audit_primary_text.py
python revision/audit_text_overlap.py
python revision/freeze_primary_corpus.py
python revision/audit_supplementary_metadata.py
python revision/build_boilerplate_ablation.py
python revision/prepare_v2_eval_inputs.py
python revision/check_primary_audit.py
```

### 2. Local Baseline & GPU Fine-Tuning (Colab T4)

- **TF-IDF + Logistic Regression baseline (CPU):**
  ```bash
  python src/baseline_v2.py
  ```
- **Transformer training, temperature scaling, external eval, & Phrase IG (Colab T4):**
  - Run `notebooks/colab_revision_v2.ipynb` (and `notebooks/colab_cell7_resume.ipynb` if resuming Cell 7).
  - Underlying modules live in `src/train_v2.py`, `src/calibrate.py`, `src/evaluate_v2.py`, `src/diagnostics_v2.py`, `src/interpret.py`, `src/interpret_phrases.py`, `src/text_cleaner.py`, `src/entity_mentions.py`, and `src/eval_metrics.py`.
- **v3 counterfactual entity/stylistic de-biasing pilot (Colab T4):**
  - Build bundle locally with `python revision/build_colab_v3_bundle.py`, then run `notebooks/colab_revision_v3.ipynb` (`src/v3_augment.py`, `src/train_v3.py`, `src/evaluate_v3.py`).

### 3. Calibration Audit, Stage 7 Reports, Figures, App Sync, & Manuscript Export

After placing Colab outputs under `results/revision_v2_2026-12-07/` and `results/revision_v3_2026-12-07/`:

```bash
python revision/compute_external_calibration.py
python src/analyze_v2_results.py
python revision/build_stage7_reports.py
python revision/make_v2_figures.py
python revision/build_app_research_json.py
python revision/export_manuscript_docx.py   # requires python-docx
```

---

## Verification Tests

```bash
python -m pytest -v tests/test_revision_v2_audit.py tests/test_revision_v3.py
```

*(PyTorch-dependent tests skip automatically if `torch` is not installed in the active Python environment.)*

Pre-revision archived notebooks and documentation remain under `data/external/_superseded/pre_revision_2026-12-06/`.
