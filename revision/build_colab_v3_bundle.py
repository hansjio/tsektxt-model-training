"""Build the slim colab_v3_bundle.zip for Google Colab T4 execution."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ZIP = ROOT / "data" / "external" / "colab_v3_bundle.zip"

FILES = [
    "configs/config.yaml",
    "tests/test_revision_v2_audit.py",
    "tests/test_revision_v3.py",
    "src/text_cleaner.py",
    "src/eval_metrics.py",
    "src/calibrate.py",
    "src/interpret.py",
    "src/interpret_phrases.py",
    "src/entity_mentions.py",
    "src/diagnostics_v2.py",
    "src/train_v2.py",
    "src/evaluate_v2.py",
    "src/analyze_v2_results.py",
    "src/check_val_threshold.py",
    "src/v3_augment.py",
    "src/train_v3.py",
    "src/evaluate_v3.py",
    "data/external/revision_v2_2026-12-07/taglish_test_v2.csv",
    "data/processed/revision_v2_2026-12-07/cleaned.csv",
    "data/processed/revision_v2_2026-12-07/defended_test_exposure.csv",
    "data/processed/revision_v2_2026-12-07/excluded_rows.csv",
    "data/processed/revision_v2_2026-12-07/freeze_report.json",
    "data/processed/revision_v2_2026-12-07/test.csv",
    "data/processed/revision_v2_2026-12-07/train.csv",
    "data/processed/revision_v2_2026-12-07/val.csv",
    "data/processed/revision_v2_2026-12-07_no_boilerplate/boilerplate_ablation_report.json",
    "data/processed/revision_v2_2026-12-07_no_boilerplate/test.csv",
    "data/processed/revision_v2_2026-12-07_no_boilerplate/train.csv",
    "data/processed/revision_v2_2026-12-07_no_boilerplate/val.csv",
    "results/revision_v2_2026-12-07/comparison_v2.json",
    "results/revision_v2_2026-12-07/diagnostics_v2.json",
    "results/revision_v2_2026-12-07/val_threshold_check.json",
]

for m in ("roberta-tagalog", "mbert", "xlmr"):
    for fn in ("val_logits.csv", "test_logits.csv", "test_predictions.csv", "external_predictions.csv"):
        FILES.append(f"results/revision_v2_2026-12-07/{m}/{fn}")


def main() -> None:
    missing = [rel for rel in FILES if not (ROOT / rel).exists()]
    assert not missing, f"Missing files for Colab v3 bundle: {missing}"
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel in FILES:
            z.write(ROOT / rel, rel)
    size_mb = OUT_ZIP.stat().st_size / 1e6
    print(f"Built {OUT_ZIP} ({len(FILES)} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
