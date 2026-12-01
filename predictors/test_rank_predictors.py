"""Synthetic-data unit and integration tests for predictors/rank_predictors.py."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_features import NEVER_FEATURES  # noqa: E402
from predictors.rank_predictors import (  # noqa: E402
    CONTENT_FEATURES,
    ENGAGEMENT_FEATURES,
    FORBIDDEN_COLUMNS,
    SOURCE_FEATURES,
    FoldPreprocessor,
    _assert_no_forbidden_features,
    check_guard,
    evaluate_nested_cv,
    run_label_shuffle_test,
    run_pipeline,
)


def _make_synthetic_dataset(
    tmp_path: Path,
    n: int = 240,
    seed: int = 42,
    planted_hearsay: bool = True,
    missing_engagement_frac: float = 0.25,
    include_leaks: bool = True,
) -> tuple[Path, Path, Path, Path]:
    """Generate synthetic annotation import, cleaned labels, and two model prediction CSVs."""
    rng = np.random.default_rng(seed)

    # Half with factcheck_link (route=1), half without (route=0)
    has_fc = np.array([1] * (n // 2) + [0] * (n - n // 2))
    rng.shuffle(has_fc)

    if planted_hearsay:
        # Plant strong signal on has_hearsay (y=1 means NOT credible -> label=0)
        y = rng.binomial(1, 0.5, size=n)
        hearsay_flag = np.where(
            rng.random(n) < 0.90,
            y,
            1 - y,
        )
    else:
        # Completely random labels independent of all features
        y = rng.binomial(1, 0.5, size=n)
        hearsay_flag = rng.integers(0, 2, size=n)

    # clean_annotations convention: label 1 = credible (y=0), 0 = not credible (y=1)
    label = 1 - y

    platforms = rng.choice(["facebook", "x", "tiktok", ""], size=n, p=[0.60, 0.30, 0.02, 0.08])
    source_types = rng.choice(
        ["individual", "news_outlet", "politician_or_official", "satire_rare", ""],
        size=n,
        p=[0.45, 0.30, 0.15, 0.02, 0.08],
    )

    tl_words = ["ang", "ng", "mga", "sa", "na", "at", "ay", "ito", "para", "pero"]
    en_words = ["the", "of", "and", "to", "in", "is", "that", "for", "with", "on"]
    politicians = ["Marcos", "Robredo", "Duterte", "Pacquiao", ""]

    feat_rows = []
    label_rows = []
    eval_ext_rows = []
    predict_rows = []

    for i in range(n):
        pid = f"post_{i:04d}"
        url = f"https://example.com/posts/{i}"
        n_tok = int(rng.integers(12, 45))
        toks = []
        # Mix Tagalog and English function words (leave some rows with 0 function words for NaN tl_ratio)
        if i % 10 != 0:
            n_tl = int(rng.integers(1, 5))
            n_en = int(rng.integers(1, 5))
            toks.extend(rng.choice(tl_words, size=n_tl).tolist())
            toks.extend(rng.choice(en_words, size=n_en).tolist())
        while len(toks) < n_tok:
            toks.append("balita" if rng.random() < 0.5 else "update")

        if hearsay_flag[i] == 1:
            toks.append(rng.choice(["daw", "umano", "diumano"]))
        if rng.random() < 0.25:
            pol = rng.choice(politicians[:-1])
            toks.append(pol)
        if rng.random() < 0.2:
            toks.append("URGENT")
        if rng.random() < 0.2:
            toks.append("https://news.example.org/item")

        text = " ".join(toks)
        if rng.random() < 0.3:
            text += "!"
        if rng.random() < 0.25:
            text += "?"

        miss_eng = rng.random() < missing_engagement_frac
        react = "" if miss_eng else str(int(rng.integers(0, 5000)))
        share = "" if miss_eng else str(int(rng.integers(0, 1000)))
        comm = "" if miss_eng else str(int(rng.integers(0, 500)))

        fc_url = f"https://factcheck.example.org/{i}" if has_fc[i] == 1 else ""

        row = {
            "post_id": pid,
            "platform": platforms[i],
            "source_type": source_types[i],
            "collector": f"collector_{i % 3}" if not include_leaks else f"leak_collector_{y[i]}",
            "url": url,
            "text": text,
            "post_date": "2022-05-01",
            "reactions_count": react,
            "shares_reposts_count": share,
            "comments_count": comm,
            "factcheck_link": fc_url,
            "all_factcheck_urls": fc_url,
        }
        if include_leaks:
            for nf in NEVER_FEATURES:
                if nf not in row:
                    row[nf] = f"secret_{y[i]}"
            row["final_label"] = str(int(label[i]))
            row["label"] = str(int(label[i]))

        feat_rows.append(row)
        label_rows.append({
            "id": i,
            "post_id": pid,
            "url": url,
            "text": text,
            "label": int(label[i]),
        })

        # Simulate evaluate_external.py output (joined by id)
        p_nc = float(np.clip(0.2 + 0.6 * y[i] + rng.normal(0, 0.15), 0.01, 0.99))
        p_cred = 1.0 - p_nc
        eval_ext_rows.append({
            "id": i,
            "y_true": int(label[i]),
            "y_pred": int(p_cred >= 0.5),
            "prob_credible": round(p_cred, 6),
        })

        # Simulate predict.py --csv output (joined by post_id)
        p_cred2 = float(np.clip(0.5 + rng.normal(0, 0.2), 0.01, 0.99))
        predict_rows.append({
            "id": i,
            "post_id": pid,
            "url": url,
            "text": text,
            "label": int(label[i]),
            "mbert_p_credible": round(p_cred2, 6),
            "mbert_p_credible_raw": round(p_cred2, 6),
            "mbert_pred": int(p_cred2 >= 0.5),
        })

    feat_path = tmp_path / "features_import.csv"
    lbl_path = tmp_path / "taglish_test.csv"
    ext_pred_path = tmp_path / "xlmr_external_predictions.csv"
    pred_csv_path = tmp_path / "mbert_predictions.csv"

    pd.DataFrame(feat_rows).to_csv(feat_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(label_rows).to_csv(lbl_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(eval_ext_rows).to_csv(ext_pred_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(predict_rows).to_csv(pred_csv_path, index=False, encoding="utf-8-sig")
    return feat_path, lbl_path, ext_pred_path, pred_csv_path


def test_features_md_matches_code():
    """Acceptance 3: feature list in code equals predictors/FEATURES.md."""
    md_path = ROOT / "predictors" / "FEATURES.md"
    text = md_path.read_text(encoding="utf-8")
    assert "2026-12-01" in text

    # Extract backticked feature names in the first column of markdown tables per section
    def _extract_table_features(section_header: str) -> list[str]:
        sec_idx = text.index(section_header)
        sub = text[sec_idx:]
        m = re.search(r"\| Feature \|[^\n]*\n\|---\|[^\n]*\n((?:\|[^\n]+\n)+)", sub)
        assert m, f"Table not found in section: {section_header}"
        rows = m.group(1).strip().splitlines()
        feats = []
        for r in rows:
            first_col = r.split("|")[1].strip()
            feats.append(first_col.strip("`"))
        return feats

    assert _extract_table_features("## Content block") == CONTENT_FEATURES
    assert _extract_table_features("## Engagement block") == ENGAGEMENT_FEATURES
    assert _extract_table_features("## Source block") == SOURCE_FEATURES
    assert _extract_table_features("## Optional model score block") == ["P(not credible)"]

    # Check all NEVER_FEATURES + explicitly named forbidden columns appear in Never features section & FORBIDDEN_COLUMNS
    never_sec = text.split("## Never features", 1)[1]
    for col in list(NEVER_FEATURES) + ["factcheck_link", "collector", "post_id"]:
        assert col in never_sec, f"Missing never feature in FEATURES.md: {col}"
        assert col in FORBIDDEN_COLUMNS, f"Missing never feature in FORBIDDEN_COLUMNS: {col}"


def test_planted_predictor_ranked_first_and_outputs(tmp_path: Path):
    """Planted predictor ranks first; outputs (JSON, MD, figures) are written and marked SYNTHETIC."""
    feat_path, lbl_path, ext_pred_path, pred_csv_path = _make_synthetic_dataset(
        tmp_path, n=260, seed=42, planted_hearsay=True, missing_engagement_frac=0.20, include_leaks=True
    )
    out_dir = tmp_path / "out_planted"
    res = run_pipeline(
        features_csv=str(feat_path),
        labels_csv=str(lbl_path),
        model_preds=[("xlmr", str(ext_pred_path)), ("mbert", str(pred_csv_path))],
        out_dir=str(out_dir),
        n_perm=25,
        n_boot=12,
        n_repeats=2,
        seed=42,
        synthetic=True,
    )

    assert res["synthetic"] is True
    assert res["heading"] == "association with the human label, not cause"

    m1 = res["models"]["M1_content"]
    assert m1["status"] == "fitted"
    assert m1["ranking"][0]["feature"] == "has_hearsay"
    assert m1["ranking"][0]["importance_auc_drop"] > 0.05
    assert m1["metrics"]["roc_auc"] > 0.75

    # M2, M3, M4, and M2_subset_* all present and fitted
    for key in [
        "M1_content",
        "M2_content_engagement",
        "M3_content_source",
        "M4_content_xlmr",
        "M4_content_mbert",
        "M2_subset_content",
        "M2_subset_content_source",
        "M2_subset_content_engagement_source",
    ]:
        assert key in res["models"]
        assert res["models"][key]["status"] == "fitted"
        fig_name = res["models"][key]["figure"]
        assert (out_dir / fig_name).exists()
        assert (out_dir / fig_name.replace(".png", ".pdf")).exists()

    # Outputs exist and carry SYNTHETIC warning
    assert (out_dir / "ranking.json").exists()
    md_text = (out_dir / "ranking.md").read_text(encoding="utf-8")
    assert "SYNTHETIC" in md_text
    assert "Association with the Human Label, Not Cause" in md_text
    loaded = json.loads((out_dir / "ranking.json").read_text(encoding="utf-8"))
    assert loaded["synthetic"] is True

    # Label shuffle test finds signal p < 0.05
    assert res["label_shuffle_tests"]["M1_content"]["p_value"] < 0.05

    # Collection route check populated
    rc = res["collection_route_check"]
    assert set(rc["label_counts_per_route"].keys()) == {"with_factcheck_link", "without_factcheck_link"}
    assert "content" in rc["predicting_route"]
    assert "with_factcheck_link" in rc["m1_within_route"]


def test_random_labels_shuffle_p_gt_005(tmp_path: Path):
    """Random labels produce non-significant label-shuffle p > 0.05."""
    feat_path, lbl_path, _, _ = _make_synthetic_dataset(
        tmp_path, n=220, seed=101, planted_hearsay=False, missing_engagement_frac=0.0, include_leaks=True
    )
    out_dir = tmp_path / "out_random"
    res = run_pipeline(
        features_csv=str(feat_path),
        labels_csv=str(lbl_path),
        model_preds=[],
        out_dir=str(out_dir),
        n_perm=25,
        n_boot=10,
        n_repeats=2,
        seed=42,
        synthetic=True,
    )
    # Even with leaky NEVER_FEATURES / collector / post_id in the CSV, random labels remain near chance
    for m_key in ("M1_content", "M2_content_engagement", "M3_content_source"):
        assert res["models"][m_key]["metrics"]["roc_auc"] < 0.65
        assert res["label_shuffle_tests"][m_key]["p_value"] > 0.05


def test_guard_triggers_and_small_class_warning(tmp_path: Path):
    """Guard blocks n < 100 or minor class < 30; warns when minor class is 30..39."""
    # n < 100
    g_small_n = check_guard(np.array([0] * 45 + [1] * 45))
    assert not g_small_n["allowed"]
    assert g_small_n["status"] == "not_enough_data"

    # n >= 100, minor class < 30
    g_small_cls = check_guard(np.array([0] * 90 + [1] * 25))
    assert not g_small_cls["allowed"]
    assert g_small_cls["status"] == "not_enough_data"

    # n >= 100, minor class in [30, 39] -> allowed with warning
    g_warn = check_guard(np.array([0] * 85 + [1] * 35))
    assert g_warn["allowed"]
    assert g_warn["status"] == "fitted"
    assert g_warn["warning"] is not None and "40" in g_warn["warning"]

    # End-to-end guard trigger inside run_pipeline (n = 80)
    feat_path, lbl_path, _, _ = _make_synthetic_dataset(tmp_path, n=80, seed=7)
    out_dir = tmp_path / "out_guard"
    res = run_pipeline(
        features_csv=str(feat_path),
        labels_csv=str(lbl_path),
        out_dir=str(out_dir),
        n_perm=10,
        n_boot=10,
        n_repeats=2,
        seed=42,
        synthetic=True,
    )
    assert res["models"]["M1_content"]["status"] == "not_enough_data"
    assert res["models"]["M1_content"]["ranking"] is None
    assert res["models"]["M1_content"]["counts"]["n"] == 80
    assert res["label_shuffle_tests"]["M1_content"]["status"] == "not_enough_data"
    assert not list(out_dir.glob("fig_*.png"))


def test_no_never_feature_enters(tmp_path: Path):
    """All NEVER_FEATURES and forbidden columns are rejected and never enter any model."""
    for bad_col in sorted(FORBIDDEN_COLUMNS):
        with pytest.raises(AssertionError):
            _assert_no_forbidden_features(["log_words", bad_col])
        with pytest.raises(AssertionError):
            FoldPreprocessor(["log_words", bad_col])

    with pytest.raises(AssertionError):
        _assert_no_forbidden_features(["log_words", "arbitrary_unlisted_feature"])

    # Also verify none appear in pipeline output definitions even when present in input CSV
    feat_path, lbl_path, _, _ = _make_synthetic_dataset(tmp_path, n=140, seed=19, include_leaks=True)
    res = run_pipeline(
        features_csv=str(feat_path),
        labels_csv=str(lbl_path),
        out_dir=str(tmp_path / "out_noleak"),
        n_perm=5,
        n_boot=10,
        n_repeats=2,
        seed=42,
        synthetic=True,
    )
    used_feats = set()
    for m in res["models"].values():
        used_feats.update(m["features"])
    assert not used_feats.intersection(FORBIDDEN_COLUMNS)


def test_preprocessing_rare_categories_and_tl_imputation():
    """Rare categories (<5 rows) collapse to 'other', blanks to 'unknown', and tl_ratio imputes median."""
    df = pd.DataFrame({
        "log_words": [2.0] * 12,
        "tl_ratio": [0.2, 0.4, 0.8, np.nan, 0.6, 0.2, 0.4, 0.8, 0.6, 0.4, 0.2, 0.8],
        "platform": ["facebook"] * 6 + ["x"] * 3 + ["", ""] + ["tiktok"],
        "source_type": ["individual"] * 5 + ["news_outlet"] * 5 + ["rare_a", "rare_b"],
    })
    prep = FoldPreprocessor(["log_words", "tl_ratio", "platform", "source_type"]).fit(df)
    # tl_ratio median of non-NaN [0.2,0.4,0.8,0.6,0.2,0.4,0.8,0.6,0.4,0.2,0.8] = 0.4
    assert prep.tl_median == pytest.approx(0.4)
    # 'x' (3), ''->'unknown' (2), 'tiktok' (1) all have <5 rows so collapse to 'other'
    assert prep.cat_columns["platform"] == ["facebook", "other"]
    assert prep.cat_columns["source_type"] == ["individual", "news_outlet", "other"]

    Z = prep.transform(df)
    # Row 3 had NaN tl_ratio -> imputed to training median -> standardized value equals row 1 (which is 0.4)
    assert Z[3, prep.col_slices["tl_ratio"].start] == pytest.approx(Z[1, prep.col_slices["tl_ratio"].start])


def test_label_mismatch_with_model_pred_fails(tmp_path: Path):
    """Mismatched y_true in --model-pred vs --labels raises SystemExit."""
    feat_path, lbl_path, ext_pred_path, _ = _make_synthetic_dataset(tmp_path, n=120, seed=55)
    ext_df = pd.read_csv(ext_pred_path)
    ext_df.loc[0, "y_true"] = 1 - int(ext_df.loc[0, "y_true"])
    bad_pred = tmp_path / "bad_pred.csv"
    ext_df.to_csv(bad_pred, index=False)

    with pytest.raises(SystemExit):
        run_pipeline(
            features_csv=str(feat_path),
            labels_csv=str(lbl_path),
            model_preds=[("xlmr", str(bad_pred))],
            out_dir=str(tmp_path / "out_bad"),
            n_perm=5,
            n_boot=10,
            n_repeats=2,
            seed=42,
            synthetic=True,
        )
