"""Unit and synthetic end-to-end tests for subgroups/subgroup_analysis.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_metrics import metrics_from  # noqa: E402
import subgroup_analysis as sa  # noqa: E402


def _write_synthetic_dataset(base_dir: Path, n_rows: int = 160) -> tuple[Path, Path, list[str]]:
    """Build synthetic test.csv and 4 model prediction directories with known properties."""
    rng = np.random.default_rng(123)
    rows = []
    markers = []
    # Build varied language ratios, candidate aliases, and lengths.
    for i in range(n_rows):
        pid = f"syn_id_{i:04d}"
        secret_tok = f"SECRET_ROW_TEXT_{i:04d}"
        markers.append(secret_tok)
        label = 0 if i % 3 == 0 else 1

        if i < 12:
            # No function words -> tl_ratio NaN ("none")
            body = "xyzzy qwerty alpha beta"
        elif i < 52:
            # English function words only -> tl_ratio == 0
            body = "the policy of the city is for that plan and this report " * ((i % 4) + 1)
        elif i < 112:
            # Mixed -> 0 < tl_ratio < 0.5
            body = "ang the of and in is to for with on " * ((i % 6) + 2)
        else:
            # Tagalog-dominant -> tl_ratio >= 0.5
            body = "ang ng mga sa na at ay ito si ni para pero the " * ((i % 8) + 2)

        # Inject candidate aliases: marcos >= 100 rows so McNemar runs on marcos, none, any;
        # robredo = 35 rows (30 <= n < 100 -> metrics, no McNemar);
        # moreno = 8 rows (< 30 -> n only).
        cand_part = ""
        if i < 105:
            cand_part += " bbm" if i % 2 == 0 else " Marcos"
        if 10 <= i < 45:
            cand_part += " Leni"
        if 20 <= i < 28:
            cand_part += " Isko"

        text = f"{secret_tok} {body}{cand_part}"
        rows.append({"id": pid, "text": text, "label": label})

    test_csv = base_dir / "test.csv"
    pd.DataFrame(rows).to_csv(test_csv, index=False)

    results_dir = base_dir / "results"
    y_true = np.array([r["label"] for r in rows], dtype=int)
    for idx_m, model in enumerate(sa.MODELS):
        mdir = results_dir / model
        mdir.mkdir(parents=True, exist_ok=True)
        flip_prob = 0.08 + 0.04 * idx_m
        flips = rng.random(n_rows) < flip_prob
        y_pred = np.where(flips, 1 - y_true, y_true)
        prob_cred = np.where(y_pred == 1, 0.9, 0.1)
        # Shuffle prediction order to test id alignment
        order = rng.permutation(n_rows)
        pred_df = pd.DataFrame({
            "id": [rows[k]["id"] for k in order],
            "y_true": y_true[order],
            "y_pred": y_pred[order],
            "prob_credible": prob_cred[order],
        })
        pred_df.to_csv(mdir / "test_predictions.csv", index=False)
        acc = float(np.mean(y_true == y_pred))
        (mdir / "metrics.json").write_text(json.dumps({"accuracy": acc}), encoding="utf-8")

    return test_csv, results_dir, markers


def test_assign_subgroups_exact_bins_and_aliases():
    df = pd.DataFrame([
        {"id": "1", "text": "plain words only", "label": 1},
        {"id": "2", "text": "the and of Marcos", "label": 0},
        {"id": "3", "text": "ang the of and in Leni", "label": 0},
        {"id": "4", "text": "ang ng mga sa Digong", "label": 1},
        {"id": "5", "text": "ang ng the Isko Ping Tito Kiko Manny", "label": 0},
        {"id": "6", "text": "marcoses lenient digonging went home", "label": 1},
        {"id": "7", "text": "one two three four five six seven", "label": 1},
        {"id": "8", "text": "one two three four five six seven eight nine ten", "label": 0},
    ])
    masks, _ = sa.assign_subgroups(df)

    # Language bins
    assert masks["language"]["none"].tolist() == [True, False, False, False, False, True, True, True]
    assert masks["language"]["0"].tolist() == [False, True, False, False, False, False, False, False]
    assert masks["language"]["(0, 0.5)"].tolist() == [False, False, True, False, False, False, False, False]
    assert masks["language"]["[0.5, 1]"].tolist() == [False, False, False, True, True, False, False, False]

    # Candidate aliases (whole-word, POLITICIANS from build_features)
    assert masks["candidate_named"]["marcos"][1]
    assert masks["candidate_named"]["robredo"][2]
    assert masks["candidate_named"]["duterte"][3]
    for grp in ("moreno", "lacson", "sotto", "pangilinan", "pacquiao"):
        assert masks["candidate_named"][grp][4]
    assert not masks["candidate_named"]["any"][5]
    assert masks["candidate_named"]["none"][5]

    # True class
    assert masks["true_class"]["not_credible"].tolist() == [False, True, True, False, True, False, False, True]
    assert masks["true_class"]["credible"].tolist() == [True, False, False, True, False, True, True, False]


def test_join_check_catches_mismatch(tmp_path: Path):
    test_csv, results_dir, _ = _write_synthetic_dataset(tmp_path, n_rows=40)
    # Drop one row from mbert predictions
    mbert_path = results_dir / "mbert" / "test_predictions.csv"
    df_m = pd.read_csv(mbert_path, dtype={"id": str})
    df_m.iloc[:-1].to_csv(mbert_path, index=False)

    with pytest.raises(ValueError, match="Join mismatch"):
        sa.load_and_verify_inputs(test_csv, results_dir)


def test_metrics_bootstrap_and_under_30():
    y_small = np.array([0, 1] * 10)
    preds_small = {m: y_small.copy() for m in sa.MODELS}
    res_small = sa.compute_subgroup_metrics(y_small, preds_small, resamples=50, seed=42)
    assert res_small == {"n": 20, "under_30": True}

    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=80)
    preds = {m: rng.integers(0, 2, size=80) for m in sa.MODELS}
    res_a = sa.compute_subgroup_metrics(y, preds, resamples=200, seed=42)
    res_b = sa.compute_subgroup_metrics(y, preds, resamples=200, seed=42)
    assert res_a == res_b  # deterministic seed

    expected = metrics_from(y, preds["roberta-tagalog"], 0)
    got = res_a["per_model"]["roberta-tagalog"]["metrics"]
    assert got["accuracy"] == pytest.approx(expected["accuracy"])
    assert got["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert got["f1_not_credible"] == pytest.approx(expected["f1_not_credible"])
    assert got["recall_not_credible"] == pytest.approx(expected["recall_not_credible"])

    # Single-class subset (all credible) omits macro_f1, f1_not_credible, recall_not_credible
    y_cred = np.ones(40, dtype=int)
    preds_cred = {m: np.array([1] * 35 + [0] * 5) for m in sa.MODELS}
    res_cred = sa.compute_subgroup_metrics(y_cred, preds_cred, resamples=100, seed=42)
    m_cred = res_cred["per_model"]["roberta-tagalog"]["metrics"]
    assert m_cred["accuracy"] == pytest.approx(35 / 40)
    assert m_cred["macro_f1"] is None
    assert m_cred["f1_not_credible"] is None
    assert m_cred["recall_not_credible"] is None


def test_mcnemar_exact_matches_scipy():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
    p1 = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0])  # right on 0,1,2,3,4,7,8 -> 7 right
    p2 = np.array([0, 1, 1, 0, 1, 1, 0, 1, 0, 1])  # right on 0,2,5,6,7,8,9 -> 7 right
    # b = p1 right & p2 wrong: idx 1,3,4 -> 3; c = p1 wrong & p2 right: idx 5,6,9 -> 3
    res = sa.mcnemar_exact(y, p1, p2)
    assert res["b"] == 3
    assert res["c"] == 3
    assert res["p_value"] == pytest.approx(binomtest(3, 6, 0.5).pvalue)


def test_end_to_end_synthetic_pipeline(tmp_path: Path):
    test_csv, results_dir, secret_markers = _write_synthetic_dataset(tmp_path, n_rows=160)
    out_dir = tmp_path / "out"
    payload = sa.analyze_subgroups(
        test_csv=test_csv,
        results_dir=results_dir,
        out_dir=out_dir,
        resamples=100,
        seed=42,
    )

    json_path = out_dir / "subgroups.json"
    md_path = out_dir / "subgroups.md"
    assert json_path.exists()
    assert md_path.exists()

    # Accuracy check matches metrics.json
    for m in sa.MODELS:
        assert payload["verification"]["join_check"][m]["exact_1to1_match"] is True
        assert payload["verification"]["overall_accuracy_check"][m]["matches_metrics_json"] is True

    # Under-30 rule enforced
    assert payload["subgroups"]["language"]["none"] == {"n": 12, "under_30": True}
    assert payload["subgroups"]["candidate_named"]["moreno"] == {"n": 8, "under_30": True}
    assert payload["name_bias"]["moreno"] == {"n": 8, "under_30": True}

    # McNemar only where n >= 100
    assert "marcos" in payload["mcnemar_exact_n_ge_100"]["candidate_named"]
    assert "robredo" not in payload["mcnemar_exact_n_ge_100"]["candidate_named"]
    assert "moreno" not in payload["mcnemar_exact_n_ge_100"]["candidate_named"]

    # Aggregates only: no text or row ids in outputs
    json_text = json_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")
    for marker in secret_markers[:10]:
        assert marker not in json_text
        assert marker not in md_text
    assert "syn_id_0000" not in json_text
    assert "syn_id_0000" not in md_text

    # All 4 grayscale PNG figures created and grayscale (R == G == B)
    for fig_name in ("fig_language.png", "fig_candidate_named.png", "fig_length.png", "fig_true_class.png"):
        fig_path = out_dir / fig_name
        assert fig_path.exists(), fig_name
        img = mpimg.imread(fig_path)
        assert np.allclose(img[..., 0], img[..., 1], atol=1e-3)
        assert np.allclose(img[..., 1], img[..., 2], atol=1e-3)
