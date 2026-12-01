"""Build the researcher verification and results review pack (Excel + UTF-8 BOM CSVs).

Reads all inputs read-only and exports `review_pack.xlsx` plus one CSV per sheet
into `--out-dir`. Never modifies `data/` and never recomputes model results.

Usage:
    python review_pack/build_review_pack.py --out-dir .tmp/review_pack
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

MODELS_ORDER = ("roberta-tagalog", "mbert", "xlmr", "baseline-tfidf")
MODEL_COL_PREFIX = {
    "roberta-tagalog": "roberta_tagalog",
    "mbert": "mbert",
    "xlmr": "xlmr",
    "baseline-tfidf": "baseline_tfidf",
}
PRIVATE_BANNER = "PRIVATE: local use by the research team only; do not upload or share publicly."
DEFAULT_MIN_WORDS = 10

SHEET_ORDER = (
    "README",
    "TEST_SET",
    "NOT_LABELLED",
    "FUNNEL",
    "PREDICTIONS",
    "MODEL_METRICS",
    "PREDICTOR_RANKING",
    "IG_AND_AUDITS",
    "INTERNAL_RESULTS",
    "VERIFY_FULL",
    "VERIFY_BLIND",
)

VERIFY_BLIND_FORBIDDEN_SUBSTRINGS = (
    "ai_",
    "evidence",
    "quote",
    "confidence",
    "factcheck",
    "label_origin",
    "label_source",
    "label_provenance",
)


def detect_default_data_root() -> Path:
    """Locate the repository root containing `data/external/taglish_final`."""
    here = Path(__file__).resolve()
    candidates = [here.parents[1]]
    if len(here.parents) > 3:
        candidates.append(here.parents[3])
    candidates.append(Path(r"E:\repos\tsektxt-model-training"))
    for cand in candidates:
        if (cand / "data" / "external" / "taglish_final").exists():
            return cand
    return here.parents[1]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file with UTF-8 BOM handling, returning empty list if missing."""
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Any:
    """Read a JSON file if it exists, else return None."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel_source(path: Path, data_root: Path) -> str:
    """Format a path relative to `data_root` with forward slashes when possible."""
    try:
        return path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _prob_not_credible(prob_credible_val: Any) -> float | str:
    s = _clean_str(prob_credible_val)
    if not s:
        return ""
    return round(1.0 - float(s), 6)


def _ci_bounds(ci: list[Any] | None) -> tuple[Any, Any]:
    if isinstance(ci, list) and len(ci) == 2:
        return ci[0], ci[1]
    return "", ""


def _resolve_ai_csvs(
    ai_csvs_arg: list[str] | None,
    ai_dir: Path,
    taglish_report: dict | None,
) -> list[Path]:
    """Resolve AI CSV paths oldest-to-newest so latest row wins per post_id."""
    if ai_csvs_arg:
        return [Path(p) for p in ai_csvs_arg]
    if taglish_report and isinstance(taglish_report.get("inputs"), dict):
        rep_paths = taglish_report["inputs"].get("ai_csvs") or []
        resolved: list[Path] = []
        for rp in rep_paths:
            p = Path(rp)
            if p.exists():
                resolved.append(p)
            else:
                cand = ai_dir / p.name
                if cand.exists():
                    resolved.append(cand)
        if resolved:
            return resolved
    if ai_dir.exists():
        return sorted(ai_dir.glob("ai_*.csv"), key=lambda p: p.name)
    return []


def _load_ai_lookup(ai_paths: list[Path]) -> tuple[dict[tuple[str, str], dict], dict[str, tuple[str, dict]]]:
    """Load AI CSVs indexed by `(filename, post_id)` and latest-wins `post_id`."""
    by_file_pid: dict[tuple[str, str], dict] = {}
    latest_by_pid: dict[str, tuple[str, dict]] = {}
    for p in ai_paths:
        for row in read_csv_rows(p):
            pid = _clean_str(row.get("post_id"))
            if not pid:
                continue
            by_file_pid[(p.name, pid)] = row
            latest_by_pid[pid] = (p.name, row)
    return by_file_pid, latest_by_pid


def _load_removals_by_pid(removals_csv: Path) -> dict[str, list[str]]:
    """Index passage removal reasons by `post_id`."""
    out: dict[str, list[str]] = {}
    for row in read_csv_rows(removals_csv):
        pid = _clean_str(row.get("post_id"))
        reason = _clean_str(row.get("reason"))
        if pid and reason:
            out.setdefault(pid, []).append(reason)
    return out


def _index_by_pid_and_pair(rows: list[dict[str, str]]) -> tuple[dict[tuple[str, str], dict], dict[str, dict]]:
    by_pair: dict[tuple[str, str], dict] = {}
    by_pid: dict[str, dict] = {}
    for row in rows:
        pid = _clean_str(row.get("post_id"))
        url = _clean_str(row.get("url"))
        if not pid:
            continue
        by_pair[(pid, url)] = row
        by_pid.setdefault(pid, row)
    return by_pair, by_pid


def _join_notes(*parts: tuple[str, str]) -> str:
    items = []
    for label, val in parts:
        cleaned = _clean_str(val)
        if cleaned:
            items.append(f"{label}: {cleaned}")
    return "; ".join(items)


def _find_predictions_csv(model: str, results_taglish_dir: Path, taglish_dir: Path) -> Path | None:
    """Locate saved `external_predictions.csv` in `results/taglish` or `taglish_final`."""
    for base in (results_taglish_dir, taglish_dir):
        cand = base / model / "external_predictions.csv"
        if cand.exists():
            return cand
    return None


def _find_metrics_json(model: str, results_taglish_dir: Path, taglish_dir: Path) -> Path | None:
    for base in (results_taglish_dir, taglish_dir):
        cand = base / model / "external_metrics.json"
        if cand.exists():
            return cand
    return None


def _find_taglish_json(filename: str, results_taglish_dir: Path, taglish_dir: Path) -> Path | None:
    for base in (results_taglish_dir, taglish_dir):
        cand = base / filename
        if cand.exists():
            return cand
    return None


def build_readme_rows(
    paths: dict[str, Any],
    data_root: Path,
    taglish_report: dict | None,
    agreement: dict | None,
    build_date: str,
    command_str: str,
    notes: list[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build README sheet documenting privacy, label coding, sheets, and provenance."""
    headers = ["section", "item", "value", "source"]
    rep_src = rel_source(paths["taglish_dir"] / "taglish_test.report.json", data_root)
    agr_src = rel_source(paths["taglish_dir"] / "agreement.json", data_root)

    n_usable = (taglish_report or {}).get("rows_out", "")
    lc = (taglish_report or {}).get("label_counts", {})
    n_nc = lc.get("0_not_credible", "")
    n_cred = lc.get("1_credible", "")
    agr_status = (agreement or {}).get("status", "unknown")
    agr_note = (agreement or {}).get("note", "")

    rows = [
        {"section": "PRIVACY", "item": "notice", "value": PRIVATE_BANNER, "source": "review_pack_policy"},
        {"section": "BUILD", "item": "build_date_utc", "value": build_date, "source": "build_review_pack.py"},
        {"section": "BUILD", "item": "command", "value": command_str, "source": "cli_invocation"},
        {
            "section": "LABEL_CODING",
            "item": "coding",
            "value": "1 = credible, 0 = not credible; not credible (0) is the positive class for metrics, predictions, predictors, and IG.",
            "source": rep_src,
        },
        {
            "section": "LABEL_PROVENANCE",
            "item": "how_labels_were_made",
            "value": (
                "Labels were assigned by an AI agent that opened each evidence page and extracted an exact "
                "quote of 15 words or fewer (evidence_opened=yes). Human verification is not yet done."
            ),
            "source": f"{rep_src}; {agr_src}",
        },
        {
            "section": "LABEL_PROVENANCE",
            "item": "human_agreement_status",
            "value": f"status={agr_status}; {agr_note}".strip("; "),
            "source": agr_src,
        },
        {
            "section": "BATCH_MEANING",
            "item": "core_vs_spare",
            "value": (
                "batch.csv orders 1-220 are core=1 (98 with fact-check link + 122 stratified without fact-check link); "
                "orders 221-448 are core=0 (spare posts without fact-check link used to reach target usable count). "
                f"Current usable labelled posts: {n_usable} ({n_nc} not credible, {n_cred} credible)."
            ),
            "source": f"{rel_source(paths['batch_csv'], data_root)}; {rep_src}",
        },
    ]

    sheet_descriptions = [
        ("README", "Overview, privacy notice, label coding, label provenance, batch meaning, build metadata."),
        ("TEST_SET", "One row per labelled post in taglish_test.csv with evidence, AI metadata, collection route, source, engagement."),
        ("NOT_LABELLED", "Eligible batch posts without usable labels (skip reasons) plus earlier excluded/rejected posts."),
        ("FUNNEL", "Stage-by-stage candidate and internal-dataset counts copied from saved report JSONs."),
        ("PREDICTIONS", "Per-post true label, predicted class, P(not credible) raw & calibrated, and correct yes/no for 4 models."),
        ("MODEL_METRICS", "External Taglish accuracy, precision, recall, F1 with CIs, confusion matrices, McNemar-Holm, length bins."),
        ("PREDICTOR_RANKING", "Models M1-M4 AUC, shuffle p-values, feature importance, odds ratios with CIs, collection-route check."),
        ("IG_AND_AUDITS", "IG faithfulness, category enrichment, name swap audit, scorecard consensus, and top IG words."),
        ("INTERNAL_RESULTS", "Internal formal-news test metrics, bootstrap CIs, leakage, truncation/domain-shift, calibration, fit."),
        ("VERIFY_FULL", "TEST_SET verification columns plus empty human_label_1, human_label_2, agree, notes (1/0/skip dropdowns)."),
        ("VERIFY_BLIND", "Same posts without any AI/label/evidence columns, only order, url, platform, text and empty human columns."),
    ]
    for sname, desc in sheet_descriptions:
        rows.append({"section": "SHEET", "item": sname, "value": desc, "source": "review_pack_schema"})

    for idx, note in enumerate(notes, start=1):
        rows.append({"section": "BUILD_NOTE", "item": f"note_{idx}", "value": note, "source": "build_review_pack.py"})

    return headers, rows


def build_test_set_rows(
    paths: dict[str, Any],
    data_root: Path,
    ai_by_file_pid: dict[tuple[str, str], dict],
    ai_latest_by_pid: dict[str, tuple[str, dict]],
    import_by_pair: dict[tuple[str, str], dict],
    import_by_pid: dict[str, dict],
    lang_check_by_pid: dict[str, dict],
    removals_by_pid: dict[str, list[str]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build TEST_SET sheet with one row per labelled post."""
    headers = [
        "id",
        "order",
        "post_id",
        "batch",
        "url",
        "platform",
        "post_date",
        "text",
        "label",
        "label_name",
        "evidence_url",
        "evidence_quote",
        "ai_model",
        "ai_date",
        "ai_confidence",
        "ai_claim_checked",
        "ai_reason",
        "note",
        "check_note",
        "collection_route_factcheck_link",
        "factcheck_link",
        "source_type",
        "source_account",
        "reactions_count",
        "shares_reposts_count",
        "comments_count",
        "ai_source_file",
        "source",
    ]
    tt_path = paths["taglish_dir"] / "taglish_test.csv"
    tt_src = rel_source(tt_path, data_root)
    imp_src = rel_source(paths["import_csv"], data_root)
    ai_dir_src = rel_source(paths["ai_dir"], data_root)

    rows: list[dict[str, Any]] = []
    for r in read_csv_rows(tt_path):
        pid = _clean_str(r.get("post_id"))
        url = _clean_str(r.get("url"))
        ai_file = _clean_str(r.get("ai_source_file"))
        ai_row = ai_by_file_pid.get((ai_file, pid))
        if ai_row is None and pid in ai_latest_by_pid:
            ai_file, ai_row = ai_latest_by_pid[pid]
        ai_row = ai_row or {}

        imp_row = import_by_pair.get((pid, url)) or import_by_pid.get(pid) or {}
        lc_row = lang_check_by_pid.get(pid, {})

        lbl_str = _clean_str(r.get("label"))
        lbl_int = int(lbl_str) if lbl_str in ("0", "1") else lbl_str
        lbl_name = "credible" if lbl_str == "1" else ("not_credible" if lbl_str == "0" else "")

        core_val = _clean_str(r.get("core"))
        batch_name = "core" if core_val == "1" else ("spare" if core_val == "0" else "")
        fc_link = _clean_str(r.get("factcheck_link"))
        fc_route = "yes" if fc_link.lower().startswith("http") else "no"

        note = _join_notes(
            ("annotator_notes", imp_row.get("annotator_notes", "")),
            ("merge_notes", imp_row.get("merge_notes", "")),
            ("text_removal", "; ".join(removals_by_pid.get(pid, []))),
        )
        check_note = _join_notes(
            ("screen", imp_row.get("screen", "")),
            ("screen_reasons", imp_row.get("screen_reasons", "")),
            ("language_check", imp_row.get("language_check", "")),
            ("language_check_note", lc_row.get("note", "")),
        )

        ev_url = _clean_str(ai_row.get("ai_evidence_url")) or _clean_str(r.get("label_source"))
        src_str = f"{tt_src}; {ai_dir_src}/{ai_file}" if ai_file else tt_src
        if imp_row:
            src_str += f"; {imp_src}"

        rows.append({
            "id": _clean_str(r.get("id")),
            "order": int(_clean_str(r.get("order"))) if _clean_str(r.get("order")).isdigit() else _clean_str(r.get("order")),
            "post_id": pid,
            "batch": batch_name,
            "url": url,
            "platform": _clean_str(r.get("platform")),
            "post_date": _clean_str(r.get("post_date")),
            "text": r.get("text", ""),
            "label": lbl_int,
            "label_name": lbl_name,
            "evidence_url": ev_url,
            "evidence_quote": _clean_str(ai_row.get("ai_evidence_quote")),
            "ai_model": _clean_str(r.get("ai_model")) or _clean_str(ai_row.get("ai_model")),
            "ai_date": _clean_str(r.get("ai_date")) or _clean_str(ai_row.get("ai_date")),
            "ai_confidence": _clean_str(ai_row.get("ai_confidence")),
            "ai_claim_checked": _clean_str(ai_row.get("ai_claim_checked")),
            "ai_reason": _clean_str(ai_row.get("ai_reason")),
            "note": note,
            "check_note": check_note,
            "collection_route_factcheck_link": fc_route,
            "factcheck_link": fc_link,
            "source_type": _clean_str(r.get("source_type")) or _clean_str(imp_row.get("source_type")),
            "source_account": _clean_str(r.get("source_account")) or _clean_str(imp_row.get("source_account")),
            "reactions_count": _clean_str(r.get("reactions_count")) or _clean_str(imp_row.get("reactions_count")),
            "shares_reposts_count": _clean_str(r.get("shares_reposts_count")) or _clean_str(imp_row.get("shares_reposts_count")),
            "comments_count": _clean_str(r.get("comments_count")) or _clean_str(imp_row.get("comments_count")),
            "ai_source_file": ai_file,
            "source": src_str,
        })
    return headers, rows


def _batch_exclusion_reason(row: dict[str, str], min_words: int = DEFAULT_MIN_WORDS) -> tuple[str, str]:
    """Replicate `labeling/make_batch.py` exclusion rules without altering data."""
    screen = _clean_str(row.get("screen")).lower()
    lang = _clean_str(row.get("language_check")).lower()
    words = len(_clean_str(row.get("text")).split())
    url_ok = _clean_str(row.get("url")).lower().startswith("http")

    fails = []
    if screen == "drop":
        fails.append("screen_drop")
    if lang == "english":
        fails.append("language_english")
    if words < min_words:
        fails.append(f"below_{min_words}_words")
    if not url_ok:
        fails.append("missing_or_non_http_url")
    primary = fails[0] if fails else "not_selected_unknown"
    return primary, "; ".join(fails)


def build_not_labelled_rows(
    paths: dict[str, Any],
    data_root: Path,
    ai_latest_by_pid: dict[str, tuple[str, dict]],
    import_by_pair: dict[tuple[str, str], dict],
    import_by_pid: dict[str, dict],
    lang_check_by_pid: dict[str, dict],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build NOT_LABELLED sheet across eligible rejects and pre-batch exclusions."""
    headers = [
        "stage",
        "post_id",
        "order",
        "batch",
        "url",
        "platform",
        "post_date",
        "text",
        "primary_reason",
        "all_reasons",
        "ai_label",
        "ai_reason",
        "screen",
        "screen_reasons",
        "language_hint",
        "language_check",
        "word_count",
        "note",
        "source",
    ]
    rows: list[dict[str, Any]] = []

    batch_rows = read_csv_rows(paths["batch_csv"])
    batch_by_pid = {_clean_str(r.get("post_id")): r for r in batch_rows if _clean_str(r.get("post_id"))}
    batch_pairs = {(_clean_str(r.get("post_id")), _clean_str(r.get("url"))) for r in batch_rows if _clean_str(r.get("post_id"))}
    rej_path = paths["taglish_dir"] / "taglish_test.rejects.csv"
    rej_src = rel_source(rej_path, data_root)
    batch_src = rel_source(paths["batch_csv"], data_root)
    ai_dir_src = rel_source(paths["ai_dir"], data_root)

    # 1. Eligible posts in batch.csv with no usable label (taglish_test.rejects.csv)
    for r in read_csv_rows(rej_path):
        pid = _clean_str(r.get("post_id"))
        b_row = batch_by_pid.get(pid, {})
        url = _clean_str(r.get("url")) or _clean_str(b_row.get("url"))
        imp_row = import_by_pair.get((pid, url)) or import_by_pid.get(pid) or {}
        ai_file, ai_row = ai_latest_by_pid.get(pid, ("", {}))
        lc_row = lang_check_by_pid.get(pid, {})

        core_val = _clean_str(b_row.get("core"))
        batch_name = "core" if core_val == "1" else ("spare" if core_val == "0" else "")
        skip_reason = _clean_str(ai_row.get("skip_reason"))
        rej_reason = _clean_str(r.get("reason"))
        primary = skip_reason or rej_reason
        all_reasons = _join_notes(("reject_reason", rej_reason), ("skip_reason", skip_reason))

        text_val = r.get("text") or b_row.get("text") or ""
        src_parts = [rej_src]
        if b_row:
            src_parts.append(batch_src)
        if ai_file:
            src_parts.append(f"{ai_dir_src}/{ai_file}")

        rows.append({
            "stage": "eligible_unlabelled",
            "post_id": pid,
            "order": _clean_str(b_row.get("order")),
            "batch": batch_name,
            "url": url,
            "platform": _clean_str(b_row.get("platform")) or _clean_str(imp_row.get("platform")),
            "post_date": _clean_str(b_row.get("post_date")) or _clean_str(imp_row.get("post_date")),
            "text": text_val,
            "primary_reason": primary,
            "all_reasons": all_reasons,
            "ai_label": _clean_str(ai_row.get("ai_label")),
            "ai_reason": _clean_str(ai_row.get("ai_reason")),
            "screen": _clean_str(imp_row.get("screen")),
            "screen_reasons": _clean_str(imp_row.get("screen_reasons")),
            "language_hint": _clean_str(imp_row.get("language_hint")),
            "language_check": _clean_str(imp_row.get("language_check")),
            "word_count": len(_clean_str(text_val).split()),
            "note": _join_notes(("merge_notes", imp_row.get("merge_notes", "")), ("lang_note", lc_row.get("note", ""))),
            "source": "; ".join(src_parts),
        })

    # 2. Posts in annotation_tab_import.csv excluded before batch.csv
    imp_path = paths["import_csv"]
    imp_src = rel_source(imp_path, data_root)
    imp_rows = read_csv_rows(imp_path)
    imp_pairs_seen = {(_clean_str(r.get("post_id")), _clean_str(r.get("url"))) for r in imp_rows}
    for r in imp_rows:
        pid = _clean_str(r.get("post_id"))
        url = _clean_str(r.get("url"))
        if (pid, url) in batch_pairs:
            continue
        primary, all_fails = _batch_exclusion_reason(r)
        lc_row = lang_check_by_pid.get(pid, {})
        text_val = r.get("text", "")
        rows.append({
            "stage": "excluded_from_batch",
            "post_id": pid,
            "order": "",
            "batch": "",
            "url": _clean_str(r.get("url")),
            "platform": _clean_str(r.get("platform")),
            "post_date": _clean_str(r.get("post_date")),
            "text": text_val,
            "primary_reason": primary,
            "all_reasons": all_fails,
            "ai_label": "",
            "ai_reason": "",
            "screen": _clean_str(r.get("screen")),
            "screen_reasons": _clean_str(r.get("screen_reasons")),
            "language_hint": _clean_str(r.get("language_hint")),
            "language_check": _clean_str(r.get("language_check")),
            "word_count": len(_clean_str(text_val).split()),
            "note": _join_notes(("merge_notes", r.get("merge_notes", "")), ("lang_note", lc_row.get("note", ""))),
            "source": imp_src,
        })

    # 3. Posts in candidate_screening.csv / merged_for_annotation.csv left out before annotation_tab_import.csv
    scr_path = paths["screening_csv"]
    mrg_path = paths["merged_csv"]
    scr_src = rel_source(scr_path, data_root)
    mrg_src = rel_source(mrg_path, data_root)
    scr_rows = read_csv_rows(scr_path)
    mrg_rows = read_csv_rows(mrg_path)
    mrg_by_pid = {_clean_str(r.get("post_id")): r for r in mrg_rows if _clean_str(r.get("post_id"))}
    for idx, s_row in enumerate(scr_rows):
        pid = _clean_str(s_row.get("post_id"))
        m_row = mrg_rows[idx] if idx < len(mrg_rows) and _clean_str(mrg_rows[idx].get("post_id")) == pid else mrg_by_pid.get(pid, {})
        url = _clean_str(m_row.get("url"))
        if (pid, url) in imp_pairs_seen:
            continue
        sr = _clean_str(s_row.get("screen_reasons"))
        primary = sr.split(";")[0].strip() if sr else "left_out_before_tab"
        text_val = m_row.get("text", "")
        rows.append({
            "stage": "excluded_before_tab",
            "post_id": pid,
            "order": "",
            "batch": "",
            "url": url,
            "platform": _clean_str(m_row.get("platform")),
            "post_date": _clean_str(m_row.get("collection date")),
            "text": text_val,
            "primary_reason": primary,
            "all_reasons": sr,
            "ai_label": "",
            "ai_reason": "",
            "screen": _clean_str(s_row.get("screen")),
            "screen_reasons": sr,
            "language_hint": _clean_str(s_row.get("language_hint")),
            "language_check": "",
            "word_count": _clean_str(s_row.get("words")) or len(_clean_str(text_val).split()),
            "note": _clean_str(m_row.get("merge_notes")),
            "source": f"{scr_src}; {mrg_src}" if m_row else scr_src,
        })

    # 4. Pre-merge rejects (merged_for_annotation.rejects.csv)
    mrg_rej_path = paths["merged_rejects_csv"]
    mrg_rej_src = rel_source(mrg_rej_path, data_root)
    for r in read_csv_rows(mrg_rej_path):
        reason = _clean_str(r.get("reason"))
        rows.append({
            "stage": "rejected_before_merge",
            "post_id": "",
            "order": "",
            "batch": "",
            "url": _clean_str(r.get("url")),
            "platform": "",
            "post_date": _clean_str(r.get("date")),
            "text": "",
            "primary_reason": reason,
            "all_reasons": reason,
            "ai_label": "",
            "ai_reason": "",
            "screen": "drop",
            "screen_reasons": reason,
            "language_hint": "",
            "language_check": "",
            "word_count": 0,
            "note": _join_notes(("collect_source", r.get("source", "")), ("rating", r.get("rating", "")), ("evidence_url", r.get("evidence_url", ""))),
            "source": mrg_rej_src,
        })

    return headers, rows


def build_funnel_rows(paths: dict[str, Any], data_root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Build FUNNEL sheet by copying counts directly from saved report JSONs."""
    headers = ["funnel", "stage_order", "stage", "metric", "count", "detail", "source"]
    rows: list[dict[str, Any]] = []

    def add(funnel: str, order: int, stage: str, metric: str, count: Any, detail: str, src: str) -> None:
        if count is None or count == "":
            return
        rows.append({
            "funnel": funnel,
            "stage_order": order,
            "stage": stage,
            "metric": metric,
            "count": count,
            "detail": detail,
            "source": src,
        })

    # External Taglish funnel
    mrg_rep_p = paths["merged_report_json"]
    mrg_rep = read_json(mrg_rep_p)
    if mrg_rep:
        s = rel_source(mrg_rep_p, data_root)
        rej = mrg_rep.get("rejected") or {}
        add("external_taglish", 1, "pre_merge_rejects", "total_rejected_before_merge", sum(rej.values()), json.dumps(rej), s)
        add("external_taglish", 2, "merged_candidates", "unique_posts", mrg_rep.get("unique_posts"), f"duplicates_merged={mrg_rep.get('duplicates_merged')}", s)
        add("external_taglish", 3, "merged_candidates", "with_text", mrg_rep.get("with_text"), f"needs_text={mrg_rep.get('needs_text')}", s)

    cand_p = paths["data_report_dir"] / "candidate_funnel.json"
    cand = read_json(cand_p)
    if cand and isinstance(cand.get("stages"), dict):
        s = rel_source(cand_p, data_root)
        st = cand["stages"]
        if "screening_csv" in st:
            sc = st["screening_csv"]
            add("external_taglish", 4, "candidate_screening", "usable_ready_plus_check", sc.get("n_usable"), f"ready={sc.get('ready')}, check={sc.get('check')}, dropped={sc.get('dropped')}", s)
        if "annotation_tab_import" in st:
            ati = st["annotation_tab_import"]
            add("external_taglish", 5, "annotation_tab_import", "n_in_tab", ati.get("n_in_tab"), f"left_out_no_text={ati.get('left_out_no_text')}, left_out_outside_window={ati.get('left_out_outside_window')}", s)

    batch_rep_p = paths["labeling_dir"] / "batch_report.json"
    batch_rep = read_json(batch_rep_p)
    if batch_rep:
        s = rel_source(batch_rep_p, data_root)
        add("external_taglish", 6, "batch_filtering", "rows_in", batch_rep.get("rows_in"), "", s)
        add("external_taglish", 7, "batch_filtering", "rows_excluded", batch_rep.get("rows_excluded"), json.dumps(batch_rep.get("excluded_counts", {})), s)
        add("external_taglish", 8, "batch_filtering", "rows_eligible", batch_rep.get("rows_eligible"), f"core={batch_rep.get('core_rows')}, spares={batch_rep.get('spare_rows')}", s)

    tt_rep_p = paths["taglish_dir"] / "taglish_test.report.json"
    tt_rep = read_json(tt_rep_p)
    if tt_rep:
        s = rel_source(tt_rep_p, data_root)
        add("external_taglish", 9, "ai_labeling", "unique_ai_post_ids", tt_rep.get("unique_ai_post_ids"), f"total_ai_rows_read={tt_rep.get('total_ai_rows_read')}", s)
        for reason, cnt in (tt_rep.get("pre_filter_rejects") or {}).items():
            add("external_taglish", 10, "post_labeling_rejects", reason, cnt, "", s)
        lc = tt_rep.get("label_counts") or {}
        add("external_taglish", 11, "final_taglish_test_set", "rows_out", tt_rep.get("rows_out"), f"not_credible={lc.get('0_not_credible')}, credible={lc.get('1_credible')}, t03_guard_passed={tt_rep.get('t03_guard', {}).get('passed')}", s)

    # Internal formal-news funnel
    tf_p = paths["data_report_dir"] / "training_funnel.json"
    tf = read_json(tf_p)
    if tf:
        s = rel_source(tf_p, data_root)
        raw = tf.get("raw") or {}
        cln = tf.get("cleaning") or {}
        fin = tf.get("final_cleaned") or {}
        add("internal_formal_news", 1, "raw", "total", raw.get("n"), f"credible_1={raw.get('credible_1')}, not_credible_0={raw.get('not_credible_0')}", s)
        add("internal_formal_news", 2, "cleaning", "total_dropped", cln.get("total_dropped"), json.dumps(cln.get("drops_by_reason", {})), s)
        add("internal_formal_news", 3, "final_cleaned", "total", fin.get("n"), f"credible_1={fin.get('credible_1')}, not_credible_0={fin.get('not_credible_0')}", s)
        for idx, split_name in enumerate(("train", "val", "test"), start=4):
            sp = (tf.get("splits") or {}).get(split_name) or {}
            add("internal_formal_news", idx, f"split_{split_name}", "total", sp.get("n"), f"credible_1={sp.get('credible_1')}, not_credible_0={sp.get('not_credible_0')}", s)

    return headers, rows


def build_predictions_rows(paths: dict[str, Any], data_root: Path) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """Build PREDICTIONS sheet joining saved per-model external predictions to taglish_test.csv."""
    headers = ["id", "order", "post_id", "label", "label_name"]
    for m in MODELS_ORDER:
        px = MODEL_COL_PREFIX[m]
        headers.extend([
            f"{px}_pred",
            f"{px}_pred_name",
            f"{px}_p_not_credible_raw",
            f"{px}_p_not_credible_calibrated",
            f"{px}_correct",
        ])
    headers.append("source")

    tt_path = paths["taglish_dir"] / "taglish_test.csv"
    tt_rows = read_csv_rows(tt_path)

    preds_by_model: dict[str, dict[str, dict]] = {}
    pred_sources: list[str] = [rel_source(tt_path, data_root)]
    notes: list[str] = []
    for m in MODELS_ORDER:
        p_csv = _find_predictions_csv(m, paths["results_taglish_dir"], paths["taglish_dir"])
        if p_csv is None:
            notes.append(f"PREDICTIONS: missing external_predictions.csv for {m}.")
            preds_by_model[m] = {}
            continue
        pred_sources.append(rel_source(p_csv, data_root))
        preds_by_model[m] = {_clean_str(r.get("id")): r for r in read_csv_rows(p_csv)}

    src_str = "; ".join(pred_sources)
    rows: list[dict[str, Any]] = []
    for r in tt_rows:
        rid = _clean_str(r.get("id"))
        lbl_str = _clean_str(r.get("label"))
        row_out: dict[str, Any] = {
            "id": rid,
            "order": int(_clean_str(r.get("order"))) if _clean_str(r.get("order")).isdigit() else _clean_str(r.get("order")),
            "post_id": _clean_str(r.get("post_id")),
            "label": int(lbl_str) if lbl_str in ("0", "1") else lbl_str,
            "label_name": "credible" if lbl_str == "1" else ("not_credible" if lbl_str == "0" else ""),
            "source": src_str,
        }
        for m in MODELS_ORDER:
            px = MODEL_COL_PREFIX[m]
            pr = preds_by_model[m].get(rid)
            if not pr:
                row_out[f"{px}_pred"] = ""
                row_out[f"{px}_pred_name"] = ""
                row_out[f"{px}_p_not_credible_raw"] = ""
                row_out[f"{px}_p_not_credible_calibrated"] = ""
                row_out[f"{px}_correct"] = ""
                continue
            yp = _clean_str(pr.get("y_pred"))
            yt = _clean_str(pr.get("y_true")) or lbl_str
            row_out[f"{px}_pred"] = int(yp) if yp in ("0", "1") else yp
            row_out[f"{px}_pred_name"] = "credible" if yp == "1" else ("not_credible" if yp == "0" else "")
            row_out[f"{px}_p_not_credible_raw"] = _prob_not_credible(pr.get("prob_credible"))
            row_out[f"{px}_p_not_credible_calibrated"] = _prob_not_credible(pr.get("prob_credible_calibrated"))
            row_out[f"{px}_correct"] = "yes" if yp == yt else "no"
        rows.append(row_out)

    return headers, rows, notes


def build_model_metrics_rows(paths: dict[str, Any], data_root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Build MODEL_METRICS sheet from results/taglish/*.json."""
    headers = [
        "section",
        "model",
        "item",
        "n",
        "accuracy",
        "accuracy_ci95_lo",
        "accuracy_ci95_hi",
        "precision_not_credible",
        "recall_not_credible",
        "f1_not_credible",
        "f1_not_credible_ci95_lo",
        "f1_not_credible_ci95_hi",
        "macro_f1",
        "weighted_f1",
        "weighted_f1_ci95_lo",
        "weighted_f1_ci95_hi",
        "cm_tn",
        "cm_fp",
        "cm_fn",
        "cm_tp",
        "extra",
        "source",
    ]
    rows: list[dict[str, Any]] = []

    def empty_row(section: str, model: str, item: str, source: str) -> dict[str, Any]:
        d = {h: "" for h in headers}
        d["section"] = section
        d["model"] = model
        d["item"] = item
        d["source"] = source
        return d

    boot_p = _find_taglish_json("external_bootstrap_ci.json", paths["results_taglish_dir"], paths["taglish_dir"])
    boot = read_json(boot_p) if boot_p else None
    boot_src = rel_source(boot_p, data_root) if boot_p else ""

    # 1. Overall model metrics + CIs + confusion matrices
    for m in MODELS_ORDER:
        mp = _find_metrics_json(m, paths["results_taglish_dir"], paths["taglish_dir"])
        if mp is None:
            continue
        md = read_json(mp)
        m_src = rel_source(mp, data_root)
        b_model = ((boot or {}).get("per_model") or {}).get(m) or {}
        row = empty_row("overall_metrics", m, "all_posts", f"{m_src}; {boot_src}" if boot_src else m_src)
        row["n"] = md.get("n", "")
        row["accuracy"] = md.get("accuracy", "")
        row["accuracy_ci95_lo"], row["accuracy_ci95_hi"] = _ci_bounds(b_model.get("accuracy_ci95"))
        row["precision_not_credible"] = md.get("precision_not_credible", "")
        row["recall_not_credible"] = md.get("recall_not_credible", "")
        row["f1_not_credible"] = md.get("f1_not_credible", "")
        row["f1_not_credible_ci95_lo"], row["f1_not_credible_ci95_hi"] = _ci_bounds(b_model.get("f1_not_credible_ci95"))
        row["macro_f1"] = md.get("macro_f1", "")
        row["weighted_f1"] = md.get("weighted_f1", "")
        row["weighted_f1_ci95_lo"], row["weighted_f1_ci95_hi"] = _ci_bounds(b_model.get("weighted_f1_ci95"))
        cm = md.get("confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible")
        if isinstance(cm, list) and len(cm) == 2:
            row["cm_tn"], row["cm_fp"] = cm[0][0], cm[0][1]
            row["cm_fn"], row["cm_tp"] = cm[1][0], cm[1][1]
        rows.append(row)

    # 2. Paired bootstrap accuracy differences
    if boot and isinstance(boot.get("paired_accuracy_difference"), dict):
        for pair, pdiff in boot["paired_accuracy_difference"].items():
            row = empty_row("paired_bootstrap_diff", pair, "accuracy_diff", boot_src)
            row["n"] = boot.get("n", "")
            row["accuracy"] = pdiff.get("mean", "")
            row["accuracy_ci95_lo"], row["accuracy_ci95_hi"] = _ci_bounds(pdiff.get("ci95"))
            row["extra"] = f"ci_excludes_zero={pdiff.get('ci_excludes_zero')}; resamples={boot.get('resamples')}"
            rows.append(row)

    # 3. McNemar with Holm
    mcn_p = _find_taglish_json("external_mcnemar_holm.json", paths["results_taglish_dir"], paths["taglish_dir"])
    mcn = read_json(mcn_p) if mcn_p else None
    if mcn:
        mcn_src = rel_source(mcn_p, data_root)
        for t in mcn.get("tests") or []:
            row = empty_row("mcnemar_holm", t.get("pair", ""), "pairwise_test", mcn_src)
            row["n"] = mcn.get("n", "")
            row["extra"] = (
                f"b={t.get('b')}; c={t.get('c')}; p={t.get('p')}; "
                f"family={t.get('family')}; p_holm={t.get('p_holm')}; "
                f"significant_holm_0.05={t.get('significant_holm_0.05')}; note={t.get('note', '')}"
            )
            rows.append(row)

    # 4. Length bins
    lb_p = _find_taglish_json("external_length_bins.json", paths["results_taglish_dir"], paths["taglish_dir"])
    lb = read_json(lb_p) if lb_p else None
    if lb:
        lb_src = rel_source(lb_p, data_root)
        for m, bins in (lb.get("models") or {}).items():
            for bin_name, stats in bins.items():
                row = empty_row("length_bins", m, bin_name, lb_src)
                row["n"] = stats.get("n", "")
                row["accuracy"] = stats.get("accuracy", "")
                row["accuracy_ci95_lo"], row["accuracy_ci95_hi"] = _ci_bounds(stats.get("accuracy_95ci_wilson"))
                row["recall_not_credible"] = stats.get("not_credible_recall", "")
                row["extra"] = (
                    f"n_credible={stats.get('n_credible')}; n_not_credible={stats.get('n_not_credible')}; "
                    f"credible_called_not_credible={stats.get('credible_called_not_credible')}"
                )
                rows.append(row)

    # 5. External confidence check
    cc_p = _find_taglish_json("external_confidence_check.json", paths["results_taglish_dir"], paths["taglish_dir"])
    cc = read_json(cc_p) if cc_p else None
    if cc:
        cc_src = rel_source(cc_p, data_root)
        for m, stats in (cc.get("models") or {}).items():
            row = empty_row("confidence_raw", m, "all_posts", cc_src)
            row["n"] = stats.get("n", "")
            row["extra"] = (
                f"errors={stats.get('errors')}; median_conf_wrong={stats.get('median_confidence_when_wrong')}; "
                f"median_conf_right={stats.get('median_confidence_when_right')}; "
                f"errors_ge_0.90={stats.get('errors_with_confidence_at_least_0.90')}; "
                f"errors_ge_0.99={stats.get('errors_with_confidence_at_least_0.99')}"
            )
            rows.append(row)
            cal = stats.get("calibrated")
            if isinstance(cal, dict):
                crow = empty_row("confidence_calibrated", m, f"T={cal.get('T')}", cc_src)
                crow["n"] = cal.get("n", "")
                crow["extra"] = (
                    f"errors={cal.get('errors')}; median_conf_wrong={cal.get('median_confidence_when_wrong')}; "
                    f"median_conf_right={cal.get('median_confidence_when_right')}; "
                    f"errors_ge_0.90={cal.get('errors_with_confidence_at_least_0.90')}; "
                    f"errors_ge_0.99={cal.get('errors_with_confidence_at_least_0.99')}"
                )
                rows.append(crow)

    return headers, rows


def build_predictor_ranking_rows(paths: dict[str, Any], data_root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Build PREDICTOR_RANKING sheet from results/taglish/predictors/ranking.json."""
    headers = [
        "section",
        "model",
        "status",
        "n",
        "feature_or_level",
        "rank",
        "auc",
        "auc_fold_sd",
        "brier",
        "log_loss",
        "accuracy",
        "shuffle_p_value",
        "importance_auc_drop",
        "importance_ci95_lo",
        "importance_ci95_hi",
        "top5_share",
        "odds_ratio_scale",
        "odds_ratio",
        "odds_ratio_ci95_lo",
        "odds_ratio_ci95_hi",
        "extra",
        "source",
    ]
    rows: list[dict[str, Any]] = []

    rk_p = _find_taglish_json("predictors/ranking.json", paths["results_taglish_dir"], paths["taglish_dir"])
    rk = read_json(rk_p) if rk_p else None
    if not rk:
        return headers, rows
    src = rel_source(rk_p, data_root)

    def empty_row(section: str, model: str, status: str = "") -> dict[str, Any]:
        d = {h: "" for h in headers}
        d["section"] = section
        d["model"] = model
        d["status"] = status
        d["source"] = src
        return d

    shuffles = rk.get("label_shuffle_tests") or {}

    # 1. Model summaries (M1-M4 and M2 subsets)
    for m_name, m_data in (rk.get("models") or {}).items():
        metrics = m_data.get("metrics") or {}
        counts = m_data.get("counts") or {}
        shuf = shuffles.get(m_name) or {}
        row = empty_row("model_summary", m_name, m_data.get("status", ""))
        row["n"] = counts.get("n", "")
        row["auc"] = metrics.get("roc_auc", "")
        row["auc_fold_sd"] = metrics.get("roc_auc_fold_sd", "")
        row["brier"] = metrics.get("brier", "")
        row["log_loss"] = metrics.get("log_loss", "")
        row["accuracy"] = metrics.get("accuracy", "")
        row["shuffle_p_value"] = shuf.get("p_value", shuf.get("status", ""))
        row["extra"] = m_data.get("warning") or f"counts={json.dumps(counts)}"
        rows.append(row)

        for item in m_data.get("ranking") or []:
            or_info = item.get("odds_ratios") or {}
            imp_lo, imp_hi = _ci_bounds(item.get("importance_ci95"))
            if "levels" in or_info:
                for lvl, lvl_d in (or_info.get("levels") or {}).items():
                    or_lo, or_hi = _ci_bounds(lvl_d.get("ci95"))
                    frow = empty_row("feature_ranking", m_name, m_data.get("status", ""))
                    frow["n"] = counts.get("n", "")
                    frow["feature_or_level"] = f"{item.get('feature')}::{lvl}"
                    frow["rank"] = item.get("rank", "")
                    frow["importance_auc_drop"] = item.get("importance_auc_drop", "")
                    frow["importance_ci95_lo"], frow["importance_ci95_hi"] = imp_lo, imp_hi
                    frow["top5_share"] = item.get("top5_share", "")
                    frow["odds_ratio_scale"] = or_info.get("scale", "")
                    frow["odds_ratio"] = lvl_d.get("odds_ratio", "")
                    frow["odds_ratio_ci95_lo"], frow["odds_ratio_ci95_hi"] = or_lo, or_hi
                    frow["extra"] = f"n_boot_present={lvl_d.get('n_boot_present')}"
                    rows.append(frow)
            else:
                or_lo, or_hi = _ci_bounds(or_info.get("ci95"))
                frow = empty_row("feature_ranking", m_name, m_data.get("status", ""))
                frow["n"] = counts.get("n", "")
                frow["feature_or_level"] = item.get("feature", "")
                frow["rank"] = item.get("rank", "")
                frow["importance_auc_drop"] = item.get("importance_auc_drop", "")
                frow["importance_ci95_lo"], frow["importance_ci95_hi"] = imp_lo, imp_hi
                frow["top5_share"] = item.get("top5_share", "")
                frow["odds_ratio_scale"] = or_info.get("scale", "")
                frow["odds_ratio"] = or_info.get("odds_ratio", "")
                frow["odds_ratio_ci95_lo"], frow["odds_ratio_ci95_hi"] = or_lo, or_hi
                rows.append(frow)

    # 2. Block comparisons
    for bc in rk.get("block_comparisons") or []:
        row = empty_row("block_comparison", bc.get("comparison", ""), bc.get("row_scope", ""))
        lo, hi = _ci_bounds(bc.get("ci95"))
        row["auc"] = bc.get("observed_auc_diff", "")
        row["extra"] = f"bootstrap_mean_diff={bc.get('bootstrap_mean_diff')}; ci95=[{lo}, {hi}]; ci_excludes_zero={bc.get('ci_excludes_zero')}"
        rows.append(row)

    # 3. Collection route check
    crc = rk.get("collection_route_check") or {}
    for route_name, rdata in (crc.get("label_counts_per_route") or {}).items():
        row = empty_row("collection_route_counts", route_name, "observed")
        row["n"] = rdata.get("n", "")
        row["extra"] = (
            f"n_not_credible={rdata.get('n_not_credible')}; n_credible={rdata.get('n_credible')}; "
            f"share_not_credible={rdata.get('share_not_credible')}; "
            f"n_missing_any_engagement={rdata.get('n_missing_any_engagement')}; "
            f"platforms={json.dumps(rdata.get('platform_counts', {}))}; "
            f"source_types={json.dumps(rdata.get('source_type_counts', {}))}"
        )
        rows.append(row)

    for block_name, bdata in (crc.get("predicting_route") or {}).items():
        bm = bdata.get("metrics") or {}
        row = empty_row("collection_route_predicting", block_name, bdata.get("status", ""))
        row["n"] = (bdata.get("counts") or {}).get("n", "")
        row["auc"] = bm.get("roc_auc", "")
        row["auc_fold_sd"] = bm.get("roc_auc_fold_sd", "")
        row["brier"] = bm.get("brier", "")
        row["log_loss"] = bm.get("log_loss", "")
        row["accuracy"] = bm.get("accuracy", "")
        row["extra"] = bdata.get("warning") or json.dumps(bdata.get("counts", {}))
        rows.append(row)

    return headers, rows


def build_ig_and_audits_rows(paths: dict[str, Any], data_root: Path) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """Build IG_AND_AUDITS sheet from faithfulness, scorecard, and optional ig_predictors."""
    headers = [
        "section",
        "model",
        "category_or_item",
        "subset_or_k",
        "n",
        "metric",
        "value",
        "ci95_lo",
        "ci95_hi",
        "extra",
        "source",
    ]
    rows: list[dict[str, Any]] = []
    notes: list[str] = []

    def add(section: str, model: str, item: str, subset: str, n: Any, metric: str, value: Any, ci: Any, extra: str, src: str) -> None:
        lo, hi = _ci_bounds(ci)
        rows.append({
            "section": section,
            "model": model,
            "category_or_item": item,
            "subset_or_k": subset,
            "n": n if n is not None else "",
            "metric": metric,
            "value": value if value is not None else "",
            "ci95_lo": lo,
            "ci95_hi": hi,
            "extra": extra,
            "source": src,
        })

    ff_p = paths["results_dir"] / "faithfulness" / "faithfulness.json"
    ff = read_json(ff_p)
    if ff:
        ff_src = rel_source(ff_p, data_root)
        for m, md in (ff.get("models") or {}).items():
            # 1. Faithfulness (comprehensiveness & sufficiency)
            faith = md.get("faithfulness") or {}
            for subset_name in ("overall", "pred_not_credible", "pred_credible"):
                sub = faith.get(subset_name)
                if not isinstance(sub, dict):
                    continue
                n_sub = sub.get("n", "")
                for k_label, k_dict in (sub.get("by_k") or {}).items():
                    for er_kind in ("comprehensiveness", "sufficiency"):
                        kd = k_dict.get(er_kind) or {}
                        for variant in ("top", "random", "paired_diff_top_minus_random"):
                            vd = kd.get(variant) or {}
                            for stat in ("drop", "flip_rate"):
                                sd = vd.get(stat) or {}
                                extra = f"ci_excludes_zero={sd.get('ci_excludes_zero')}" if "ci_excludes_zero" in sd else ""
                                add("ig_faithfulness", m, f"{er_kind}:{variant}", f"{subset_name}@{k_label}", n_sub, stat, sd.get("mean"), sd.get("ci95"), extra, ff_src)

            # 2. Category enrichment
            for cat, cd in (md.get("category_enrichment") or {}).items():
                add("category_enrichment", m, cat, "all", cd.get("post_freq"), "enrichment", cd.get("enrichment"), cd.get("enrichment_ci95"), f"word_count={cd.get('word_count')}; share_abs_attr={cd.get('share_of_abs_attr')}; share_words={cd.get('share_of_words')}", ff_src)
                add("category_enrichment", m, cat, "all", cd.get("post_freq"), "signed_mean_attr", cd.get("signed_mean_attr"), cd.get("signed_mean_attr_ci95"), "", ff_src)

            # 3. Name swap (overall and per_candidate)
            ns = md.get("name_swap") or {}
            ns_overall = ns.get("overall") or {}
            for op in ("mask", "swap"):
                op_d = ns_overall.get(op) or {}
                for stat, sd in op_d.items():
                    if isinstance(sd, dict):
                        add("name_swap", m, "overall", op, ns_overall.get("n"), stat, sd.get("mean"), sd.get("ci95"), f"matched_in_truncated={ns.get('n_matched_in_truncated')}", ff_src)
            for cand_name, cand_d in (ns.get("per_candidate") or {}).items():
                for op in ("mask", "swap"):
                    op_d = cand_d.get(op) or {}
                    for stat in ("flip_rate", "net_flip_toward_not_credible", "mean_change_p_not_credible"):
                        sd = op_d.get(stat)
                        if isinstance(sd, dict):
                            add("name_swap_per_candidate", m, cand_name, op, cand_d.get("n"), stat, sd.get("mean"), sd.get("ci95"), f"too_small={cand_d.get('too_small')}", ff_src)

            # 4. Top IG words from faithfulness.json
            tw = (md.get("top_words_not_credible") or {})
            for rank_i, w in enumerate(tw.get("toward_not_credible") or [], start=1):
                add("ig_top_words_faithfulness", m, w.get("word", ""), f"rank_{rank_i}", w.get("doc_freq"), "mean_attr", w.get("mean_attr"), None, f"sum_attr={w.get('sum_attr')}", ff_src)
    else:
        notes.append("IG_AND_AUDITS: results/faithfulness/faithfulness.json not found.")

    # 5. Scorecard consensus
    sc_p = _find_taglish_json("scorecard/scorecard.json", paths["results_taglish_dir"], paths["taglish_dir"])
    sc = read_json(sc_p) if sc_p else None
    if sc:
        sc_src = rel_source(sc_p, data_root)
        for row in sc.get("rows") or []:
            cat = row.get("category", "")
            add(
                "scorecard_consensus",
                "consensus",
                cat,
                f"order_{row.get('taglish_consensus_order')}",
                row.get("taglish_n"),
                "taglish_consensus_median_rank",
                row.get("taglish_consensus_median_rank"),
                None,
                (
                    f"taglish_share={row.get('taglish_share')}; ranks={json.dumps(row.get('taglish_rank_per_model', {}))}; "
                    f"training_rank={row.get('training_corpus_rank')}; training_auc_drop={row.get('training_corpus_auc_drop')}"
                ),
                sc_src,
            )
            for m, excess_val in (row.get("taglish_excess_abs_per_model") or {}).items():
                ci = (row.get("taglish_excess_abs_ci95_per_model") or {}).get(m)
                add(
                    "scorecard_per_model",
                    m,
                    cat,
                    f"rank_{(row.get('taglish_rank_per_model') or {}).get(m)}",
                    row.get("taglish_n"),
                    "excess_abs",
                    excess_val,
                    ci,
                    f"excess_signed={(row.get('taglish_excess_signed_per_model') or {}).get(m)}; excess_flip={(row.get('taglish_excess_flip_per_model') or {}).get(m)}",
                    sc_src,
                )
    else:
        notes.append("IG_AND_AUDITS: results/taglish/scorecard/scorecard.json not found.")

    # 6. Optional results/taglish/ig_predictors/
    ig_pred_dir = paths["results_taglish_dir"] / "ig_predictors"
    if ig_pred_dir.exists() and ig_pred_dir.is_dir():
        for csv_p in sorted(ig_pred_dir.glob("*.csv")):
            c_src = rel_source(csv_p, data_root)
            for idx, r in enumerate(read_csv_rows(csv_p), start=1):
                add("ig_predictors_top_words", r.get("model", ""), r.get("word", r.get("token", f"row_{idx}")), csv_p.name, r.get("doc_freq", r.get("n", "")), r.get("metric", "value"), r.get("value", r.get("mean_attr", "")), None, json.dumps(r), c_src)
        for json_p in sorted(ig_pred_dir.glob("*.json")):
            j_src = rel_source(json_p, data_root)
            jd = read_json(json_p)
            if isinstance(jd, dict):
                for m, items in jd.items():
                    if isinstance(items, list):
                        for idx, w in enumerate(items, start=1):
                            word = w.get("word", w.get("token", str(w))) if isinstance(w, dict) else str(w)
                            val = w.get("mean_attr", w.get("score", "")) if isinstance(w, dict) else ""
                            add("ig_predictors_top_words", m, word, f"rank_{idx}", w.get("doc_freq", "") if isinstance(w, dict) else "", "ig_predictor", val, None, json.dumps(w) if isinstance(w, dict) else "", j_src)
    else:
        notes.append("IG_AND_AUDITS: results/taglish/ig_predictors/ does not exist; top IG words included from faithfulness.json.")

    return headers, rows, notes


def build_internal_results_rows(paths: dict[str, Any], data_root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Build INTERNAL_RESULTS sheet from internal test metrics, CIs, and probes."""
    headers = ["section", "model", "item", "n", "metric", "value", "ci95_lo", "ci95_hi", "extra", "source"]
    rows: list[dict[str, Any]] = []
    res_dir = paths["results_dir"]

    def add(section: str, model: str, item: str, n: Any, metric: str, value: Any, ci: Any, extra: str, src: str) -> None:
        lo, hi = _ci_bounds(ci)
        rows.append({
            "section": section,
            "model": model,
            "item": item,
            "n": n if n is not None else "",
            "metric": metric,
            "value": value if value is not None else "",
            "ci95_lo": lo,
            "ci95_hi": hi,
            "extra": extra,
            "source": src,
        })

    boot_p = res_dir / "bootstrap_ci.json"
    boot = read_json(boot_p)
    boot_src = rel_source(boot_p, data_root) if boot else ""

    # 1. Internal metrics + bootstrap CIs
    for m in MODELS_ORDER:
        mp = res_dir / m / "metrics.json"
        md = read_json(mp)
        if not md:
            continue
        m_src = rel_source(mp, data_root)
        bm = ((boot or {}).get("per_model") or {}).get(m) or {}
        src = f"{m_src}; {boot_src}" if boot_src else m_src
        cm = md.get("confusion_matrix_[[tn,fp],[fn,tp]]_pos=not_credible")
        cm_str = f"cm={json.dumps(cm)}" if cm else ""
        add("internal_metrics", m, "accuracy", md.get("n"), "accuracy", md.get("accuracy"), bm.get("accuracy_ci95"), cm_str, src)
        add("internal_metrics", m, "weighted_f1", md.get("n"), "weighted_f1", md.get("weighted_f1"), bm.get("weighted_f1_ci95"), f"macro_f1={md.get('macro_f1')}", src)
        add("internal_metrics", m, "not_credible", md.get("n"), "f1_not_credible", md.get("f1_not_credible"), None, f"precision={md.get('precision_not_credible')}; recall={md.get('recall_not_credible')}", m_src)

    ft_p = res_dir / "baseline-tfidf" / "metrics_fulltext.json"
    ft = read_json(ft_p)
    if ft:
        add("internal_metrics", ft.get("model", "baseline-tfidf-fulltext"), "accuracy", ft.get("n"), "accuracy", ft.get("accuracy"), None, f"weighted_f1={ft.get('weighted_f1')}; f1_not_credible={ft.get('f1_not_credible')}", rel_source(ft_p, data_root))

    if boot and isinstance(boot.get("paired_accuracy_difference"), dict):
        for pair, pdiff in boot["paired_accuracy_difference"].items():
            add("paired_bootstrap_diff", pair, "accuracy_diff", boot.get("n_test"), "mean_diff", pdiff.get("mean"), pdiff.get("ci95"), f"ci_excludes_zero={pdiff.get('ci_excludes_zero')}", boot_src)

    # 2. Leakage probe
    lp_p = res_dir / "leakage_probe.json"
    lp = read_json(lp_p)
    if lp:
        lp_src = rel_source(lp_p, data_root)
        add("leakage_probe", "tfidf_probe", "majority_class", "", "accuracy", lp.get("majority_class_accuracy"), None, "", lp_src)
        for seg in ("full_text", "first_12_words", "last_12_words"):
            if isinstance(lp.get(seg), dict):
                add("leakage_probe", "tfidf_probe", seg, "", "accuracy", lp[seg].get("accuracy"), None, f"macro_f1={lp[seg].get('macro_f1')}", lp_src)

    # 3. Domain shift & truncation probes
    ds_p = res_dir / "domain_shift.json"
    ds = read_json(ds_p)
    if ds:
        ds_src = rel_source(ds_p, data_root)
        n_int = ds.get("n_internal_rows", "")
        for m, md in (ds.get("models") or {}).items():
            for length_k, ld in (md.get("length") or {}).items():
                add("truncation_probe", m, length_k, n_int, "accuracy", ld.get("accuracy"), None, f"credible_called_not_credible={ld.get('credible_called_not_credible')}; not_credible_recall={ld.get('not_credible_recall')}; mean_p_nc={ld.get('mean_p_not_credible')}", ds_src)
            for link_k, lkd in (md.get("links") or {}).items():
                add("link_probe", m, link_k, lkd.get("n", ""), "flips", lkd.get("flips"), None, json.dumps(lkd), ds_src)

    # 4. Calibration report & confidence check
    cr_p = res_dir / "calibration_report.json"
    cr = read_json(cr_p)
    if cr:
        cr_src = rel_source(cr_p, data_root)
        for m, md in (cr.get("models") or {}).items():
            for phase in ("before", "after"):
                pd_ = md.get(phase) or {}
                add("calibration", m, phase, md.get("n_test"), "ece_15_bins", pd_.get("ece_15_bins"), None, f"T={pd_.get('T')}; nll={pd_.get('nll')}; brier={pd_.get('brier_p_credible')}; errors_ge_0.99={pd_.get('errors_conf_at_least_0.99')}; median_conf_wrong={pd_.get('median_confidence_when_wrong')}", cr_src)

    # 5. Fit diagnosis
    fd_p = res_dir / "fit_diagnosis.json"
    fd = read_json(fd_p)
    if fd:
        fd_src = rel_source(fd_p, data_root)
        for m, md in fd.items():
            add("fit_diagnosis", m, f"best_epoch_{md.get('best_epoch')}", "", "gap_at_best", md.get("gap_at_best"), None, f"gap_at_last={md.get('gap_at_last')}; notes={'; '.join(md.get('notes') or [])}", fd_src)

    return headers, rows


def build_verify_full_rows(test_rows: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Build VERIFY_FULL sheet from TEST_SET rows plus empty human verification columns."""
    headers = [
        "order",
        "post_id",
        "batch",
        "platform",
        "url",
        "text",
        "ai_label",
        "ai_label_name",
        "ai_evidence_url",
        "ai_evidence_quote",
        "ai_confidence",
        "human_label_1",
        "human_label_2",
        "agree",
        "notes",
        "source",
    ]
    rows = [
        {
            "order": r["order"],
            "post_id": r["post_id"],
            "batch": r["batch"],
            "platform": r["platform"],
            "url": r["url"],
            "text": r["text"],
            "ai_label": r["label"],
            "ai_label_name": r["label_name"],
            "ai_evidence_url": r["evidence_url"],
            "ai_evidence_quote": r["evidence_quote"],
            "ai_confidence": r["ai_confidence"],
            "human_label_1": "",
            "human_label_2": "",
            "agree": "",
            "notes": "",
            "source": r["source"],
        }
        for r in test_rows
    ]
    return headers, rows


def build_verify_blind_rows(test_rows: list[dict[str, Any]], taglish_csv_src: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Build VERIFY_BLIND sheet with NO AI/label/evidence columns for blind checking."""
    headers = [
        "order",
        "post_id",
        "platform",
        "url",
        "text",
        "human_label_1",
        "human_label_2",
        "agree",
        "notes",
        "source",
    ]
    rows = [
        {
            "order": r["order"],
            "post_id": r["post_id"],
            "platform": r["platform"],
            "url": r["url"],
            "text": r["text"],
            "human_label_1": "",
            "human_label_2": "",
            "agree": "",
            "notes": "",
            "source": taglish_csv_src,
        }
        for r in test_rows
    ]
    return headers, rows


def write_csv_utf8_bom(path: Path, headers: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to UTF-8 with BOM CSV."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sanitize_excel_value(val: Any) -> Any:
    if isinstance(val, str):
        return ILLEGAL_CHARACTERS_RE.sub("", val)
    return val


def _column_width(header: str, values: list[Any]) -> int:
    h_lower = header.lower()
    if h_lower in ("text", "ai_reason", "ai_claim_checked", "value", "extra"):
        return 56
    if h_lower in ("url", "evidence_url", "ai_evidence_url", "factcheck_link", "evidence_quote", "ai_evidence_quote", "note", "check_note", "notes", "source"):
        return 42
    max_len = len(header)
    for v in values[:200]:
        s = str(v) if v is not None else ""
        max_len = max(max_len, min(len(s), 40))
    return max(11, min(max_len + 4, 42))


def write_workbook(
    xlsx_path: Path,
    sheets: list[tuple[str, list[str], list[dict[str, Any]]]],
) -> None:
    """Create formatted Excel workbook with frozen headers, filters, wrapped text, and dropdowns."""
    wb = openpyxl.Workbook()
    default_ws = wb.active
    wb.remove(default_ws)

    header_font = Font(bold=True, color="1F2937")
    header_fill = PatternFill(start_color="E5E7EB", end_color="E5E7EB", fill_type="solid")
    header_align = Alignment(wrap_text=True, vertical="center")
    cell_align = Alignment(wrap_text=True, vertical="top")

    for sheet_name, headers, rows in sheets:
        ws = wb.create_sheet(title=sheet_name)
        ws.freeze_panes = "A2"

        for col_idx, h in enumerate(headers, start=1):
            c = ws.cell(row=1, column=col_idx, value=_sanitize_excel_value(h))
            c.font = header_font
            c.fill = header_fill
            c.alignment = header_align

        for row_idx, row_dict in enumerate(rows, start=2):
            for col_idx, h in enumerate(headers, start=1):
                raw_val = row_dict.get(h, "")
                val = _sanitize_excel_value(raw_val)
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                if isinstance(val, str) and val.startswith("="):
                    cell.data_type = "s"
                cell.alignment = cell_align

        last_row = max(len(rows) + 1, 1)
        last_col = get_column_letter(len(headers))
        ws.auto_filter.ref = f"A1:{last_col}{last_row}"

        for col_idx, h in enumerate(headers, start=1):
            col_vals = [r.get(h, "") for r in rows]
            ws.column_dimensions[get_column_letter(col_idx)].width = _column_width(h, col_vals)

        if sheet_name in ("VERIFY_FULL", "VERIFY_BLIND") and len(rows) > 0:
            dv = DataValidation(type="list", formula1='"1,0,skip"', allow_blank=True)
            ws.add_data_validation(dv)
            for label_col in ("human_label_1", "human_label_2"):
                if label_col in headers:
                    col_letter = get_column_letter(headers.index(label_col) + 1)
                    dv.add(f"{col_letter}2:{col_letter}{len(rows) + 1}")

    wb.save(xlsx_path)


def build_pack(paths: dict[str, Any], out_dir: Path, build_date: str | None = None, command_str: str | None = None) -> dict[str, Any]:
    """Build all sheets, write Excel + CSV files into `out_dir`, and return summary metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = paths["data_root"]

    taglish_report = read_json(paths["taglish_dir"] / "taglish_test.report.json")
    agreement = read_json(paths["taglish_dir"] / "agreement.json")
    ai_paths = _resolve_ai_csvs(paths.get("ai_csvs"), paths["ai_dir"], taglish_report)
    ai_by_file_pid, ai_latest_by_pid = _load_ai_lookup(ai_paths)
    import_by_pair, import_by_pid = _index_by_pid_and_pair(read_csv_rows(paths["import_csv"]))
    _, lang_check_by_pid = _index_by_pid_and_pair(read_csv_rows(paths["language_check_csv"]))
    removals_by_pid = _load_removals_by_pid(paths["removals_csv"])

    notes: list[str] = []
    test_headers, test_rows = build_test_set_rows(
        paths, data_root, ai_by_file_pid, ai_latest_by_pid,
        import_by_pair, import_by_pid, lang_check_by_pid, removals_by_pid,
    )
    not_lbl_headers, not_lbl_rows = build_not_labelled_rows(
        paths, data_root, ai_latest_by_pid, import_by_pair, import_by_pid, lang_check_by_pid,
    )
    funnel_headers, funnel_rows = build_funnel_rows(paths, data_root)
    pred_headers, pred_rows, pred_notes = build_predictions_rows(paths, data_root)
    notes.extend(pred_notes)
    metrics_headers, metrics_rows = build_model_metrics_rows(paths, data_root)
    ranking_headers, ranking_rows = build_predictor_ranking_rows(paths, data_root)
    ig_headers, ig_rows, ig_notes = build_ig_and_audits_rows(paths, data_root)
    notes.extend(ig_notes)
    internal_headers, internal_rows = build_internal_results_rows(paths, data_root)
    vfull_headers, vfull_rows = build_verify_full_rows(test_rows)
    vblind_headers, vblind_rows = build_verify_blind_rows(
        test_rows, rel_source(paths["taglish_dir"] / "taglish_test.csv", data_root),
    )

    bdate = build_date or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = command_str or " ".join(shlex.quote(a) for a in sys.argv)
    readme_headers, readme_rows = build_readme_rows(paths, data_root, taglish_report, agreement, bdate, cmd, notes)

    sheets = [
        ("README", readme_headers, readme_rows),
        ("TEST_SET", test_headers, test_rows),
        ("NOT_LABELLED", not_lbl_headers, not_lbl_rows),
        ("FUNNEL", funnel_headers, funnel_rows),
        ("PREDICTIONS", pred_headers, pred_rows),
        ("MODEL_METRICS", metrics_headers, metrics_rows),
        ("PREDICTOR_RANKING", ranking_headers, ranking_rows),
        ("IG_AND_AUDITS", ig_headers, ig_rows),
        ("INTERNAL_RESULTS", internal_headers, internal_rows),
        ("VERIFY_FULL", vfull_headers, vfull_rows),
        ("VERIFY_BLIND", vblind_headers, vblind_rows),
    ]

    for sname, hdrs, rws in sheets:
        write_csv_utf8_bom(out_dir / f"{sname}.csv", hdrs, rws)

    xlsx_path = out_dir / "review_pack.xlsx"
    write_workbook(xlsx_path, sheets)

    return {
        "xlsx_path": str(xlsx_path),
        "out_dir": str(out_dir),
        "sheet_counts": {sname: len(rws) for sname, _, rws in sheets},
        "notes": notes,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = detect_default_data_root()
    ap = argparse.ArgumentParser(description="Build Excel + CSV review pack for the research team.")
    ap.add_argument("--data-root", type=Path, default=default_root, help="Repository root containing data/ and results/.")
    ap.add_argument("--taglish-dir", type=Path, default=None, help="Directory with taglish_test.csv and evaluation outputs.")
    ap.add_argument("--labeling-dir", type=Path, default=None, help="Directory with batch.csv and text_removals.csv.")
    ap.add_argument("--ai-dir", type=Path, default=None, help="Directory with ai_*.csv files.")
    ap.add_argument("--ai-csvs", nargs="*", default=None, help="Explicit AI CSV paths ordered oldest-to-newest.")
    ap.add_argument("--batch-csv", type=Path, default=None, help="Path to batch.csv.")
    ap.add_argument("--removals-csv", type=Path, default=None, help="Path to text_removals.csv.")
    ap.add_argument("--import-csv", type=Path, default=None, help="Path to annotation_tab_import.csv.")
    ap.add_argument("--screening-csv", type=Path, default=None, help="Path to candidate_screening.csv.")
    ap.add_argument("--merged-csv", type=Path, default=None, help="Path to merged_for_annotation.csv.")
    ap.add_argument("--merged-rejects-csv", type=Path, default=None, help="Path to merged_for_annotation.rejects.csv.")
    ap.add_argument("--merged-report-json", type=Path, default=None, help="Path to merged_for_annotation.report.json.")
    ap.add_argument("--language-check-csv", type=Path, default=None, help="Path to language_check.csv.")
    ap.add_argument("--results-dir", type=Path, default=None, help="Path to results/ directory.")
    ap.add_argument("--results-taglish-dir", type=Path, default=None, help="Path to results/taglish/ directory.")
    ap.add_argument("--data-report-dir", type=Path, default=None, help="Path to data_report/out/ directory.")
    ap.add_argument("--out-dir", type=Path, default=Path(".tmp/review_pack"), help="Output directory for review_pack.xlsx and CSVs.")
    ap.add_argument("--build-date", default=None, help="Optional ISO timestamp override for README.")
    return ap.parse_args(argv)


def resolve_paths(args: argparse.Namespace) -> dict[str, Any]:
    root = args.data_root.resolve()
    ext = root / "data" / "external"
    labeling_dir = (args.labeling_dir or (ext / "labeling")).resolve()
    results_dir = (args.results_dir or (root / "results")).resolve()
    return {
        "data_root": root,
        "taglish_dir": (args.taglish_dir or (ext / "taglish_final")).resolve(),
        "labeling_dir": labeling_dir,
        "ai_dir": (args.ai_dir or (labeling_dir / "ai_internal_DO_NOT_SHARE")).resolve(),
        "ai_csvs": args.ai_csvs,
        "batch_csv": (args.batch_csv or (labeling_dir / "batch.csv")).resolve(),
        "removals_csv": (args.removals_csv or (labeling_dir / "text_removals.csv")).resolve(),
        "import_csv": (args.import_csv or (ext / "annotation_tab_import.csv")).resolve(),
        "screening_csv": (args.screening_csv or (ext / "candidate_screening.csv")).resolve(),
        "merged_csv": (args.merged_csv or (ext / "merged_for_annotation.csv")).resolve(),
        "merged_rejects_csv": (args.merged_rejects_csv or (ext / "merged_for_annotation.rejects.csv")).resolve(),
        "merged_report_json": (args.merged_report_json or (ext / "merged_for_annotation.report.json")).resolve(),
        "language_check_csv": (args.language_check_csv or (ext / "language_check.csv")).resolve(),
        "results_dir": results_dir,
        "results_taglish_dir": (args.results_taglish_dir or (results_dir / "taglish")).resolve(),
        "data_report_dir": (args.data_report_dir or (root / "data_report" / "out")).resolve(),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = resolve_paths(args)
    summary = build_pack(paths, args.out_dir.resolve(), build_date=args.build_date)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
