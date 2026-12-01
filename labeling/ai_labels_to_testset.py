"""Build the Taglish external test set from AI-suggested label CSVs with opened evidence.

Labels are AI-generated from opened evidence URLs and exact quotes.
Reuses passage-removal logic from labeling/merge_labels.py and text cleaning /
deduplication / schema rules from src/clean_annotations.py.

Usage:
    python labeling/ai_labels_to_testset.py ^
        --ai ai_1_110.csv ai_111_220.csv ^
        --batch batch.csv ^
        --removals text_removals.csv ^
        --import-csv annotation_tab_import.csv ^
        --out .tmp/rehearsal/taglish_test.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELING_DIR = ROOT / "labeling"
SRC_DIR = ROOT / "src"
for _p in (LABELING_DIR, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import annotation_kappa as ak  # noqa: E402
import clean_annotations as ca  # noqa: E402
import merge_labels as ml  # noqa: E402

DEFAULT_DROP_ORDERS = (27, 111, 121, 165, 177)
GUARD_MIN_USABLE = 100
GUARD_MIN_PER_CLASS = 30
EXPLORATORY_STAMP = "BELOW PRE-SET MINIMUM: EXPLORATORY"
REHEARSAL_STAMP = "PRELIMINARY REHEARSAL"
PROVENANCE_NOTICE = "Labels are AI-generated from opened evidence URLs and exact quotes."

IMPORT_METADATA_COLS = (
    "source_type",
    "source_account",
    "reactions_count",
    "shares_reposts_count",
    "comments_count",
)


def _norm_order(val) -> int | None:
    s = "" if val is None else str(val).strip()
    if not s:
        return None
    return int(float(s))


def _load_import_metadata(import_csv: str | Path | None) -> tuple[dict[tuple[str, str], dict], dict[str, dict]]:
    """Index engagement/source columns from annotation_tab_import.csv by (post_id, url) and post_id."""
    if not import_csv:
        return {}, {}
    p = Path(import_csv)
    if not p.exists():
        raise FileNotFoundError(f"annotation_tab_import CSV not found: {p}")
    by_pair: dict[tuple[str, str], dict] = {}
    by_pid: dict[str, dict] = {}
    for row in ml.read_csv(p):
        pid = (row.get("post_id") or "").strip()
        url = (row.get("url") or "").strip()
        meta = {col: (row.get(col) or "").strip() for col in IMPORT_METADATA_COLS}
        if pid:
            by_pair[(pid, url)] = meta
            if pid not in by_pid:
                by_pid[pid] = meta
    return by_pair, by_pid


def _load_ai_rows_latest_wins(ai_paths: list[str | Path]) -> tuple[dict[str, dict], dict[str, str], int]:
    """Read AI CSVs oldest-to-newest; newest file (and later row within file) wins per post_id."""
    latest: dict[str, dict] = {}
    source_file: dict[str, str] = {}
    total_rows = 0
    for path_like in ai_paths:
        p = Path(path_like)
        rows = ml.read_csv(p)
        for row in rows:
            total_rows += 1
            pid = (row.get("post_id") or "").strip()
            if not pid:
                continue
            latest[pid] = row
            source_file[pid] = str(p)
    return latest, source_file, total_rows


def _pair_agreement(pairs: list[tuple[int, int]]) -> dict:
    """Compute n, raw agreement, and unweighted Cohen's kappa for (ref, other) integer pairs."""
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "raw_agreement": None,
            "cohen_kappa": None,
            "expected_agreement": None,
            "disagreements": 0,
        }
    a = [x for x, _ in pairs]
    b = [y for _, y in pairs]
    kappa, po, pe = ak.cohen_kappa(a, b)
    disagreements = sum(1 for x, y in pairs if x != y)
    return {
        "n": n,
        "raw_agreement": round(po, 4),
        "cohen_kappa": round(kappa, 4),
        "expected_agreement": round(pe, 4),
        "disagreements": disagreements,
        "label_counts_ai": {"0": a.count(0), "1": a.count(1)},
        "label_counts_human": {"0": b.count(0), "1": b.count(1)},
    }


def compute_ai_human_agreement(
    ai_labels_by_pid: dict[str, int],
    order_by_pid: dict[str, int],
    human_paths: list[str | Path] | None,
    stamps: list[str] | None = None,
) -> dict:
    """Compare usable AI labels against optional labeler.html human CSV exports for orders 1-60 and 61+."""
    stamps = list(stamps or [])
    base = {
        "label_provenance": PROVENANCE_NOTICE,
        "run_stamps": stamps,
        "human_files": [str(p) for p in (human_paths or [])],
    }
    if not human_paths:
        return {
            **base,
            "status": "no_human_files",
            "note": "No human label files were provided.",
            "subsets": {
                "orders_1_to_60": {"n": 0, "raw_agreement": None, "cohen_kappa": None},
                "orders_61_plus": {"n": 0, "raw_agreement": None, "cohen_kappa": None},
                "all_orders": {"n": 0, "raw_agreement": None, "cohen_kappa": None},
            },
        }

    annotator_maps: dict[str, dict[str, int]] = defaultdict(dict)
    for file_idx, path_like in enumerate(human_paths, start=1):
        p = Path(path_like)
        for r in ml.read_csv(p):
            pid = (r.get("post_id") or "").strip()
            if not pid:
                continue
            ann = str(r.get("annotator") or "").strip() or str(file_idx)
            lbl = ml.norm_label(r.get("label"))
            if lbl in ("0", "1"):
                annotator_maps[ann][pid] = int(lbl)

    def subset_stats(min_order: int, max_order: int | None) -> dict:
        eligible_pids = [
            pid
            for pid, ai_lbl in ai_labels_by_pid.items()
            if pid in order_by_pid
            and order_by_pid[pid] >= min_order
            and (max_order is None or order_by_pid[pid] <= max_order)
        ]
        per_annotator = {}
        for ann in sorted(annotator_maps):
            hmap = annotator_maps[ann]
            pairs = [(ai_labels_by_pid[pid], hmap[pid]) for pid in eligible_pids if pid in hmap]
            per_annotator[f"ai_vs_a{ann}"] = _pair_agreement(pairs)

        res: dict = {
            "ai_usable_in_range": len(eligible_pids),
            "per_annotator": per_annotator,
        }
        if "1" in annotator_maps and "2" in annotator_maps:
            m1, m2 = annotator_maps["1"], annotator_maps["2"]
            hh_pairs = [
                (m1[pid], m2[pid])
                for pid, ord_val in order_by_pid.items()
                if ord_val >= min_order
                and (max_order is None or ord_val <= max_order)
                and pid in m1
                and pid in m2
            ]
            res["human_a1_vs_a2"] = _pair_agreement(hh_pairs)
            agreed_pairs = [
                (ai_labels_by_pid[pid], m1[pid])
                for pid in eligible_pids
                if pid in m1 and pid in m2 and m1[pid] == m2[pid]
            ]
            res["ai_vs_human_agreed"] = _pair_agreement(agreed_pairs)
            primary = res["ai_vs_human_agreed"]
        elif per_annotator:
            primary = next(iter(per_annotator.values()))
        else:
            primary = _pair_agreement([])

        res["n"] = primary["n"]
        res["raw_agreement"] = primary["raw_agreement"]
        res["cohen_kappa"] = primary["cohen_kappa"]
        return res

    return {
        **base,
        "status": "computed",
        "annotators_found": sorted(annotator_maps),
        "subsets": {
            "orders_1_to_60": subset_stats(1, 60),
            "orders_61_plus": subset_stats(61, None),
            "all_orders": subset_stats(1, None),
        },
    }


def build_testset(
    ai_paths: list[str | Path],
    batch_path: str | Path,
    removals_path: str | Path | None = None,
    import_csv_path: str | Path | None = None,
    min_words: int = 10,
    drop_orders: tuple[int, ...] | set[int] = DEFAULT_DROP_ORDERS,
    preliminary_rehearsal: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """Filter, clean, and format AI-labeled posts into the clean_annotations schema."""
    batch_raw = ml.read_csv(batch_path)
    batch_rows = copy.deepcopy(batch_raw)

    rem_file = Path(removals_path) if removals_path else Path(batch_path).with_name("text_removals.csv")
    passages_removed = 0
    if rem_file.exists():
        passages_removed = ml.apply_removals(batch_rows, ml.read_csv(rem_file))
    elif removals_path:
        raise FileNotFoundError(rem_file)

    batch_by_id = {(r.get("post_id") or "").strip(): r for r in batch_rows}
    order_by_pid = {}
    for r in batch_rows:
        pid = (r.get("post_id") or "").strip()
        ord_v = _norm_order(r.get("order"))
        if pid and ord_v is not None:
            order_by_pid[pid] = ord_v

    meta_by_pair, meta_by_pid = _load_import_metadata(import_csv_path)
    ai_by_id, ai_src_file, total_ai_rows_read = _load_ai_rows_latest_wins(ai_paths)

    drop_set = {int(x) for x in drop_orders}
    pre_rejects: list[dict] = []
    pre_reject_counts: Counter = Counter()
    candidates: list[dict] = []

    def add_pre_reject(pid: str, reason: str, text: str = "", url: str = "", src: str = ""):
        pre_reject_counts[reason] += 1
        pre_rejects.append({
            "reason": reason,
            "post_id": pid,
            "text": text,
            "url": url,
            "label_source": src,
        })

    # Track AI rows whose post_id is absent from batch.csv
    for pid, ai_row in ai_by_id.items():
        if pid not in batch_by_id:
            add_pre_reject(
                pid,
                "missing_from_batch",
                url="",
                src=(ai_row.get("ai_evidence_url") or "").strip(),
            )

    # Iterate in batch order so row ordering is deterministic and matches batch.csv
    for b_row in batch_rows:
        pid = (b_row.get("post_id") or "").strip()
        if pid not in ai_by_id:
            continue
        ai_row = ai_by_id[pid]

        b_order = _norm_order(b_row.get("order"))
        ai_order = _norm_order(ai_row.get("order"))
        eff_order = ai_order if ai_order is not None else b_order

        ev_url = (ai_row.get("ai_evidence_url") or "").strip()
        ev_quote = (ai_row.get("ai_evidence_quote") or "").strip()
        ev_opened = (ai_row.get("evidence_opened") or "").strip().lower()
        lbl_raw = ml.norm_label(ai_row.get("ai_label"))

        if eff_order is not None and eff_order in drop_set:
            add_pre_reject(pid, "excluded_order", b_row.get("text", ""), b_row.get("url", ""), ev_url)
            continue
        if lbl_raw not in ("0", "1"):
            add_pre_reject(pid, "ai_skipped_or_unlabeled", b_row.get("text", ""), b_row.get("url", ""), ev_url)
            continue
        if ev_opened != "yes":
            add_pre_reject(pid, "evidence_not_opened", b_row.get("text", ""), b_row.get("url", ""), ev_url)
            continue
        if not ev_url:
            add_pre_reject(pid, "missing_evidence_url", b_row.get("text", ""), b_row.get("url", ""), ev_url)
            continue
        if not ev_quote:
            add_pre_reject(pid, "missing_evidence_quote", b_row.get("text", ""), b_row.get("url", ""), ev_url)
            continue

        b_url = (b_row.get("url") or "").strip()
        imp_meta = meta_by_pair.get((pid, b_url)) or meta_by_pid.get(pid) or {c: "" for c in IMPORT_METADATA_COLS}

        candidates.append({
            "order": str(eff_order) if eff_order is not None else "",
            "core": (b_row.get("core") or "").strip(),
            "post_id": pid,
            "url": b_url,
            "text": b_row.get("text", ""),
            "platform": (b_row.get("platform") or "").strip(),
            "post_date": (b_row.get("post_date") or "").strip(),
            "factcheck_link": (b_row.get("factcheck_link") or "").strip(),
            **imp_meta,
            "label_origin": "ai",
            "label_source": ev_url,
            "ai_model": (ai_row.get("ai_model") or "").strip(),
            "ai_date": (ai_row.get("ai_date") or "").strip(),
            "ai_source_file": Path(ai_src_file[pid]).name,
            "annotator_1_label": lbl_raw,
            "annotator_2_label": lbl_raw,
            "final_label": lbl_raw,
        })

    keep, clean_rejects, clean_rep = ca.clean(candidates, min_words=min_words)
    all_rejects = pre_rejects + clean_rejects

    usable_n = len(keep)
    n_nc = clean_rep["label_counts"]["0_not_credible"]
    n_cred = clean_rep["label_counts"]["1_credible"]
    guard_ok = usable_n >= GUARD_MIN_USABLE and n_nc >= GUARD_MIN_PER_CLASS and n_cred >= GUARD_MIN_PER_CLASS

    stamps = []
    if not guard_ok:
        stamps.append(EXPLORATORY_STAMP)
    if preliminary_rehearsal:
        stamps.append(REHEARSAL_STAMP)

    stamp_text = "; ".join(stamps) if stamps else "STANDARD"
    for row in keep:
        row["label_provenance"] = PROVENANCE_NOTICE
        row["run_stamps"] = stamp_text
    for row in all_rejects:
        row["label_provenance"] = PROVENANCE_NOTICE
        row["run_stamps"] = stamp_text

    report = {
        "label_provenance": PROVENANCE_NOTICE,
        "run_stamps": stamps,
        "inputs": {
            "ai_csvs": [str(p) for p in ai_paths],
            "batch_csv": str(batch_path),
            "removals_csv": str(rem_file) if rem_file.exists() else None,
            "import_csv": str(import_csv_path) if import_csv_path else None,
            "min_words": int(min_words),
            "drop_orders": sorted(drop_set),
        },
        "total_ai_rows_read": total_ai_rows_read,
        "unique_ai_post_ids": len(ai_by_id),
        "added_passages_removed": passages_removed,
        "pre_filter_rejects": dict(pre_reject_counts),
        "clean_annotations_report": clean_rep,
        "rows_out": usable_n,
        "label_counts": clean_rep["label_counts"],
        "t03_guard": {
            "min_usable": GUARD_MIN_USABLE,
            "min_per_class": GUARD_MIN_PER_CLASS,
            "usable": usable_n,
            "n_not_credible": n_nc,
            "n_credible": n_cred,
            "passed": guard_ok,
            "stamp": None if guard_ok else EXPLORATORY_STAMP,
        },
        "order_by_pid": order_by_pid,
    }
    return keep, all_rejects, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Build clean Taglish external test set from AI-suggested labels (newest file wins per post_id)."
    )
    ap.add_argument("--ai", nargs="+", required=True, help="AI label CSVs ordered oldest-to-newest.")
    ap.add_argument("--batch", required=True, help="Path to batch.csv.")
    ap.add_argument("--removals", default=None, help="Path to text_removals.csv (default: next to --batch).")
    ap.add_argument("--import-csv", default=None, help="Path to annotation_tab_import.csv for engagement/source columns.")
    ap.add_argument("--human", nargs="*", default=[], help="Optional labeler.html human export CSVs.")
    ap.add_argument("--out", required=True, help="Output test CSV path.")
    ap.add_argument("--rejects", default=None, help="Output rejects CSV path (default: <out>.rejects.csv).")
    ap.add_argument("--report", default=None, help="Output report JSON path (default: <out>.report.json).")
    ap.add_argument("--agreement-out", default=None, help="Output agreement JSON path (default: <out_dir>/agreement.json).")
    ap.add_argument("--min-words", type=int, default=10, help="Minimum words after cleaning (default: 10).")
    ap.add_argument("--drop-orders", nargs="*", type=int, default=list(DEFAULT_DROP_ORDERS), help="Order indices to exclude.")
    ap.add_argument("--preliminary-rehearsal", action="store_true", help="Stamp outputs with PRELIMINARY REHEARSAL.")
    args = ap.parse_args(argv)

    keep, rejects, report = build_testset(
        ai_paths=args.ai,
        batch_path=args.batch,
        removals_path=args.removals,
        import_csv_path=args.import_csv,
        min_words=args.min_words,
        drop_orders=args.drop_orders,
        preliminary_rehearsal=args.preliminary_rehearsal,
    )

    order_by_pid = report.pop("order_by_pid")
    ai_labels_by_pid = {r["post_id"]: int(r["label"]) for r in keep}
    agreement = compute_ai_human_agreement(
        ai_labels_by_pid=ai_labels_by_pid,
        order_by_pid=order_by_pid,
        human_paths=args.human,
        stamps=report["run_stamps"],
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rejects_path = Path(args.rejects) if args.rejects else out_path.with_suffix(".rejects.csv")
    report_path = Path(args.report) if args.report else out_path.with_suffix(".report.json")
    agreement_path = Path(args.agreement_out) if args.agreement_out else out_path.with_name("agreement.json")

    ca.write_csv(out_path, keep, ["id", "text", "label"])
    if rejects:
        ca.write_csv(rejects_path, rejects, ["reason", "post_id", "text", "url", "label_source"])
    else:
        ca.write_csv(
            rejects_path,
            [],
            ["reason", "post_id", "text", "url", "label_source", "label_provenance", "run_stamps"],
        )

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    agreement_path.write_text(json.dumps(agreement, indent=2), encoding="utf-8")

    # Print class counts and T03 guard first
    g = report["t03_guard"]
    print(f"NOTICE: {PROVENANCE_NOTICE}")
    print(
        f"CLASS COUNTS: usable={g['usable']}, "
        f"0_not_credible={g['n_not_credible']}, 1_credible={g['n_credible']}"
    )
    print(
        f"T03 GUARD (need >= {g['min_usable']} usable, >= {g['min_per_class']} per class): "
        f"{'PASSED' if g['passed'] else EXPLORATORY_STAMP}"
    )
    if args.preliminary_rehearsal:
        print(f"STAMP: {REHEARSAL_STAMP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
