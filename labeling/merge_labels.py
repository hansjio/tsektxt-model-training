"""Merge Annotator 1, Annotator 2, and optional tiebreak CSVs into annotated.csv and disagreements.csv.

    python labeling/merge_labels.py --batch data/external/labeling/batch.csv --a1 labels_a1.csv --a2 labels_a2.csv --out-dir data/external/labeling
    python labeling/merge_labels.py --batch data/external/labeling/batch.csv --a1 labels_a1.csv --a2 labels_a2.csv --tiebreak disagreements_done.csv --out-dir data/external/labeling

Produces annotated.csv usable as-is by src/annotation_kappa.py and src/clean_annotations.py.
Never invents or guesses a label: final_label is filled ONLY from --tiebreak.
Pure Python standard library.
"""
import argparse
import csv
import json
from pathlib import Path

ANNOTATED_COLUMNS = [
    "post_id",
    "url",
    "text",
    "platform",
    "post_date",
    "factcheck_link",
    "label_source",
    "annotator_1_label",
    "annotator_2_label",
    "final_label",
    "annotator_notes",
    "label_source_1",
    "label_source_2",
]

DISAGREEMENT_COLUMNS = [
    "post_id",
    "url",
    "text",
    "platform",
    "post_date",
    "factcheck_link",
    "annotator_1_label",
    "annotator_2_label",
    "label_source_1",
    "label_source_2",
    "annotator_notes",
    "final_label",
    "label_source",
    "decided_by",
]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_many(paths):
    """Concatenate annotator files (one per pair). The same post in two files is an error, never a silent overwrite."""
    rows, seen = [], {}
    for path in paths:
        for r in read_csv(path):
            pid = (r.get("post_id") or "").strip()
            if pid in seen and seen[pid] != str(path):
                raise ValueError(f"Post {pid!r} is in both {seen[pid]} and {path}; one annotator column takes one label")
            seen[pid] = str(path)
            rows.append(r)
    return rows


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def norm_label(val):
    s = "" if val is None else str(val).strip().lower()
    if s in ("0.0", "1.0"):
        s = s[0]
    if s in ("", "0", "1", "skip"):
        return s
    raise ValueError(f"Unexpected label value {val!r}; expected '', '0', '1', or 'skip'")


def index_annotator_rows(rows, expected_annotator):
    by_id = {}
    for r in rows:
        ann = str(r.get("annotator") or "").strip()
        if ann and ann != str(expected_annotator):
            raise ValueError(f"Expected annotator {expected_annotator} in CSV, found annotator={ann!r}")
        pid = (r.get("post_id") or "").strip()
        if not pid:
            continue
        norm_label(r.get("label"))
        by_id[pid] = r
    return by_id


def index_tiebreak_rows(rows):
    by_id = {}
    for r in rows:
        pid = (r.get("post_id") or "").strip()
        if not pid:
            continue
        norm_label(r.get("final_label"))
        by_id[pid] = r
    return by_id


def format_notes(r1, r2, tb):
    parts = []
    for tag, rec in (("a1", r1), ("a2", r2)):
        sr = (rec.get("skip_reason") or "").strip()
        nt = (rec.get("notes") or "").strip()
        if sr:
            parts.append(f"{tag} skip: {sr}")
        if nt:
            parts.append(f"{tag}: {nt}")
    decided_by = (tb.get("decided_by") or "").strip()
    if decided_by:
        parts.append(f"tiebreak by: {decided_by}")
    return "; ".join(parts)


def apply_removals(rows, removal_rows):
    """Delete passages the fact-checker added (translations, [sic]) from the merged text. batch.csv is never changed.

    removal_rows have post_id and remove_text. A passage that is not found is an error, so nothing is skipped silently.
    Returns the number of passages removed.
    """
    by_id = {(r.get("post_id") or "").strip(): r for r in rows}
    done = 0
    for item in removal_rows:
        row, passage = by_id.get((item.get("post_id") or "").strip()), item.get("remove_text") or ""
        if row is None or not passage:
            continue
        if passage not in row["text"]:
            raise ValueError(f"Passage to remove not found in post {row['post_id']!r}: {passage[:60]!r}")
        text = " ".join(row["text"].replace(passage, " ").split())
        for mark in (".", ",", "!", "?"):
            text = text.replace(" " + mark, mark)
        row["text"] = text
        done += 1
    return done


def merge_labels(batch_rows, a1_rows, a2_rows, tiebreak_rows=None):
    """Merge batch, annotator 1, annotator 2, and optional tiebreak rows."""
    a1_map = index_annotator_rows(a1_rows, expected_annotator=1)
    a2_map = index_annotator_rows(a2_rows, expected_annotator=2)
    tb_map = index_tiebreak_rows(tiebreak_rows or [])

    annotated = []
    disagreements = []
    stats = {
        "batch_rows": len(batch_rows),
        "agree_0_or_1": 0,
        "disagree_0_vs_1": 0,
        "resolved_by_tiebreak": 0,
        "unresolved_disagreements": 0,
        "both_skip": 0,
        "one_skip_one_labeled": 0,
        "one_labeled_only": 0,
        "unlabeled": 0,
    }

    for b in batch_rows:
        pid = (b.get("post_id") or "").strip()
        r1 = a1_map.get(pid, {})
        r2 = a2_map.get(pid, {})
        tb = tb_map.get(pid, {})

        l1 = norm_label(r1.get("label"))
        l2 = norm_label(r2.get("label"))
        fin = norm_label(tb.get("final_label"))

        s1 = (r1.get("label_source") or "").strip()
        s2 = (r2.get("label_source") or "").strip()
        stb = (tb.get("label_source") or "").strip()

        label_source = stb or s1 or s2
        notes = format_notes(r1, r2, tb)

        row = {
            "post_id": pid,
            "url": b.get("url", ""),
            "text": b.get("text", ""),
            "platform": b.get("platform", ""),
            "post_date": b.get("post_date", ""),
            "factcheck_link": b.get("factcheck_link", ""),
            "label_source": label_source,
            "annotator_1_label": l1,
            "annotator_2_label": l2,
            "final_label": fin,
            "annotator_notes": notes,
            "label_source_1": s1,
            "label_source_2": s2,
        }
        annotated.append(row)

        if l1 in ("0", "1") and l2 in ("0", "1"):
            if l1 == l2:
                stats["agree_0_or_1"] += 1
            else:
                stats["disagree_0_vs_1"] += 1
                if fin:
                    stats["resolved_by_tiebreak"] += 1
                else:
                    stats["unresolved_disagreements"] += 1
                    disagreements.append(
                        {
                            "post_id": pid,
                            "url": b.get("url", ""),
                            "text": b.get("text", ""),
                            "platform": b.get("platform", ""),
                            "post_date": b.get("post_date", ""),
                            "factcheck_link": b.get("factcheck_link", ""),
                            "annotator_1_label": l1,
                            "annotator_2_label": l2,
                            "label_source_1": s1,
                            "label_source_2": s2,
                            "annotator_notes": notes,
                            "final_label": "",
                            "label_source": "",
                            "decided_by": "",
                        }
                    )
        elif l1 == "skip" and l2 == "skip":
            stats["both_skip"] += 1
        elif (l1 == "skip" and l2 in ("0", "1")) or (l2 == "skip" and l1 in ("0", "1")):
            stats["one_skip_one_labeled"] += 1
        elif l1 or l2:
            stats["one_labeled_only"] += 1
        else:
            stats["unlabeled"] += 1

    return annotated, disagreements, stats


def main():
    ap = argparse.ArgumentParser(description="Merge annotator CSVs into annotated.csv and disagreements.csv.")
    ap.add_argument("--batch", required=True, help="Path to batch.csv")
    ap.add_argument("--a1", required=True, nargs="+", help="Annotator 1 CSV(s); one per pair if there are two pairs")
    ap.add_argument("--a2", required=True, nargs="+", help="Annotator 2 CSV(s); one per pair if there are two pairs")
    ap.add_argument("--tiebreak", default=None, help="Optional tiebreak CSV filled by third person")
    ap.add_argument("--removals", default=None, help="CSV (post_id, remove_text); default: text_removals.csv next to --batch, if present")
    ap.add_argument("--out-dir", default="data/external/labeling", help="Output directory")
    args = ap.parse_args()

    batch_rows = read_csv(args.batch)
    a1_rows = read_many(args.a1)
    a2_rows = read_many(args.a2)
    tb_rows = read_csv(args.tiebreak) if args.tiebreak else None

    annotated, disagreements, stats = merge_labels(batch_rows, a1_rows, a2_rows, tb_rows)
    removals = Path(args.removals) if args.removals else Path(args.batch).with_name("text_removals.csv")
    if removals.exists():
        stats["added_passages_removed"] = apply_removals(annotated, read_csv(removals))
    elif args.removals:
        raise FileNotFoundError(removals)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "annotated.csv", ANNOTATED_COLUMNS, annotated)
    write_csv(out_dir / "disagreements.csv", DISAGREEMENT_COLUMNS, disagreements)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
