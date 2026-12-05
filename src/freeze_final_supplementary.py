"""Freeze the workbook-designated test cohort and write a private import audit."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import openpyxl
from openpyxl.utils.datetime import from_excel


FINAL = "Final Supplementary Dataset"
REMOVED = "Removed Rows"
START, END = date(2022, 2, 8), date(2022, 5, 9)
URL_RE = re.compile(r"https?://[^\s<>\"|]+", re.I)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_records(workbook, formulas, title):
    sheet = workbook[title]
    header = next(sheet.values)
    columns = [(i, key) for i, key in enumerate(header) if key]
    for number, cells in enumerate(sheet.iter_rows(min_row=2), start=2):
        if not any(cell.value is not None for cell in cells):
            continue
        values = {key: cells[i].value for i, key in columns}
        links = {
            key: link.target or link.location
            for i, key in columns
            if (link := formulas[title].cell(number, i + 1).hyperlink)
        }
        if values["Review ID"] is None:
            raise ValueError(f"{title} row {number} has data and no Review ID")
        yield values, links, number


def post_id(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def parse_date(value, epoch):
    if isinstance(value, (float, int)):
        value = from_excel(value, epoch)
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip())


def url_components(value):
    for match in URL_RE.findall(str(value or "")):
        candidate = match.rstrip(".,;)]")
        if urlsplit(candidate).hostname:
            yield candidate


def prepare(records, epoch, final):
    output = []
    for values, links, number in records:
        day = parse_date(values["Post date"], epoch)
        text = values["Post text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing text at worksheet row {number}")
        label = values["Final Annotation"]
        if final and label not in (0, 1):
            raise ValueError(f"Nonbinary final label at worksheet row {number}")
        evidence_fields = ("Evidence URL(s)", "Fact-check URL(s)", "Researcher evidence URL")
        evidence_links = sorted({
            url for field in evidence_fields
            for value in (values.get(field), links.get(field)) for url in url_components(value)
        })
        original = next(url_components(links.get("Original post URL")), None)
        original = original or next(url_components(values["Original post URL"]), "")
        flags = {
            "date_in_campaign_window": int(START <= day <= END),
            "checkable_claim_marked_yes": int(values["Has checkable claim"] == "yes"),
            "evidence_url_present": int(bool(evidence_links)),
            "is_taglish": int(values["Language pattern"] == "taglish"),
            "language_screen_pass": int(values["Language pattern"] in {"taglish", "tagalog"}),
            "verified_original_status": int(values["Text verification status"] in {
                "Individually opened and verified during screening", "verified_public_post",
                "Read twice; original public post verified",
            }),
        }
        row = {
            "post_id": post_id(values["Review ID"]),
            "text": text,
            "human_final_label": int(label) if final else label,
            "worksheet_row": number,
            "post_date_iso": day.isoformat(),
            "original_post_url_resolved": original,
            "evidence_urls_parsed": json.dumps(evidence_links, ensure_ascii=False),
            "excel_hyperlink_targets": json.dumps(links, ensure_ascii=False, sort_keys=True),
            **flags,
            "strict_taglish_metadata_pass": int(all(flags[k] for k in (
                "date_in_campaign_window", "checkable_claim_marked_yes", "evidence_url_present", "is_taglish"
            ))),
            **values,
        }
        output.append(row)
    if not output:
        raise ValueError("Workbook worksheet is empty")
    ids = [row["post_id"] for row in output]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Review IDs must be nonblank and unique within each worksheet")
    return output


def duplicates(rows, key):
    groups = {}
    for row in rows:
        value = key(row)
        if value:
            groups.setdefault(value, []).append(row["post_id"])
    return [group for group in groups.values() if len(group) > 1]


def counts(rows, key):
    return dict(Counter(str(row[key]) for row in rows))


def evidence_state(row):
    if row["evidence_url_present"]:
        return "parseable_url_present"
    if not str(row["Evidence URL(s)"] or "").strip():
        return "blank_display_no_url"
    return "nonblank_display_no_url"


def counts_by_label(rows, group_key):
    grouped = {}
    for row in rows:
        grouped.setdefault(group_key(row), Counter())[str(row["human_final_label"])] += 1
    return {group: {label: counter[label] for label in ("0", "1")} for group, counter in grouped.items()}


def agreement(rows):
    pairs = [(r["Annotation A"], r["Annotation B"], r) for r in rows]
    binary = [(int(a), int(b), r) for a, b, r in pairs if a in (0, 1) and b in (0, 1)]
    tab = Counter((a, b) for a, b, _ in binary)
    n = len(binary)
    if n == 0:
        return {"paired_binary_n": 0, "missing_or_nonbinary_pair_n": len(rows)}
    observed = (tab[0, 0] + tab[1, 1]) / n
    expected = sum(
        (tab[k, 0] + tab[k, 1]) * (tab[0, k] + tab[1, k]) / n**2 for k in (0, 1)
    )
    disagreements = [r for a, b, r in binary if a != b]
    return {
        "paired_binary_n": n, "missing_or_nonbinary_pair_n": len(rows) - n,
        "by_a_then_b_1_0": [[tab[1, 1], tab[1, 0]], [tab[0, 1], tab[0, 0]]],
        "observed_agreement": observed, "expected_agreement": expected,
        "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "disagreement_final_labels": counts(disagreements, "human_final_label"),
        "disagreement_notes_present": sum(bool(str(r["Adjudication notes"] or "").strip()) for r in disagreements),
        "agreed_pairs_overridden": sum(a == b and a != r["human_final_label"] for a, b, r in binary),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with path.open(newline="", encoding="utf-8") as handle:
        readback = list(csv.DictReader(handle))
    if len(readback) != len(rows) or any(
        saved["post_id"] != source["post_id"] or saved["text"] != source["text"]
        or saved["human_final_label"] != str(source["human_final_label"] if source["human_final_label"] is not None else "")
        for saved, source in zip(readback, rows)
    ):
        raise ValueError(f"CSV round-trip changed benchmark fields: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    source_hash = sha256(args.workbook)
    values = openpyxl.load_workbook(args.workbook, data_only=True)
    formulas = openpyxl.load_workbook(args.workbook, data_only=False)
    final = prepare(source_records(values, formulas, FINAL), values.epoch, True)
    removed = prepare(source_records(values, formulas, REMOVED), values.epoch, False)
    values.close()
    formulas.close()
    if source_hash != sha256(args.workbook):
        raise ValueError("Workbook changed during import")
    dup_text = duplicates(final, lambda r: r["text"].strip())
    if dup_text:
        raise ValueError("Identical trimmed text across final Review IDs requires reconciliation")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frozen = args.out_dir / "frozen_benchmark.csv"
    write_csv(frozen, final)
    write_csv(args.out_dir / "removed_rows.csv", removed)
    dup_original = duplicates(final, lambda r: r["original_post_url_resolved"])
    taglish = [r for r in final if r["is_taglish"]]
    strict = [r for r in final if r["strict_taglish_metadata_pass"]]
    audit = {
        "workbook_sha256": source_hash, "frozen_csv_sha256": sha256(frozen),
        "cohort_definition": "All rows designated final in the workbook, with supplied labels; QA flags do not relabel rows.",
        "strict_definition": "Taglish designation, date in campaign window, claim marked yes, and at least one parseable evidence URL. Evidence content was not independently verified.",
        "final_rows": len(final), "removed_rows": len(removed),
        "final_unique_review_ids": len({r["post_id"] for r in final}),
        "final_removed_review_id_overlap_n": len({r["post_id"] for r in final} & {r["post_id"] for r in removed}),
        "final_removed_trimmed_text_overlap_n": len({r["text"].strip() for r in final} & {r["text"].strip() for r in removed}),
        "final_removed_original_url_overlap_n": len(
            ({r["original_post_url_resolved"] for r in final} & {r["original_post_url_resolved"] for r in removed}) - {""}
        ),
        "final_counts": {field: counts(final, field) for field in (
            "human_final_label", "Source batch", "Platform", "Language pattern", "Text origin",
            "Text verification status", "Source type", "Evidence supports exact claim",
            "date_in_campaign_window", "checkable_claim_marked_yes", "evidence_url_present",
        )},
        "taglish_counts": counts(taglish, "human_final_label"),
        "strict_counts": counts(strict, "human_final_label"),
        "missing_parseable_evidence_by_label": counts(
            [r for r in final if not r["evidence_url_present"]], "human_final_label"
        ),
        "evidence_state_by_label": counts_by_label(final, evidence_state),
        "evidence_exact_support_by_label": counts_by_label(
            final, lambda r: str(r["Evidence supports exact claim"] or "").strip() or "blank"
        ),
        "evidence_display_empty_string_n": sum(r["Evidence URL(s)"] == "" for r in final),
        "evidence_display_null_n": sum(r["Evidence URL(s)"] is None for r in final),
        "evidence_display_blank_n": sum(not str(r["Evidence URL(s)"] or "").strip() for r in final),
        "evidence_blank_but_hyperlinked_n": sum(
            not str(r["Evidence URL(s)"] or "").strip()
            and "Evidence URL(s)" in json.loads(r["excel_hyperlink_targets"]) for r in final
        ),
        "evidence_contains_original_post_url_n": sum(
            r["original_post_url_resolved"] in json.loads(r["evidence_urls_parsed"]) for r in final
        ),
        "original_post_url_unparsed_n": sum(not r["original_post_url_resolved"] for r in final),
        "out_of_window_rows": [r["post_id"] for r in final if not r["date_in_campaign_window"]],
        "date_range": [min(r["post_date_iso"] for r in final), max(r["post_date_iso"] for r in final)],
        "word_count_under_10_n": sum(len(r["text"].split()) < 10 for r in final),
        "whitespace_trim_would_change_n": sum(r["text"] != r["text"].strip() for r in final),
        "duplicate_text_groups": dup_text,
        "duplicate_original_url_groups": dup_original,
        "duplicate_original_url_groups_using_cell_display": duplicates(final, lambda r: r["Original post URL"]),
        "final_agreement": agreement(final), "removed_agreement": agreement(removed),
        "removed_counts": {field: counts(removed, field) for field in (
            "Annotation A", "Annotation B", "Final Annotation", "Source batch", "Screen result",
            "Language pattern", "Has checkable claim",
        )},
    }
    (args.out_dir / "import_qa.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Frozen {len(final)} final rows and archived {len(removed)} removed rows.")


if __name__ == "__main__":
    main()
