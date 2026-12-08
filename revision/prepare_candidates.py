"""Build private review copies from the submitted workbook and the preserved CSV."""
import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import ftfy
from openpyxl import load_workbook


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean_candidate(text):
    # Preserve case, quotation, names, negation, and punctuation. Unparsed markup
    # stays visible for review. These are the first-pass rules for this revision.
    rules = [
        ("encoding", ftfy.fix_encoding),
        ("invisible_spacing", lambda s: s.replace("\ufeff", "").replace("\u200b", " ")),
        ("bold_wrapper", lambda s: re.sub(r"(?<!\*)\*\*([^*\n]+?)\*\*(?!\*)", r"\1", s)),
        ("whitespace", lambda s: " ".join(s.split())),
    ]
    changes = []
    for name, apply in rules:
        changed = apply(text)
        if changed != text:
            changes.append(name)
        text = changed
    return text, changes


def records(sheet, columns):
    rows = iter(sheet.values)
    headers = list(next(rows))
    indices = [headers.index(col) for col in columns]
    for number, row in enumerate(rows, 2):
        selected = [row[i] if i < len(row) else None for i in indices]
        if any(v is not None for v in selected):
            yield number, selected


def write_corpus(path, records_in, reference=None):
    counts = Counter()
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["worksheet_row", "source_id", "label_as_supplied", "workbook_text",
                         "source_text", "clean_candidate", "source_check", "changes", "review_flags"])
        pairs = (zip_longest(records_in, reference) if reference is not None
                 else ((entry, None) for entry in records_in))
        for entry, source in pairs:
            if entry is None or (reference is not None and source is None):
                raise ValueError("Workbook and primary CSV have different row counts")
            number, values = entry
            raw, label, *ids = values
            if not isinstance(raw, str) or label not in (0, 1):
                raise ValueError(f"Unresolved text or label at worksheet row {number}")
            original, check = raw, "workbook"
            if source is not None:
                original = source["Content"]
                if str(int(label)) != source["Label"]:
                    raise ValueError(f"Primary label mismatch at row {number}")
                if raw == original:
                    check = "exact"
                elif original.encode("utf-8").decode("ascii", errors="replace") == raw:
                    check = "verified_lossy_encoding_projection"
                else:
                    raise ValueError(f"Primary source alignment unresolved at row {number}")
            cleaned, changes = clean_candidate(original)
            flags = []
            if "\ufffd" in cleaned:
                flags.append("replacement_character")
            if re.search(r"</?[a-zA-Z][^>]*>|\[[^\]]+\]\(|\*\*|&(?:amp|nbsp|quot);", cleaned):
                flags.append("markup_review")
            if not cleaned:
                flags.append("empty_after_cleaning")
            writer.writerow([number, ids[0] if ids else number, int(label), raw, original,
                             cleaned, check, "|".join(changes), "|".join(flags)])
            counts.update(["rows", check, f"label_{int(label)}"])
            counts.update(changes)
            counts.update(flags)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workbook", "primary_csv", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb = load_workbook(args.workbook, read_only=True, data_only=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            stage = Path(temp) / "candidate"
            stage.mkdir()
            report = {"workbook_sha256": digest(args.workbook), "primary_csv_sha256": digest(args.primary_csv),
                      "ftfy_version": ftfy.__version__, "script_sha256": digest(Path(__file__))}
            with args.primary_csv.open(encoding="utf-8-sig", newline="") as stream:
                report["primary"] = write_corpus(stage / "primary_review.csv",
                    records(wb["Primary Training Dataset"], ["Content", "Label"]), csv.DictReader(stream))
            report["supplementary_test_only"] = write_corpus(stage / "supplementary_review.csv",
                records(wb["Final Supplementary Dataset"], ["Post text", "Final Annotation", "Review ID"]))
            (stage / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            os.rename(stage, args.output)
    finally:
        wb.close()


if __name__ == "__main__":
    main()
