"""Audit the pinned WHOLESAM export. Writes private review files to a new directory."""
import argparse
import csv
import hashlib
import io
import json
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import ftfy
from openpyxl import load_workbook

from audit_text_overlap import audit_overlap


SNAPSHOT = "55ce299368b4bf563f6e4ef058f642d9cd321c2a768bb0e1c3c2ce5ee54ec6e9"
DATA = Path(__file__).resolve().parents[1] / "data/external"
REVIEW = DATA / "revision_v1_review"
SOURCE = DATA / "revision_source_check"
ESCAPE = re.compile(r"_x(00(?:81|8[fF]|9[dD]))_", re.I)
TAG = re.compile(r"</?(?:a|p|div|blockquote|script|iframe)\b[^<>]*>", re.I)
DONATION = re.compile(r"Did you like this post\? Help ThinkingPinoy(?:\.com)? stay up! Even as little as 50 pesos will be a great help!$")
SOFT_HYPHEN = re.compile(r"(?<=[^\W\d_])\u00ad(?=[^\W\d_])")
MARKERS = {
    "donation prompt": re.compile(r"Help ThinkingPinoy(?:\.com)? stay up!", re.I),
    "featured comment footer": re.compile(r"This is a GRP Featured Comment", re.I),
    "comment invitation": re.compile(r"leave your comments below", re.I),
    "return visit invitation": re.compile(r"visit our website more often", re.I),
    "ministry contact footer": re.compile(r"For this and other materials contact ODB", re.I),
    "possible terminal credit": re.compile(r"\bSources?\s*:\s*.{1,100}$", re.I),
    "possible embedded advertisement label": re.compile(r"(?<=[.!?])Advertisement(?=[A-Z“\"])"),
    "possible verdict language": re.compile(r"\b(?:our verdict\b|fact.check rating\b|rated (?:false|misleading)\b|verdict\s*:)", re.I),
}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def by_id(path):
    indexed = {}
    for row in rows(path):
        key = int(row["worksheet_row"])
        if key in indexed:
            raise ValueError(f"Duplicate ID {key} in {path}")
        indexed[key] = row
    return indexed


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def sheet_rows(sheet, header, fields):
    it = iter(sheet.values)
    for _ in range(header):
        names = next(it)
    cols = [names.index(field) for field in fields]
    for number, row in enumerate(it, header + 1):
        values = [row[c] if c < len(row) else None for c in cols]
        if any(value is not None for value in values):
            yield number, values


def source_repairs():
    held = {int(r["source_csv_row"]): r for r in rows(SOURCE / "held_resolution_54.csv")}
    assert len(held) == 54
    result = {}
    with zipfile.ZipFile(SOURCE / "fernandez.zip") as z, io.TextIOWrapper(
        z.open("Philippine Fake News Corpus.csv"), encoding="utf-8-sig", newline=""
    ) as src:
        for i, article in enumerate(csv.DictReader(src), 2):
            if i in held:
                r = held[i]
                assert article["Label"] == r["original_label"]
                result[int(r["worksheet_row"])] = (i, article["Content"], r["match_basis"])
            if i == 12686:
                assert "rustling). \ufffdData showed crimes" in article["Content"]
    assert len(result) == 54
    return result


def source_spacing(text):
    return " ".join(ftfy.fix_encoding(text).replace("\u200b", " ").replace("\ufeff", "").split())


def edits(before, after):
    chunks = []
    if before != after:
        for kind, i, j, a, b in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
            if kind != "equal":
                chunks.append(dict(start=i, end=j, old=before[i:j], new=after[a:b],
                                   left=before[max(0, i-30):i], right=before[j:j+30]))
    replay = before
    for c in reversed(chunks):
        assert replay[c["start"]:c["end"]] == c["old"]
        replay = replay[:c["start"]] + c["new"] + replay[c["end"]:]
    assert replay == after
    return chunks


def clean_surface(text):
    # Only the observed element names. Leave angle-bracket addresses and SMS instructions intact.
    if TAG.search(text):
        text = " ".join(TAG.sub(" ", text).split())
    text = SOFT_HYPHEN.sub("", text)
    text = re.sub(r'(?<=”)\x9d(?=\w)', " ", text)
    text = re.sub(r'(?<=”)\x9d', "", text)
    footer = DONATION.search(text)
    if footer:
        prefix = text[:footer.start()]
        if prefix and (prefix[-1].isspace() or prefix[-1] in ".!?:”\")]" or prefix.endswith("___")):
            text = re.sub(r"_{3,}$", "", prefix).rstrip()
    return text


def record(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=True) + "\n")


def run(workbook, out):
    assert file_hash(workbook) == SNAPSHOT, "Wrong workbook snapshot"
    cross = by_id(SOURCE / "verified_project_labels_v2.csv")
    flags = by_id(REVIEW / "update1_encoding_flags.csv")
    repairs = source_repairs()
    wb = load_workbook(workbook, read_only=True, data_only=True)
    try:
        primary = {}
        for tabrow, (key, text, label, flag) in sheet_rows(wb["Primary Corpus - Current"], 2,
                ["worksheet_row", "clean_candidate", "verified_project_label", "review_flags"]):
            key = int(key)
            assert key not in primary and isinstance(text, str) and str(int(label)) == cross[key]["verified_project_label"] and float(label) == int(label)
            primary[key] = (tabrow, text, int(label), flag or "")
        supp = {}
        for tabrow, (rid, text) in sheet_rows(wb["Final Supplementary Dataset"], 1, ["Review ID", "Post text"]):
            assert rid not in supp and isinstance(text, str) and text.strip()
            supp[rid] = (tabrow, text)
    finally:
        wb.close()
    assert len(primary) == 25398 and set(primary) == set(cross) and len(supp) == 300
    count = Counter()
    reasons = Counter()
    observed = set()
    escapes = set()
    docs = {}
    edge = defaultdict(list)
    raw_hashes = Counter()
    with (out/"text_review.jsonl").open("x", encoding="utf-8") as log, (out/"publisher_markers.jsonl").open("x", encoding="utf-8") as markers, (out/"master_proposals.csv").open("x", encoding="utf-8-sig", newline="") as changeset:
        sheet = csv.writer(changeset)
        sheet.writerow(["worksheet_row","current_tab_row","verified_project_label","corpus","reasons","candidate_sha256_decoded","proposed_text"])
        for evidence in rows(REVIEW / "primary_review.csv"):
            key = int(evidence["worksheet_row"])
            assert key not in observed
            observed.add(key)
            tabrow, raw, label, flag = primary[key]
            before = ESCAPE.sub(lambda m: chr(int(m[1], 16)), raw)
            assert before == evidence["clean_candidate"] and flag == evidence["review_flags"]
            raw_hashes[sha(before)] += 1
            tags, holds = [], []
            if raw != before:
                assert tabrow == int(flags[key]["current_tab_row"])
                escapes.add(key)
                tags.append("OOXML escape verified against candidate")
            text = before
            if key in repairs:
                line, original, basis = repairs[key]
                projected = original.encode().decode("sloppy-windows-1252")
                if "missing_initial_apostrophe" in basis:
                    assert projected.startswith("'")
                    projected = projected[1:]
                assert " ".join(projected.split()) == " ".join(evidence["source_text"].split())
                text = source_spacing(original)
                if text != before:
                    tags.append(f"restore aligned Fernandez release row {line}")
            if "bold_wrapper" in evidence["changes"]:
                if key not in repairs:
                    text = source_spacing(evidence["source_text"])
                tags.append("restore original asterisks")
            if flag:
                tags.extend(flag.split("|"))
            if "**" in text:
                tags.append("retain masking or section punctuation")
            if '""' in evidence["source_text"] or '""' in text:
                tags.append("retain adjacent quotes verbatim")
            if "<space>" in text.lower() or "<emeterio_" in text.lower() or "[ MindaNews ](" in text:
                tags.append("retain literal instructions, contact or caption")
            if TAG.search(text):
                assert key in {1669,1778,8043,14309,16655,19895,19985,23624}
                tags.append("remove HTML tags and retain visible text")
            marker_matches = []
            for kind, pattern in MARKERS.items():
                for m in pattern.finditer(before):
                    marker_matches.append(dict(kind=kind, start=m.start(), end=m.end(),
                                               context=before[max(0,m.start()-55):m.end()+70]))
            if marker_matches:
                record(markers, dict(worksheet_row=key, corpus=cross[key]["matched_corpus"], label=label,
                                     matches=marker_matches))
            for side, words in (("first", before.lower().split()[:8]), ("last", before.lower().split()[-8:])):
                if len(words) == 8:
                    edge[(side, " ".join(words))].append(key)
            clean = clean_surface(text)
            assert clean_surface(clean) == clean and clean.strip()
            if DONATION.search(text) and not DONATION.search(clean):
                tags.append("remove complete terminal donation prompt")
            if SOFT_HYPHEN.search(text):
                tags.append("remove discretionary hyphen between letters")
            if "\xad" in clean:
                holds.append("discretionary hyphen at ambiguous boundary")
            if "\x9d" in text and clean.count("\x9d") < text.count("\x9d"):
                tags.append("remove redundant control after closing quotation")
            if re.search(r"[\x80-\x9f]", clean):
                holds.append("residual control; inspect original punctuation")
            if "\ufffd" in clean:
                holds.append("replacement character also present in Fernandez row 12686")
            if re.search(r"[\ue000-\uf8ff]", clean):
                holds.append("private-use glyph; rendering uncertain")
            if key == 6265:
                holds.append("mixed emphasis and stage directions; restored original delimiters for review")
            if tags or holds or clean != before:
                status = "hold" if holds else "propose" if before != clean else "retain"
                count[status] += 1
                reasons.update(tags)
                changes = edits(before, clean)
                if status == "propose":
                    sheet.writerow([key,tabrow,label,cross[key]["matched_corpus"]," | ".join(tags),sha(before),clean])
                record(log, dict(worksheet_row=key, current_tab_row=tabrow, corpus=cross[key]["matched_corpus"],
                                 verified_project_label=label, status=status, findings=tags, holds=holds,
                                 escape_spans=[dict(start=m.start(),end=m.end(),literal=m[0]) for m in ESCAPE.finditer(raw)],
                                 candidate_sha256=sha(before), proposed_sha256=sha(clean), edits=changes,
                                 proposed_text=clean if changes else None,
                                 review_context=[before[max(0,m.start()-24):m.end()+24] for m in
                                     re.finditer(r'\*{2,}|""|[\x80-\x9f\ufffd]|<[^<>]{1,80}>|\[ MindaNews \]\(',before)]))
            count["changed"] += before != clean
            count["markup_flags"] += "markup_review" in flag
            count["marker_rows"] += bool(marker_matches)
            docs[key] = (clean, label, cross[key]["matched_corpus"])
    assert observed == set(primary) and escapes == set(flags) and len(flags) == 93 and count["markup_flags"] == 170
    with (out/"repeated_edges.jsonl").open("x", encoding="utf-8") as stream:
        for (side, phrase), keys in sorted(edge.items()):
            if len(keys) >= 5:
                record(stream, dict(edge=side, phrase=phrase, worksheet_rows=keys,
                                    corpus_labels=dict(Counter(f"{docs[k][2]} / {docs[k][1]}" for k in keys))))
    summary = dict(snapshot_sha256=SNAPSHOT, primary=len(docs), supplementary_test_only=len(supp),
                   label_counts=dict(Counter(d[1] for d in docs.values())), escape_rows=len(escapes),
                   review_counts=dict(count), findings=dict(reasons),
                   exact_groups_before=sum(n > 1 for n in raw_hashes.values()),
                   inputs={p.name:file_hash(p) for p in (REVIEW/"primary_review.csv",REVIEW/"update1_encoding_flags.csv",
                           SOURCE/"verified_project_labels_v2.csv",SOURCE/"held_resolution_54.csv",SOURCE/"fernandez.zip")},
                   ftfy_version=ftfy.__version__)
    summary["duplicates"] = audit_overlap(docs, supp, out)
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires Python without -O")
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        folder = Path(staging) / "audit"
        folder.mkdir()
        run(args.workbook, folder)
        folder.rename(args.output)
