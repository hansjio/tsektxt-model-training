"""Trace review rows and write source-specific project labels to a new crosswalk."""
import argparse
import csv
import hashlib
import io
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path


# Cruz confirmed 0 = real and 1 = fake in Tagalog-fake-news issue 2.
# Fernandez's CSV names its two categories. TsekTxt uses 1 = credible.
PROJECT_LABEL = {
    "Cruz": {"0": "1", "1": "0"},
    "Fernandez": {"Credible": "1", "Not Credible": "0"},
}


def key(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.sha256(normalized.encode()).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("review_csv", "source_dir", "output_csv"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    sources = defaultdict(set)
    archives = [
        ("Cruz", "cruz.zip", "fakenews/full.csv", "article", "label"),
        ("Fernandez", "fernandez.zip", "Philippine Fake News Corpus.csv", "Content", "Label"),
    ]
    for corpus, filename, member, content, label in archives:
        with zipfile.ZipFile(args.source_dir / filename) as archive:
            with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as data:
                for row in csv.DictReader(data):
                    sources[key(row[content])].add((corpus, row[label]))

    with args.review_csv.open(encoding="utf-8", newline="") as data:
        with args.output_csv.open("x", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["worksheet_row", "match_basis", "matched_corpus", "original_label",
                             "label_as_supplied", "verified_project_label", "label_status"])
            for row in csv.DictReader(data):
                original = sources.get(key(row["source_text"]), set())
                cleaned = sources.get(key(row["clean_candidate"]), set())
                matches = original | cleaned
                if len(matches) == 1:
                    corpus, label = next(iter(matches))
                    basis = "source_text" if original else "clean_candidate"
                    verified = PROJECT_LABEL[corpus][label]
                    status = "retained" if verified == row["label_as_supplied"] else "corrected"
                else:
                    basis = corpus = "ambiguous" if matches else "unmatched"
                    label = ""
                    verified, status = "", "hold"
                writer.writerow([row["worksheet_row"], basis, corpus, label, row["label_as_supplied"],
                                 verified, status])


if __name__ == "__main__":
    main()
