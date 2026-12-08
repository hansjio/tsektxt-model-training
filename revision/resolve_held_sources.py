"""Resolve v1 held rows against both releases. Run from the model-training repo."""
import csv
import hashlib
import io
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
import ftfy.bad_codecs  # registers sloppy-windows-1252

base = Path(__file__).resolve().parents[1] / 'data/external'
src = base / 'revision_source_check'
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)
def key(text):
    return hashlib.sha256(' '.join(text.split()).encode()).digest()

rows = list(read(src / 'verified_project_labels.csv'))
held = {r['worksheet_row'] for r in rows if r['label_status'] == 'hold'}
wanted = {key(r['source_text']): r['worksheet_row'] for r in read(base / 'revision_v1_review/primary_review.csv') if r['worksheet_row'] in held}
assert len(wanted) == len(held) == 54
hits = defaultdict(set)
for corpus, archive, member, field, label in [
    ('Fernandez','fernandez','Philippine Fake News Corpus.csv','Content','Label'),
    ('Cruz','cruz','fakenews/full.csv','article','label'),
]:
    with zipfile.ZipFile(src / (archive+'.zip')) as z, io.TextIOWrapper(z.open(member),encoding='utf-8-sig',newline='') as stream:
        for n, item in enumerate(csv.DictReader(stream), 2):
            raw = item[field]
            recoded = raw.encode().decode('sloppy-windows-1252')
            variants = [(raw,'original'), (recoded,'utf8_as_sloppy_cp1252')]
            if recoded.startswith("'"):
                variants.append((recoded[1:], 'utf8_as_sloppy_cp1252_plus_missing_initial_apostrophe'))
            for text, rule in variants:
                row_id = wanted.get(key(text))
                if row_id:
                    hits[row_id].add((corpus,n,item[label],rule))
delta = []
for row in rows:
    if row['worksheet_row'] in held:
        (corpus, n, label, rule), = hits[row['worksheet_row']]
        assert corpus == 'Fernandez'
        verified = {'Credible':'1','Not Credible':'0'}[label]
        row.update(matched_corpus=corpus, original_label=label, verified_project_label=verified,
                   label_status='retained' if verified == row['label_as_supplied'] else 'corrected', match_basis=rule)
        delta.append({**row, 'source_csv_row': str(n)})
for name, data in [('verified_project_labels_v2.csv', rows), ('held_resolution_54.csv', delta)]:
    path = src / name
    if not path.exists():
        with path.open('x',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    assert list(read(path)) == data
print(Counter(r['match_basis'] for r in delta), Counter(r['verified_project_label'] for r in rows), Counter(r['label_status'] for r in rows))
