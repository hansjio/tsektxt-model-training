"""Compare one visible cue mask per record with a length-matched ordinary-word mask."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from name_audit.text_ops import find_candidate_matches
from src.evaluate_frozen_human_benchmark import load_config, model_class_indices

WORD = re.compile(r'\b[^\W\d_]+\b')
TAG = re.compile(r'(?<!\w)#[\w]+')
HANDLE = re.compile(r'(?<![\w@])@[\w]+')
LINK = re.compile(r'https?://\S+|\bwww\.\S+', re.I)
MODELS = ('roberta-tagalog', 'mbert', 'xlmr')


def cue_matches(text, institutions):
    spans = {'Political name': [(match.start, match.end) for match in find_candidate_matches(text)],
             'Hashtag': [match.span() for match in TAG.finditer(text)],
             'Handle': [match.span() for match in HANDLE.finditer(text)], 'Institution': []}
    for phrase in re.split(r'\s*;\s*|\s*\|\s*', institutions):
        phrase = phrase.strip()
        if not phrase or phrase.casefold() in {'none', 'nan', 'unknown'} or len(phrase) < 3:
            continue
        pattern = re.compile(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', re.I)
        spans['Institution'].extend(match.span() for match in pattern.finditer(text))
    links = [match.span() for match in LINK.finditer(text)]
    return {cue: [(start, end) for start, end in hits if all(end <= left or start >= right for left, right in links)]
            for cue, hits in spans.items()}


def masked(text, span):
    start, end = span
    return f'{text[:start]}{text[end:]}'


def create_pairs(rows, tokenizer, max_tokens, cap):
    selected = {}
    for row in rows:
        text = row['text']
        claimed = str(row.get('Institutions mentioned') or '')
        spans = cue_matches(text, claimed)
        if not any(spans.values()):
            continue
        encoded = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
        offsets = encoded['offset_mapping']
        end_of_input = max(end for _, end in offsets)
        blocked = [s for hits in spans.values() for s in hits] + [m.span() for m in LINK.finditer(text)]
        words = [m.span() for m in WORD.finditer(text[:end_of_input]) if len(m.group()) >= 3
                 and all(m.end() <= start or m.start() >= end for start, end in blocked)]
        for cue, matches in spans.items():
            visible = sorted(s for s in matches if s[1] <= end_of_input)
            if not visible or not words:
                continue
            first = visible[0]
            token_count = lambda span: sum(start < span[1] and end > span[0] for start, end in offsets if end > start)
            cue_length = first[1] - first[0]
            cue_tokens = token_count(first)
            near = [span for span in words if token_count(span) == cue_tokens and abs(span[1] - span[0] - cue_length) <= 2]
            if not near:
                continue
            control = min(near, key=lambda span: (abs(span[0] - first[0]), span[0]))
            selected.setdefault(cue, []).append((row['post_id'], text, masked(text, first), masked(text, control)))
    return {cue: sorted(items, key=lambda item: hashlib.sha256(item[0].encode()).digest())[:cap] for cue, items in selected.items()}


def scores(model, tokenizer, texts, not_credible_index, max_tokens, device):
    out = []
    for i in range(0, len(texts), 16):
        batch = tokenizer(texts[i:i + 16], padding=True, truncation=True, max_length=max_tokens, return_tensors='pt').to(device)
        with torch.inference_mode():
            probs = model(**batch).logits.float().softmax(dim=-1)[:, not_credible_index]
        out.extend(probs.cpu().tolist())
    return np.array(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--predictions-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--per-cue', type=int, default=24)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/config.yaml')
    args = parser.parse_args()
    df = pd.read_csv(args.csv, dtype={'post_id': str}, keep_default_na=False)
    rows = df[df['Language pattern'].str.casefold().eq('taglish')].to_dict('records')
    cfg = load_config(str(args.config))
    max_tokens = int(cfg['training']['max_length'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(8, torch.get_num_threads()))
    summary = []
    for key in MODELS:
        spec = cfg['_benchmark_models'][key]
        repo, revision = spec['repo_id'], spec['revision']
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision).to(device).eval()
        nc, _ = model_class_indices(model)
        original = pd.read_csv(args.predictions_dir / f'{key}_predictions.csv', dtype={'post_id': str}).set_index('post_id')
        if not original.index.is_unique:
            raise ValueError(f'{key} predictions contain duplicate record IDs')
        for cue, items in create_pairs(rows, tokenizer, max_tokens, args.per_cue).items():
            ids, _, treatment, control = zip(*items, strict=True)
            before = original.loc[list(ids), 'prob_not_credible'].to_numpy()
            after, ordinary = np.split(scores(model, tokenizer, list(treatment + control), nc, max_tokens, device), 2)
            abs_delta = np.abs(after - before)
            control_delta = np.abs(ordinary - before)
            summary.append({'model': key, 'cue': cue, 'n': len(items),
                            'mean_abs_score_change': float(abs_delta.mean()),
                            'mean_abs_control_change': float(control_delta.mean()),
                            'mean_signed_score_change': float((after - before).mean()),
                            'mean_excess_abs_change': float((abs_delta - control_delta).mean()),
                            'flips': int(((before >= .5) != (after >= .5)).sum())})
        del model, tokenizer
        print(f'{key} complete', flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'complete': key == MODELS[-1], 'masking': summary}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
