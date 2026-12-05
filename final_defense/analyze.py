"""Create final-defense aggregates from a frozen researcher CSV and saved predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score

MODELS = ('roberta-tagalog', 'mbert', 'xlmr')
DISPLAY = ('RoBERTa-Tagalog', 'mBERT', 'XLM-RoBERTa')
URL = re.compile(r'https?://[^\s<>\])]+|\bwww\.[^\s<>\])]+', re.I)
HASHTAG = re.compile(r'(?<!\w)#[\w]+')
HANDLE = re.compile(r'(?<![\w@])@[\w]+')
NUMBER = re.compile(r'\b\d+(?:[.,]\d+)*\b')
MIN_SUPPORT = 10


def field(rows: pd.DataFrame, name: str) -> pd.Series:
    return rows[name].fillna('').astype(str).str.strip()


def url_keys(value: str) -> set[str]:
    return {re.sub(r'^https?://(?:www\.)?|[?&#].*$', '', u, flags=re.I).rstrip('/.,;').lower()
            for u in URL.findall(value)}


def dependence_groups(rows: pd.DataFrame) -> np.ndarray:
    """Conservatively group records sharing a recorded evidence URL or post URL."""
    parent = list(range(len(rows)))
    first = {}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (post, evidence) in enumerate(zip(field(rows, 'Original post URL'), field(rows, 'Evidence URL(s)'), strict=True)):
        for key in url_keys(post) | url_keys(evidence):
            if '/' not in key or key.endswith('/'):
                continue
            if key in first:
                parent[root(i)] = root(first[key])
            else:
                first[key] = i
    _, groups = np.unique([root(i) for i in range(len(rows))], return_inverse=True)
    return groups


def cue_columns(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    text = field(rows, 'text').str.replace(URL, '', regex=True)
    return {
        'Political actor recorded': field(rows, 'Candidate political actor(s)').ne('').to_numpy(),
        'Institution recorded': field(rows, 'Institutions mentioned').ne('').to_numpy(),
        'Hashtag in text': text.str.contains(HASHTAG).to_numpy(),
        'Handle in text': text.str.contains(HANDLE).to_numpy(),
        'URL in text': field(rows, 'text').str.contains(URL).to_numpy(),
        'Numeric expression in text': text.str.contains(NUMBER).to_numpy(),
        'Media reference recorded': field(rows, 'Media reference terms in text').ne('').to_numpy(),
        'Ordinary-user source': field(rows, 'Source type').str.casefold().eq('ordinary_user').to_numpy(),
    }


def cue_associations(rows: pd.DataFrame, resamples: int) -> tuple[list[dict], dict]:
    y = rows['human_final_label'].eq(0).to_numpy()
    groups = dependence_groups(rows)
    group_count = int(groups.max() + 1)
    rng = np.random.default_rng(20261206)
    sampled = rng.multinomial(group_count, np.repeat(1 / group_count, group_count), size=resamples)
    batch = field(rows, 'Source batch').replace('', 'unrecorded').to_numpy()
    associations = []
    for name, present in cue_columns(rows).items():
        a, b = int(present.sum()), int((~present).sum())
        if min(a, b) < MIN_SUPPORT:
            continue
        nc_present, nc_absent = int((y & present).sum()), int((y & ~present).sum())
        by_batch = []
        for code in sorted(set(batch)):
            in_batch = batch == code
            if min(int((in_batch & present).sum()), int((in_batch & ~present).sum())) >= 5:
                by_batch.append(in_batch)
        adjusted = None
        ci = None
        if by_batch:
            cells = np.array([
                [np.bincount(groups, weights=cell.astype(int), minlength=group_count)
                 for cell in (in_batch & present, in_batch & ~present, in_batch & present & y, in_batch & ~present & y)]
                for in_batch in by_batch
            ])
            counts = np.concatenate((cells.sum(axis=2, keepdims=True), cells @ sampled.T), axis=2)
            have, lack, bad_have, bad_lack = counts.transpose(1, 0, 2)
            valid = (have > 0) & (lack > 0)
            weight = np.divide(have * lack, have + lack, where=valid, out=np.zeros_like(have))
            diff = (np.divide(bad_have, have, where=valid, out=np.zeros_like(have))
                    - np.divide(bad_lack, lack, where=valid, out=np.zeros_like(lack)))
            total_weight = weight.sum(axis=0)
            effects = np.divide((diff * weight).sum(axis=0), total_weight,
                                where=total_weight > 0, out=np.full_like(total_weight, np.nan))
            adjusted = float(effects[0])
            if np.isfinite(effects[1:]).sum() >= resamples * 0.9:
                ci = np.nanquantile(effects[1:], [0.025, 0.975]).tolist()
        associations.append({
            'cue': name, 'n_present': a, 'n_absent': b, 'not_credible_present': nc_present,
            'not_credible_absent': nc_absent, 'risk_difference': nc_present / a - nc_absent / b,
            'adjusted_risk_difference': adjusted, 'bootstrap_ci': ci,
            'overlap_batches': len(by_batch), 'overlap_n': int(np.logical_or.reduce(by_batch).sum()) if by_batch else 0,
        })
    associations.sort(key=lambda item: -abs(item['adjusted_risk_difference'] or 0))
    return associations, {'evidence_or_post_url_clusters': group_count, 'cluster_bootstrap_resamples': resamples,
                           'adjustment': 'Within source-batch risk differences, weighted by n_present*n_absent/n; at least five posts in each cue group per included batch.'}


def metrics(truth: pd.Series, prediction: pd.Series, score: pd.Series) -> dict:
    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    if len(set(truth)) < 2:
        return {'accuracy': float(accuracy_score(truth, prediction)), 'confusion_0_1': matrix.tolist()}
    return {
        'accuracy': float(accuracy_score(truth, prediction)),
        'balanced_accuracy': float(balanced_accuracy_score(truth, prediction)),
        'weighted_f1': float(f1_score(truth, prediction, average='weighted', zero_division=0)),
        'macro_f1': float(f1_score(truth, prediction, average='macro', zero_division=0)),
        'mcc': float(matthews_corrcoef(truth, prediction)),
        'not_credible_recall': float(matrix[0, 0] / matrix[0].sum()),
        'credible_recall': float(matrix[1, 1] / matrix[1].sum()),
        'roc_auc_not_credible': float(roc_auc_score(truth.eq(0), score)),
        'average_precision_not_credible': float(average_precision_score(truth.eq(0), score)),
        'confusion_0_1': matrix.tolist(),
    }


def benchmark(rows: pd.DataFrame) -> dict:
    truth = rows['human_final_label']
    score = pd.Series(np.ones(len(rows)), index=rows.index)
    output = {'n': len(rows), 'credible': int(truth.eq(1).sum()), 'not_credible': int(truth.eq(0).sum()),
              'metrics': {'always-not-credible': metrics(truth, pd.Series(0, index=rows.index), score)}}
    for key in (*MODELS, 'tfidf'):
        if f'{key}_label' in rows:
            output['metrics'][key] = metrics(truth, rows[f'{key}_label'], rows[f'{key}_score'])
    return output


def errors(rows: pd.DataFrame, columns: tuple[str, ...]) -> dict:
    output = {}
    for column in columns:
        bins = []
        for category, group in rows.groupby(column, dropna=False):
            if len(group) < MIN_SUPPORT:
                continue
            entry = benchmark(group)
            entry['category'] = str(category) if pd.notna(category) else 'unrecorded'
            bins.append(entry)
        output[column] = sorted(bins, key=lambda entry: -entry['n'])
    return output


def candidate_pairs(rows: pd.DataFrame) -> list[dict]:
    summaries = field(rows, 'Claim summary')
    rows = rows.loc[summaries.str.len().ge(16)].reset_index(drop=True)
    summaries = field(rows, 'Claim summary')
    if len(rows) < 2:
        return []
    # Retrieval only. A human must confirm the same assertion and stance for any showcase pair.
    vectors = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)).fit_transform(summaries)
    similarity = (vectors @ vectors.T).toarray()
    evidence = [url_keys(value) for value in field(rows, 'Evidence URL(s)')]
    pairs = []
    for i, j in zip(*np.where(np.triu(similarity >= 0.42, k=1)), strict=True):
        first, second = rows.iloc[i], rows.iloc[j]
        if similarity[i, j] < 0.42 or first.human_final_label != second.human_final_label:
            continue
        shared = bool(evidence[i] & evidence[j])
        if not shared and similarity[i, j] < 0.63:
            continue
        score_diff = {m: abs(float(first[f'{m}_score']) - float(second[f'{m}_score']))
                      for m in MODELS if f'{m}_score' in rows}
        pairs.append({'ids': [first.post_id, second.post_id], 'summaries': [summaries[i], summaries[j]],
                      'platforms': [first.Platform, second.Platform], 'label': int(first.human_final_label),
                      'summary_similarity': float(similarity[i, j]), 'shared_evidence_url': shared,
                      'absolute_score_difference': score_diff})
    pairs.sort(key=lambda pair: (pair['shared_evidence_url'], pair['summary_similarity']), reverse=True)
    return pairs[:16]


def load_predictions(rows: pd.DataFrame, directory: Path | None) -> pd.DataFrame:
    if directory is None:
        return rows
    for key in (*MODELS, 'tfidf'):
        path = directory / f'{key}_predictions.csv'
        if key == 'tfidf' and not path.exists():
            continue
        predictions = pd.read_csv(path, dtype={'post_id': str}).set_index('post_id')
        if not predictions.index.is_unique or set(predictions.index) != set(rows.post_id):
            raise ValueError(f'{key} prediction IDs differ from frozen IDs')
        predictions = predictions.loc[rows.post_id]
        if not np.array_equal(predictions.human_label.to_numpy(), rows.human_final_label.to_numpy()):
            raise ValueError(f'{key} prediction labels differ from the frozen labels')
        rows[f'{key}_label'] = predictions.predicted_label.to_numpy()
        rows[f'{key}_score'] = predictions.prob_not_credible.to_numpy()
    return rows


def save_figures(output: Path, report: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
    cue_rows = [row for row in report['cue_associations'] if row['adjusted_risk_difference'] is not None]
    if cue_rows:
        fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
        for i, row in enumerate(cue_rows):
            if row['bootstrap_ci'] is not None:
                ax.hlines(i, *row['bootstrap_ci'], color='#4b7588', lw=2)
            ax.scatter(row['adjusted_risk_difference'], i, color='#154c66', zorder=3)
        ax.axvline(0, color='#8c9498', ls='--')
        ax.set_yticks(range(len(cue_rows)), [f"{row['cue']} (n={row['overlap_n']})" for row in cue_rows])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel('Difference in not-credible share, cue present minus absent (percentage points)')
        ax.set_title(f"Observable cues and researcher-adjudicated labels\nTaglish records, within collection batch (n={report['cohort']['n']})", loc='left')
        fig.savefig(output / 'cue_associations.png', dpi=260)
        plt.close(fig)
    selected = report['cohorts']['taglish']['metrics']
    if all(key in selected for key in MODELS):
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), layout='constrained')
        matrix_peak = max(np.asarray(selected[key]['confusion_0_1']).max() for key in MODELS)
        for ax, key, title in zip(axes, MODELS, DISPLAY, strict=True):
            values = np.asarray(selected[key]['confusion_0_1'])
            ax.imshow(values, cmap='Blues', vmin=0, vmax=matrix_peak)
            for (i, j), value in np.ndenumerate(values):
                ax.text(j, i, str(value), ha='center', va='center', color='white' if value > matrix_peak * .62 else '#101d29')
            ax.set(xticks=[0, 1], xticklabels=['Not credible', 'Credible'], yticks=[0, 1],
                   yticklabels=['Not credible', 'Credible'], title=title, xlabel='Prediction')
        axes[0].set_ylabel('Researcher label')
        fig.savefig(output / 'taglish_confusion_matrices.png', dpi=260)
        plt.close(fig)
        groups = report['error_groups']['Claim type']
        if groups:
            fig, ax = plt.subplots(figsize=(8.5, max(3.0, .52 * len(groups) + 1.6)), layout='constrained')
            rates = [[1 - row['metrics'][key]['accuracy'] for key in MODELS] for row in groups]
            image = ax.imshow(rates, cmap='Blues', vmin=0, vmax=1, aspect='auto')
            for (i, j), value in np.ndenumerate(rates):
                ax.text(j, i, f'{value:.0%}', ha='center', va='center', color='white' if value > .6 else '#101d29')
            ax.set_xticks(range(len(DISPLAY)), DISPLAY)
            ax.set_yticks(range(len(groups)), [f"{row['category'].replace('_', ' ')} (n={row['n']})" for row in groups])
            ax.set_title('Taglish model error rate by recorded claim type', loc='left')
            fig.colorbar(image, ax=ax, format=PercentFormatter(1), label='Error rate')
            fig.savefig(output / 'claim_type_errors.png', dpi=260)
            plt.close(fig)
    masking = report['masking']
    if masking:
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.0), sharex=True, layout='constrained')
        for ax, key, title in zip(axes, MODELS, DISPLAY, strict=True):
            items = [row for row in masking if row['model'] == key]
            idx = np.arange(len(items))
            ax.barh(idx - .17, [row['mean_abs_score_change'] for row in items], .32, label='Cue removed', color='#195974')
            ax.barh(idx + .17, [row['mean_abs_control_change'] for row in items], .32, label='Ordinary word removed', color='#9ab8c3')
            ax.set_yticks(idx, [f"{row['cue']} (n={row['n']})" for row in items])
            ax.invert_yaxis()
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.set_title(title)
        axes[0].legend(loc='lower right', fontsize=8)
        fig.supxlabel('Mean absolute change in the not-credible model score (percentage points)')
        fig.savefig(output / 'cue_masking.png', dpi=260)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--predictions-dir', type=Path)
    parser.add_argument('--masking-json', type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--resamples', type=int, default=2000)
    args = parser.parse_args()
    rows = pd.read_csv(args.csv, dtype={'post_id': str})
    if rows.post_id.isna().any() or rows.post_id.duplicated().any() or set(rows.human_final_label) != {0, 1}:
        raise ValueError('Expected unique record IDs and both binary labels in a frozen benchmark')
    rows = load_predictions(rows, args.predictions_dir)
    taglish = rows.loc[field(rows, 'Language pattern').str.casefold().eq('taglish')].reset_index(drop=True)
    dates = pd.to_datetime(field(taglish, 'Post date'), errors='coerce', format='mixed')
    strict = taglish[field(taglish, 'Evidence URL(s)').str.contains(URL)
                     & dates.between('2022-02-08', '2022-05-09')
                     & field(taglish, 'Has checkable claim').str.casefold().eq('yes')].reset_index(drop=True)
    originals = taglish[field(taglish, 'Text origin').isin(['copied_from_post', 'original_public_post_caption'])]
    if taglish.empty:
        raise ValueError('No frozen rows are marked Taglish')
    cues, cue_method = cue_associations(taglish, args.resamples)
    strict_cues, _ = cue_associations(strict, args.resamples) if len(strict) else ([], {})
    cohorts = {name: benchmark(group) for name, group in (
        ('researcher_final', rows), ('taglish', taglish), ('taglish_evidence_url', strict), ('taglish_original_posts', originals),
    ) if len(group)}
    report = {'schema_version': 1, 'cohort': {k: v for k, v in cohorts['taglish'].items() if k != 'metrics'},
              'metrics': cohorts['taglish']['metrics'], 'cohorts': cohorts, 'cue_associations': cues, 'cue_method': cue_method,
              'cue_associations_evidence_url': strict_cues,
              'sources': ['Frozen researcher-adjudicated supplementary workbook', 'TsekTxt pinned transformer checkpoints'],
              'error_groups': errors(taglish, ('Source type', 'Platform', 'Text origin', 'Issue category', 'Claim type')),
              'masking': []}
    if args.masking_json:
        report['masking'] = json.loads(args.masking_json.read_text(encoding='utf-8'))['masking']
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'defense_results.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    # This review file stays with private inputs. Do not stage it for publication.
    (args.out_dir / 'private_same_claim_candidates.json').write_text(json.dumps(candidate_pairs(taglish), indent=2), encoding='utf-8')
    save_figures(args.out_dir, report)
    print(json.dumps({'cohorts': {k: v['n'] for k, v in cohorts.items()}, 'cue_rows': len(cues), 'out_dir': str(args.out_dir)}))


if __name__ == '__main__':
    main()
