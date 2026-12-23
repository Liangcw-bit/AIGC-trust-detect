import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from baselines import ROOT, OUT, SPLIT, digest, save


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return result


def threshold(labels, scores):
    order = np.argsort(scores)
    sorted_scores = scores[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(scores)]
    missed = np.r_[0, labels[order].cumsum()][cuts]
    correct_h = cuts - missed
    correct_g = labels.sum() - missed
    errors = len(labels) - correct_h - correct_g
    macro = correct_h/(2*correct_h+errors) + correct_g/(2*correct_g+errors)
    candidates = np.r_[np.nextafter(sorted_scores[0], -np.inf), sorted_scores[cuts[1:]-1]]
    candidates[cuts == np.searchsorted(sorted_scores, 0, side='right')] = 0
    best = np.flatnonzero(macro == macro.max())
    return float(candidates[best[np.argmin(abs(candidates[best]))]])


def metrics(labels, scores, languages, cutoff):
    result = {}
    for language in ['overall', *sorted(set(languages))]:
        mask = languages == language if language != 'overall' else np.ones(len(labels), dtype=bool)
        actual, predicted = labels[mask], scores[mask] > cutoff
        values = f1_score(actual, predicted, labels=[0, 1], average=None, zero_division=0)
        result[language] = dict(macro=float(values.mean()), HWT=float(values[0]), LGT=float(values[1]),
                                matrix=confusion_matrix(actual, predicted, labels=[0, 1]).tolist())
    return result


def evaluate(path, split, frozen=None):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if data['split_sha256'] != digest(split) or data['source_sha256'] != digest(ROOT.parent/'2_train.json'):
        raise ValueError('Split or source checksum mismatch')
    partition = 'val' if frozen is None else 'holdout'
    rows = [row for row in json.loads(split.read_bytes()) if row['split'] == partition]
    ids = [row['id'] for row in rows]
    mapping = data.pop('scores')
    if not ids or len(set(ids)) != len(ids) or set(mapping) != set(ids):
        raise ValueError('Scores must cover exactly the requested partition')
    scores = np.array([mapping[uid] for uid in ids], dtype=float)
    labels = np.array([row['label'] for row in rows])
    languages = np.array([row['language'] for row in rows])
    if scores.ndim != 1 or not np.isfinite(scores).all() or set(labels) != {0, 1}:
        raise ValueError('Expected finite scalar scores and both binary classes')
    if frozen is None:
        cutoff = threshold(labels, scores)
    else:
        for key in ('exp_id', 'config', 'split_sha256', 'source_sha256'):
            if data[key] != frozen[key]:
                raise ValueError('Frozen experiment mismatch: ' + key)
        cutoff = frozen['threshold']
    checksum = hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
    return dict(data, partition=partition, threshold=cutoff, scores_sha256=checksum,
                zero=metrics(labels, scores, languages, 0), tuned=metrics(labels, scores, languages, cutoff))


def register(results):
    registry = ROOT / 'experiments.csv'
    fields = 'exp_id owner date split_seed model config val_macro_f1_overall val_macro_f1_per_lang holdout_macro_f1 decision notes'.split()
    records = {}
    if registry.exists():
        with registry.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise ValueError('Registry schema differs')
            records = {row['exp_id']: row for row in reader}
    for item in results:
        name = item['exp_id']
        values = item['tuned']
        per_lang = {lang: row['macro'] for lang, row in values.items() if lang != 'overall'}
        notes = 'val only; threshold={threshold}; split={split_sha256}; scores={scores_sha256}'.format(**item)
        entry = dict(zip(fields, [name, item['owner'], date.today().isoformat(), item['split_seed'],
                      item.get('model', name.split('-')[0]), item['config'], values['overall']['macro'],
                      json.dumps(per_lang), '', 'validation', notes]))
        if name in records:
            if notes != records[name]['notes'] or records[name]['config'] != entry['config']:
                raise ValueError('Use a new experiment ID: ' + name)
        else:
            records[name] = entry
    with registry.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('files', type=Path, nargs='*')
    parser.add_argument('--split', type=Path, default=SPLIT)
    parser.add_argument('--output', type=Path, default=OUT/'validation.json')
    parser.add_argument('--frozen', type=Path)
    args = parser.parse_args()
    files = args.files or [OUT/(name+'.json') for name in ('A-seed42','A-seed43','A-seed44','B-unigram')]
    if args.frozen:
        if not args.files or args.output.exists():
            parser.error('Provide holdout scores and a new --output path')
        frozen = {item['exp_id']: item for item in json.loads(args.frozen.read_bytes()) if item['partition']=='val'}
        results = [evaluate(path, args.split, frozen[json.loads(path.read_bytes())['exp_id']]) for path in files]
    else:
        if args.files and args.output == OUT/'validation.json':
            parser.error('Use a separate --output for additional experiments')
        results = [evaluate(path, args.split) for path in files]
        register(results)
    save(args.output, results)
    with args.output.with_suffix('.metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('exp_id partition mode threshold language macro_f1 f1_hwt f1_lgt TN FP FN TP train_s ms_per_doc'.split())
        for item in results:
            for mode in ('zero', 'tuned'):
                cutoff = 0 if mode == 'zero' else item['threshold']
                for language, values in item[mode].items():
                    writer.writerow([item['exp_id'], item['partition'], mode, cutoff, language,
                                     values['macro'], values['HWT'], values['LGT'], *sum(values['matrix'], []),
                                     item.get('train_seconds'), item.get('ms_per_doc')])
    for item in results:
        print(item['exp_id'], item['threshold'], item['zero']['overall']['macro'], item['tuned']['overall'])


if __name__ == '__main__':
    main()
