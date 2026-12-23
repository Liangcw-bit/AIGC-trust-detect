import argparse
import hashlib
import json
import math
import random
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import joblib
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SPLIT = OUT / 'split.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def prepare(source, split_path):
    groups = defaultdict(list)
    for row in json.loads(source.read_bytes()):
        groups[row['language'], normalize(row['HWT'])].append(row)
    rng = random.Random(42)
    samples, texts = [], {}
    for language in sorted({key[0] for key in groups}):
        originals = sorted(text for lang, text in groups if lang == language)
        if len(originals) != 1000:
            raise ValueError('Unexpected group count; request P1 review')
        rng.shuffle(originals)
        for index, original in enumerate(originals):
            rows = groups[language, original]
            if len(rows) != 5:
                raise ValueError('Expected five generations per original')
            group = 'H:' + min(row['id'] for row in rows)
            split = 'train' if index < 700 else 'val' if index < 850 else 'holdout'
            items = [(group, original)] + [('G:' + row['id'], normalize(row['LGT'])) for row in rows]
            for uid, text in items:
                if not text or uid in texts:
                    raise ValueError('Empty text or duplicate ID')
                texts[uid] = text
                samples.append(dict(id=uid, group=group, language=language, label=int(uid != group), split=split))
    if len(set(texts.values())) != len(texts) or len(texts) != 24000:
        raise ValueError('Duplicate or missing text; request P1 review')
    if split_path != SPLIT:
        supplied = json.loads(split_path.read_bytes())
        assigned = {row['id']: row for row in supplied}
        if len(supplied) != len(samples) or set(assigned) != set(texts):
            raise ValueError('Expected the same unique document IDs')
        partitions = {}
        for row in samples:
            incoming = assigned[row['id']]
            if any(incoming[key] != row[key] for key in ('label', 'language')):
                raise ValueError('Invalid label or language')
            for key in [('source', row['group']), ('provided', incoming['group'])]:
                if partitions.setdefault(key, incoming['split']) != incoming['split']:
                    raise ValueError('Group crosses partitions')
        if {row['split'] for row in supplied} != {'train', 'val', 'holdout'}:
            raise ValueError('Invalid partitions')
        return supplied, texts
    if SPLIT.exists():
        if json.loads(SPLIT.read_bytes()) != samples:
            raise ValueError('Frozen P2 split differs')
    else:
        save(SPLIT, samples)
    return samples, texts


def unigram(train, labels):
    counts = [Counter(), Counter()]
    for text, label in zip(train, labels):
        counts[label].update(text)
    vocab = set(counts[0]) | set(counts[1])
    offset = math.log((sum(counts[0].values()) + len(vocab) + 1) /
                      (sum(counts[1].values()) + len(vocab) + 1))
    ratio = {char: math.log((counts[1][char]+1)/(counts[0][char]+1)) for char in vocab}
    return offset, ratio


def unigram_score(params, text):
    offset, ratio = params
    return offset + sum(ratio.get(char, 0.) for char in text) / len(text)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=Path, default=SPLIT)
    args = parser.parse_args()
    source = ROOT.parent / '2_train.json'
    prefix = '' if args.split == SPLIT else digest(args.split)[:10] + '-'
    output = OUT / prefix
    output.mkdir(parents=True, exist_ok=True)
    samples, texts = prepare(source, args.split)
    train = [row for row in samples if row['split'] == 'train']
    valid = [row for row in samples if row['split'] == 'val']
    documents = [texts[row['id']] for row in train]
    labels = [row['label'] for row in train]
    metadata = dict(source_sha256=digest(source), split_sha256=digest(args.split), sklearn=sklearn.__version__,
                    numpy=np.__version__, split_seed=42, normalization='NFC + split/join whitespace')

    def record(name, config, predict, elapsed):
        start = time.perf_counter()
        scores = {row['id']: float(predict(texts[row['id']])) for row in valid}
        duration = time.perf_counter() - start
        save(output / (name + '.json'), dict(**metadata, exp_id=prefix+name, model=name.split('-')[0], owner='P2', config=config,
             train_seconds=elapsed, ms_per_doc=1000*duration/len(valid), scores=scores))
        print(name, len(scores), flush=True)

    start = time.perf_counter()
    params = unigram(documents, labels)
    elapsed = time.perf_counter()-start
    joblib.dump(params, output / 'B-unigram.joblib')

    def predict(text):
        return unigram_score(params, text)

    record('B-unigram', 'char unigram; add-one; shared vocab + UNK; mean log G/H', predict, elapsed)
    start = time.perf_counter()
    vectorizer = HashingVectorizer(analyzer='char', ngram_range=(2, 3), lowercase=False,
                                   alternate_sign=False, n_features=2**19, dtype=np.float32)
    tfidf = TfidfTransformer(sublinear_tf=True)
    features = tfidf.fit_transform(vectorizer.transform(documents))
    preparation = time.perf_counter()-start
    for seed in (42, 43, 44):
        start = time.perf_counter()
        model = LinearSVC(C=1, class_weight='balanced', dual=True, random_state=seed).fit(features, labels)
        elapsed = preparation + time.perf_counter()-start
        joblib.dump((vectorizer, tfidf, model), output / f'A-seed{seed}.joblib')
        record(f'A-seed{seed}', f'char 2-3; hash 2^19; sublinear TF-IDF; balanced LinearSVC C=1; seed={seed}',
               lambda text: model.decision_function(tfidf.transform(vectorizer.transform([text])))[0], elapsed)


if __name__ == '__main__':
    run()
