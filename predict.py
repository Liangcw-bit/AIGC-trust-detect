import json
import math
from zipfile import ZipFile, ZIP_DEFLATED

import joblib

from baselines import ROOT, OUT, SPLIT, digest, normalize, save, unigram_score


def detector():
    results = json.loads((OUT / 'validation.json').read_bytes())
    expected = ['A-seed42', 'A-seed43', 'A-seed44', 'B-unigram']
    if [item['exp_id'] for item in results] != expected:
        raise ValueError('Expected the four P2 baseline validation results')
    winner = max(results, key=lambda item: item['tuned']['overall']['macro'])
    if (winner['partition'] != 'val' or winner['split_sha256'] != digest(SPLIT)
            or winner['source_sha256'] != digest(ROOT.parent / '2_train.json')):
        raise ValueError('Validation provenance mismatch')
    name = winner['exp_id']
    cutoff = winner['threshold']
    model_path = OUT / (name + '.joblib')
    model = joblib.load(model_path)

    def score(text):
        text = normalize(text)
        if not text:
            raise ValueError('Empty text')
        if name == 'B-unigram':
            return unigram_score(model, text)
        vectorizer, tfidf, classifier = model
        return float(classifier.decision_function(tfidf.transform(vectorizer.transform([text])))[0])

    def predict_one(text):
        value = score(text)
        if not math.isfinite(value):
            raise ValueError('Non-finite score')
        return int(value > cutoff)

    frozen = dict(exp_id=name, threshold=cutoff, model_sha256=digest(model_path),
                  source_sha256=winner['source_sha256'], split_sha256=winner['split_sha256'],
                  validation_sha256=digest(OUT / 'validation.json'))
    save(OUT / 'frozen.json', frozen)
    return predict_one


def main():
    predict_one = detector()
    source = ROOT.parent / '2_test.json'
    records = json.loads(source.read_bytes())
    predictions = []
    seen = set()
    for row in records:
        uid = row['id']
        if not isinstance(uid, str) or not uid or uid in seen:
            raise ValueError('Missing or duplicate test ID')
        seen.add(uid)
        predictions.append(dict(id=uid, label=predict_one(row['text'])))
    if not predictions:
        raise ValueError('No predictions')
    target = ROOT / 'prediction.json'
    save(target, predictions)
    archive = ROOT / 'prediction.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as package:
        package.write(target, target.name)
    with ZipFile(archive) as package:
        if package.namelist() != [target.name] or package.read(target.name) != target.read_bytes():
            raise ValueError('Incorrect archive')
    save(OUT / 'manifest.json', dict(records=len(predictions), test_sha256=digest(source),
         prediction_sha256=digest(target), archive_sha256=digest(archive), frozen_sha256=digest(OUT/'frozen.json')))
    print(archive, len(predictions))


if __name__ == '__main__':
    main()
