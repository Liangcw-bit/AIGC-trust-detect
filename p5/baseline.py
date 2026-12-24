"""P2 A control refitted on the P1 partition, without loading foreign joblib files."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .run import digest, dump


def character_features():
    return make_pipeline(
        HashingVectorizer(analyzer="char", ngram_range=(2, 3), lowercase=False,
                          alternate_sign=False, n_features=2**19, dtype=np.float32),
        TfidfTransformer(sublinear_tf=True))


def fit(data, out):
    audit = json.loads((data / "alignment.json").read_bytes())
    with (data / "train.jsonl").open() as f:
        train = list(map(json.loads, f))
    with (data / "val.jsonl").open() as f:
        val = list(map(json.loads, f))
    if ({r["group_id"] for r in train} & {r["group_id"] for r in val}
            or len(train) != 16800 or len(val) != 3600):
        raise ValueError("Partition mismatch")
    out.mkdir(parents=True, exist_ok=False)
    features = character_features()
    x = features.fit_transform([r["text"] for r in train])
    y = [r["label"] for r in train]
    valid = features.transform([r["text"] for r in val])
    for seed in (42, 43, 44):
        svm = LinearSVC(C=1, class_weight="balanced", dual=True, random_state=seed).fit(x, y)
        path = out / f"A-{seed}.joblib"
        joblib.dump(make_pipeline(features, svm), path)
        scores = {r["text_id"]: float(v) for r, v in zip(val, svm.decision_function(valid))}
        dump(out / f"A-{seed}.json", dict(exp_id=f"P5-P1-A-seed{seed}", owner="P5",
             model="P2-A", config="P2 b38d70a A refit on P1", split_seed="p6-split-v1-2026",
             split_sha256=audit["split_sha256"], source_sha256=audit["source_sha256"],
             checkpoint_sha256=digest(path), scores=scores))
        print(seed, "A scores:", len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local/team/p34/data/processed"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args.data, args.out)
