"""Build features only from P1 development texts. Record train-only evidence for review."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import load_split
from .run import digest, table
from .style import features
from .rhythm import rhythm


def documents(path, samples):
    texts = {}
    with path.open(encoding="utf8") as f:
        for row in map(json.loads, f):
            i = row["text_id"]
            if i not in samples:
                continue
            s = samples[i]
            if (i in texts or hashlib.sha256(row["text"].encode()).hexdigest() != i or
                    (s.group, s.split, s.language, s.label) !=
                    (row["group_id"], row["split"], row["language"], row["y_true"])):
                raise ValueError("P1 text mismatch")
            texts[i] = row["text"]
    if texts.keys() != samples.keys():
        raise ValueError("Missing development rows")
    return texts


def extended(text):
    return {**features(text), **rhythm(text)}


def build(root, out, workers, relative=False):
    split = root / "p1/reports/split.json"
    samples = load_split(split)
    texts = documents(root / "data/texts.jsonl", samples)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(extended if relative else features, (texts[i] for i in samples), chunksize=64))
    names = list(rows[0])
    x = np.array([[row[k] for k in names] for row in rows])
    with out.open("xb") as f:
        np.savez_compressed(f, x=x, names=names, ids=list(samples), split=digest(split),
                            extractor=digest(Path(__file__).with_name("style.py")),
                            relative=digest(Path(__file__).with_name("rhythm.py")) if relative else "")


def evidence(samples, x, names):
    stats = []
    for language in sorted({s.language for s in samples.values()}):
        for label in (0, 1):
            selected = [i for i, s in enumerate(samples.values())
                        if s.split == "train" and s.language == language and s.label == label]
            subset = x[selected]
            for j, name in enumerate(names):
                values = subset[:, j]
                stats.append(dict(language=language, label=label, feature=name, n=len(values),
                                  nonzero=np.count_nonzero(values), mean=values.mean(), sd=values.std()))
    return table(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".local/p1"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--relative", action="store_true")
    args = p.parse_args()
    build(args.root, args.out, args.workers, args.relative)
