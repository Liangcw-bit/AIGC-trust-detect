"""Check the P7 single-passage interface against the archived validation export."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import torch

from .bridge import Handoff
from .run import dump


def replay(directory, weights, texts, seed, out):
    model = Handoff(directory, weights, weights, seed)
    with gzip.open(directory / f"val-{seed}.csv.gz", "rt", encoding="utf8") as f:
        expected = {r["text_id"]: r for r in csv.DictReader(f)}
    count = delegated = drift = 0
    max_ce = max_prob = 0.
    with texts.open(encoding="utf8") as f:
        for record in map(json.loads, f):
            if record["split"] != "val":
                continue
            r = expected.pop(record["text_id"])
            lang = record["language"]
            result = model.one(lang, record["text"])
            count += 1
            if result is None:
                delegated += 1
                continue
            delta = abs(float(r["s"]) - (result["L_H"] - result["L_G"]))
            max_ce = max(max_ce, *(abs(result[k] - float(r[k])) for k in ("L_H", "L_G")))
            prob = r["p_s:" + result["exp_id"]]
            if bool(prob) != (result["p_s"] is not None):
                raise ValueError("Wrong student route")
            if prob:
                max_prob = max(max_prob, abs(result["p_s"] - float(prob)))
            if result["label"] != int(float(r["s"]) > model.thresholds[lang]):
                if delta > 2e-5:
                    raise ValueError("Unexpected threshold mismatch")
                drift += 1
    if expected or count != 3600 or max_ce > 2e-5 or max_prob > .001 or drift or delegated:
        raise ValueError(f"Single-passage replay failed: {count}, {max_ce}, {max_prob}")
    report = dict(seed=seed, rows=count, delegated=delegated, max_ce_error=max_ce,
                  max_probability_error=max_prob, threshold_flips=drift)
    print(report, flush=True)
    dump(out / f"replay-{seed}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("p5_results/cbow"))
    parser.add_argument("--weights", type=Path, default=Path("p5_results/cbow-models"))
    parser.add_argument("--texts", type=Path, default=Path(".local/p1/data/texts.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44))
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in ([args.seed] if args.seed else (42, 43, 44)):
        replay(args.directory, args.weights, args.texts, seed, args.out)
