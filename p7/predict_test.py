"""P7 per-passage inference: B0 per-language thresholds on reference TwinCharLM scores.

No P3/P4 weights exist in the repo, so this script uses checkpoints retrained from the
P5 `p5.reference` code (`python -m p5.reference --root . --out <dir> --device cpu`).
The retrained model reproduces the committed P5 validation scores (max abs diff 1.7e-5).

Usage:
  python p7/predict_test.py --reference-dir <dir with twin-{42,43,44}.pt> \
      --test-json 2_test.json --out predictions/b0lang-ref-majority.zip
"""

import argparse
import os
import gzip
import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from p5.data import Sample
from p5.metrics import best_threshold
from p5.reference import ReferenceScorer

SEEDS = (42, 43, 44)


def language_thresholds(split_path: Path, val_dir: Path, seed: int) -> dict:
    split = json.loads(split_path.read_bytes())
    by_lang = defaultdict(list)
    with gzip.open(val_dir / f"val-{seed}.csv.gz", "rt", encoding="utf8") as f:
        rows = {r["text_id"]: r for r in csv.DictReader(f)}
    for r in split:
        if r["split"] == "val":
            sample = Sample(r["id"], r["group"], r["language"], r["label"], r["split"])
            by_lang[sample.language].append((sample.label, float(rows[sample.id]["s"])))
    return {lang: best_threshold([p[0] for p in pairs], [p[1] for p in pairs])
            for lang, pairs in by_lang.items()}


def predict_seed(test, reference_pt: Path, thresholds: dict) -> dict:
    scorer = ReferenceScorer(reference_pt)
    out = {}
    for record in test:
        language = record["language"]
        if language not in thresholds:      # unseen language (Sanskrit): constant 1
            out[record["id"]] = 1
            continue
        scores = scorer.one(record["text"])
        if scores is None:                   # no predictable character: constant 1 (P5 convention)
            out[record["id"]] = 1
        else:
            out[record["id"]] = int(scores[0] - scores[1] > thresholds[language])
    return out


def main():
    # 224-core box: default torch thread pool makes per-passage scoring ~10x slower.
    import torch
    torch.set_num_threads(int(os.environ.get("P7_TORCH_THREADS", "8")))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--test-json", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("p1/reports/split.json"))
    ap.add_argument("--val-dir", type=Path, default=Path("p5_results/reference"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    test = json.loads(args.test_json.read_bytes())
    preds = [predict_seed(test, args.reference_dir / f"twin-{s}.pt",
                          language_thresholds(args.split, args.val_dir, s)) for s in SEEDS]
    # Majority over the 3 seeds; ties (impossible with 3) fall to 1.
    rows = [{"id": r["id"], "label": int(sum(p[r["id"]] for p in preds) >= 2)} for r in test]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.out, "w", ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(rows, ensure_ascii=False))
    print(f"wrote {args.out} rows={len(rows)} positive={sum(r['label'] for r in rows)}")


if __name__ == "__main__":
    main()
