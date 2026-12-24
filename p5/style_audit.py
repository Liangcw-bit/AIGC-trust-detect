"""Paired group bootstrap and whitespace stress test for the frozen validation decisions."""
import argparse
import csv
import gzip
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import load_split
from .detector import Detector, normalize
from .fusion_check import folds, _stack
from .metrics import score
from .run import dump
from .style import tree_score
from .style_data import documents, extended
from .style_train import cross_predictions, read_controls


def bootstrap(val, y, predictions, repeats=2000):
    rng = np.random.default_rng(42)
    groups = defaultdict(lambda: defaultdict(list))
    for j, s in enumerate(val.values()):
        groups[s.language][s.group].append(j)
    draws = []
    for language in sorted(groups):
        idx = np.array(list(groups[language].values()))
        draws.append(idx[rng.integers(len(idx), size=(repeats, len(idx)))].reshape(repeats, -1))
    sample = np.column_stack(draws)
    estimates = {}
    for name, yp in predictions.items():
        tn = ((y == 0) & (yp == 0))[sample].sum(axis=1)
        tp = ((y == 1) & (yp == 1))[sample].sum(axis=1)
        errors = len(y) - tn - tp
        estimates[name] = tn / (2*tn + errors) + tp / (2*tp + errors)
    return {name: np.quantile(estimates["style2"] - estimates[name], [.025, .975]).tolist()
            for name in estimates if name != "style2"}


def audit(root, base, model):
    samples = load_split(root / "p1/reports/split.json")
    val = {i:s for i,s in samples.items() if s.split == "val"}
    docs = documents(root / "data/texts.jsonl", val)
    cfg = Detector(model).state
    with ProcessPoolExecutor(6) as pool:
        rows = pool.map(extended, (normalize(docs[i]) for i in val), chunksize=48)
        flat = np.array([tree_score(cfg["style"], [row[k] for k in cfg["features"]]) for row in rows])
    y = np.array([s.label for s in val.values()])
    a, b = read_controls(base, 42, val)
    predictions = {}
    for name, path in [("style1", base / "style1"), ("style2", model)]:
        with gzip.open(path / "val.csv.gz", "rt") as f:
            scores = {r["text_id"]: float(r["score"]) for r in csv.DictReader(f)}
        z = np.array([scores[i] for i in val])
        pred = cross_predictions(val, z, a, b)
        predictions[name] = pred["A+style"]
    predictions["A"] = pred["A-global"]
    # Keep P7's three reference score streams fixed. Cross-fit its thresholds too.
    votes = defaultdict(list)
    for seed in (42, 43, 44):
        with gzip.open(base / "reference" / f"val-{seed}.csv.gz", "rt") as f:
            ref = {r["text_id"]: float(r["s"]) for r in csv.DictReader(f)}
        if val.keys() != ref.keys():
            raise ValueError("P7 reference ID mismatch")
        paired = cross_predictions(val, z, a, np.array([ref[i] for i in val]))
        votes["reference_vote"].append(paired["B0-lang"])
        votes["reference_style2_vote"].append(paired["B0+style"])
    for key, runs in votes.items():
        predictions[key] = (np.sum(runs, axis=0) >= 2).astype(int)
    group = folds(val)
    fold = np.array([group[s.group] for s in val.values()])
    # Calibrate only on unmodified passages. A already collapses whitespace.
    stressed = np.zeros_like(y)
    for held in range(5):
        tr, ev = np.flatnonzero(fold != held), np.flatnonzero(fold == held)
        margin = _stack([a[np.r_[tr, ev]], np.r_[z[tr], flat[ev]]], y[tr].tolist())
        stressed[ev] = np.array(margin) > 0
    return dict(seed=42, paired_draws=2000, delta_style2_minus_control_95=bootstrap(val, y, predictions),
                scores={k: score(y.tolist(), p.tolist(), .5)
                        for k, p in dict(predictions, style2_flat=stressed).items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/p1"))
    parser.add_argument("--base", type=Path, default=Path("p5_results"))
    parser.add_argument("--model", type=Path, default=Path("p5_results/style2"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        dump(args.out, audit(args.root, args.base, args.model))
