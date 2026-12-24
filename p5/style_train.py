"""Fit a character-identity-free student and test it against frozen P5 controls."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .data import load_split
from .fusion_check import folds, _stack
from .metrics import best_threshold, score
from .run import digest, dump, table
from .style import tree_score
from .style_data import evidence


def load(root, cache, relative=False):
    path = root / "p1/reports/split.json"
    samples = load_split(path)
    with np.load(cache, allow_pickle=False) as c:
        if (c["split"].item() != digest(path) or c["ids"].tolist() != list(samples)
                or c["extractor"].item() != digest(Path(__file__).with_name("style.py"))):
            raise ValueError("Feature cache does not match split or extractor")
        expected = digest(Path(__file__).with_name("rhythm.py")) if relative else ""
        if str(c.get("relative", "")) != expected:
            raise ValueError("Wrong relative feature version")
        x, names = c["x"], c["names"].tolist()
    if x.shape != (len(samples), len(names)) or not np.isfinite(x).all():
        raise ValueError("Bad feature matrix")
    return samples, x, names


def portable(model):
    # sklearn 1.7.2 numerical binary trees. Verify against decision_function before export.
    trees = []
    for (predictor,) in model._predictors:
        nodes = []
        for r in predictor.nodes:
            if r["is_leaf"]:
                nodes.append([float(r["value"])])
            else:
                nodes.append([int(r["feature_idx"]), float(r["num_threshold"]),
                              int(r["left"]), int(r["right"])])
        trees.append(nodes)
    return dict(intercept=float(model._baseline_prediction.item()), trees=trees)


def fit(x, y):
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, learning_rate=.1,
            l2_regularization=1, early_stopping=False, random_state=42).fit(x, y)


def partition(samples, held=None):
    train, calibrate, evaluate = [], [], []
    for j, s in enumerate(samples.values()):
        if s.split == "train":
            if s.language != held:
                train.append(j)
        elif s.split == "val":
            (evaluate if s.language == held else calibrate).append(j)
        else:
            raise ValueError("Only development rows are allowed")
    return train, calibrate, evaluate


def cut(y, values):
    return best_threshold(y.tolist(), values.tolist())


def lolo(samples, x, y):
    """The left-out language never enters training, feature fitting or calibration."""
    report = []
    for lang in sorted({s.language for s in samples.values()}):
        tr, cal, ev = partition(samples, lang)
        model = fit(x[tr], y[tr])
        threshold = cut(y[cal], model.decision_function(x[cal]))
        z = model.decision_function(x[ev])
        for name, scores, tau in (("all_ai", np.ones(len(ev)), 0.), ("style", z, threshold)):
            stats = score(y[ev].tolist(), scores.tolist(), tau)
            report.append(dict(language=lang, model=name, train=len(tr), calibration=len(cal),
                               **stats, auc=float(roc_auc_score(y[ev], scores))))
    return report


def read_controls(base, seed, val):
    with gzip.open(base / "cbow-review" / f"A-{seed}.json.gz", "rt") as f:
        a = json.load(f)["scores"]
    with gzip.open(base / "cbow" / f"val-{seed}.csv.gz", "rt") as f:
        rows = {r["text_id"]: r for r in csv.DictReader(f)}
    if val.keys() != a.keys() or val.keys() != rows.keys():
        raise ValueError("Control validation ID mismatch")
    for i, s in val.items():
        if rows[i]["split"] != "val" or int(rows[i]["y_true"]) != s.label or rows[i]["language"] != s.language:
            raise ValueError("Control metadata mismatch")
    return np.array([a[i] for i in val]), np.array([float(rows[i]["s"]) for i in val])


def cross_predictions(val, style, a, b):
    """Match P5's group folds and compare global and per-language calibration."""
    group = folds(val)
    fold = np.array([group[s.group] for s in val.values()])
    lang = np.array([s.language for s in val.values()])
    labels = np.array([s.label for s in val.values()])
    pred = {}
    for held in range(5):
        for language in [None, *sorted(set(lang))]:
            mask = np.ones(len(val), dtype=bool) if language is None else lang == language
            tr = np.flatnonzero(mask & (fold != held))
            ev = np.flatnonzero(mask & (fold == held))
            order = np.r_[tr, ev]
            if language is None:
                cases = {"A-global": [a], "style": [style], "A+style": [a, style]}
            else:
                cases = {"B0-lang": [b], "B0+style": [b, style]}
            for name, cols in cases.items():
                if len(cols) == 1:
                    z = cols[0][ev] - cut(labels[tr], cols[0][tr])
                else:
                    z = np.array(_stack([col[order] for col in cols], labels[tr].tolist()))
                pred.setdefault(name, np.full(len(val), -1, dtype=int))[ev] = (z > 0)
    if any((v < 0).any() for v in pred.values()):
        raise ValueError("Missing out-of-fold labels")
    return pred


def known_report(base, val, z):
    report = []
    y = np.array([s.label for s in val.values()])
    languages = np.array([s.language for s in val.values()])
    for seed in (42, 43, 44):
        a, b = read_controls(base, seed, val)
        predicted = cross_predictions(val, z, a, b)
        for name, yp in predicted.items():
            ref = predicted["A-global" if name.startswith("A") else "B0-lang"]
            for lang in ["overall", *sorted(set(languages))]:
                mask = np.ones(len(y), bool) if lang == "overall" else languages == lang
                stats = score(y[mask].tolist(), yp[mask].tolist(), .5)
                stats.pop("threshold")
                report.append(dict(seed=seed, language=lang, model=name, **stats,
                                   fixed=int((mask & (yp == y) & (ref != y)).sum()),
                                   broken=int((mask & (yp != y) & (ref == y)).sum())))
    return report


def run(root, cache, base, out):
    samples, x, names = load(root, cache)
    y = np.array([s.label for s in samples.values()])
    train, valid, _ = partition(samples)
    val = {i: s for i, s in samples.items() if s.split == "val"}
    model = fit(x[train], y[train])
    z = model.decision_function(x[valid])
    state = dict(schema="p5-style-v1", exp_id="Style-1", features=names,
                 threshold=cut(y[valid], z), **portable(model))
    replay = [tree_score(state, row) for row in x[valid]]
    np.testing.assert_allclose(replay, z, atol=1e-12, rtol=0)
    known = known_report(base, val, z)
    transfer = lolo(samples, x, y)
    out.mkdir(parents=True, exist_ok=False)
    (out / "model.json").write_text(json.dumps(state, allow_nan=False, separators=(",", ":"))+"\n")
    (out / "train_stats.csv").write_text(evidence(samples, x, names))
    (out / "known.csv").write_text(table(known))
    (out / "lolo.csv").write_text(table(transfer))
    rows = [dict(text_id=i, language=s.language, split="val", y_true=s.label,
                 p_s=float(1/(1+np.exp(-v))), score=float(v),
                 exp_id=state["exp_id"], config_version=state["schema"]) for (i,s), v in zip(val.items(), z)]
    (out / "val.csv.gz").write_bytes(gzip.compress(table(rows).encode(), mtime=0))
    dump(out / "manifest.json", dict(split_sha256=digest(root/"p1/reports/split.json"),
         extractor_sha256=digest(Path(__file__).with_name("style.py")), n_train=len(train),
         n_val=len(valid), outputs_sha256={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(table([r for r in known if r["language"] == "overall"]))
    print(table(transfer))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(".local/p1"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path("p5_results"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        run(args.root, args.cache, args.base, args.out)
