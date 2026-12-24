"""Refit validation calibration after grouped evaluation and export numeric weights."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .baseline import character_features
from .detector import Detector, normalize
from .run import digest, dump, table
from .style_data import documents, evidence
from .style_train import fit, portable, load, partition, cut, read_controls
from .transfer import forest


def export_forest(ensemble):
    trees = []
    for est in ensemble.estimators_:
        t = est.tree_
        nodes = []
        for j in range(t.node_count):
            if t.children_left[j] < 0:
                votes = t.value[j, 0]
                nodes.append([float(votes[1]/votes.sum()/len(ensemble.estimators_))])
            else:
                nodes.append([int(t.feature[j]), float(t.threshold[j]),
                              int(t.children_left[j]), int(t.children_right[j])])
        trees.append(nodes)
    return dict(intercept=0., trees=trees)


def freeze(root, cache, base, out):
    samples, x, names = load(root, cache, relative=True)
    train, valid, _ = partition(samples)
    val = {i:s for i,s in samples.items() if s.split == "val"}
    y = np.array([s.label for s in samples.values()])
    texts = documents(root / "data/texts.jsonl", samples)
    docs = [normalize(texts[i]) for i in samples]
    vectorizer = character_features()
    train_matrix = vectorizer.fit_transform([docs[i] for i in train])
    svm = LinearSVC(C=1, class_weight="balanced", dual=True, random_state=42).fit(train_matrix, y[train])
    a = svm.decision_function(vectorizer.transform([docs[i] for i in valid]))
    reference, _ = read_controls(base, 42, val)
    np.testing.assert_allclose(a, reference, atol=1e-6, rtol=0)
    style = fit(x[train], y[train])
    z = style.decision_function(x[valid])
    extra = forest(x[train], y[train])
    unseen = extra.predict_proba(x[valid])[:, 1]
    columns = np.column_stack([a,z])
    scaler = StandardScaler().fit(columns)
    lr = LogisticRegression(C=1.).fit(scaler.transform(columns), y[valid])
    w = lr.coef_[0] / scaler.scale_
    bias = float(lr.intercept_[0] - w @ scaler.mean_)
    fused = columns @ w + bias
    # Interior threshold preserves the decisions across sparse/dense roundoff.
    from .verify import interior_cut
    cfg = dict(schema="p5-style-v2", exp_id="Style-2-seed42", features=names,
               languages=sorted({s.language for s in samples.values() if s.split=="train"}),
               style=portable(style), forest=export_forest(extra),
               fusion=dict(weight=w.tolist(), bias=bias))
    for name, scores in (("forest", unseen), ("A+style", fused)):
        cfg.setdefault("thresholds", {})[name] = interior_cut(scores.tolist(), cut(y[valid], scores))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "svm.npz").open("xb") as f:
        np.savez_compressed(f, idf=vectorizer[1].idf_, coef=svm.coef_[0], bias=svm.intercept_[0])
    with (out / "detector.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(cfg, separators=(",",":"), allow_nan=False).encode(), mtime=0))
    (out / "train_stats.csv").write_text(evidence(samples, x, names))
    rows = [dict(text_id=i, language=s.language, split="val", y_true=s.label,
                 p_s=float(1/(1+np.exp(-v))), score=float(v), fused_score=float(f),
                 exp_id=cfg["exp_id"], config_version=cfg["schema"]) for (i,s),v,f in zip(val.items(),z,fused)]
    (out / "val.csv.gz").write_bytes(gzip.compress(table(rows).encode(), mtime=0))
    manifest = dict(split_sha256=digest(root/"p1/reports/split.json"), n_train=len(train), n_val=len(valid),
                    outputs_sha256={p.name:digest(p) for p in sorted(out.iterdir())})
    dump(out / "manifest.json", manifest)
    # Replay both routes on the same val passages to verify numerical export only.
    # Cross-language performance is measured separately by transfer.py with refits.
    detector = Detector(out)
    for j, (i, s) in enumerate(val.items()):
        for language, expected in [(s.language, fused[j]), (None, unseen[j])]:
            result = detector.one(language, texts[i])
            if (abs(result["score"] - expected) > 1e-6 or
                    result["label"] != int(expected > cfg["thresholds"][result["route"]])):
                raise ValueError(f"Export drift for {i}: {result['score']} vs {expected}")
    manifest["replay_rows_per_route"] = len(val)
    dump(out / "manifest.json", manifest)
    print(f"Replayed {len(val)} validation texts through each route")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path(".local/p1"))
    p.add_argument("--base", type=Path, default=Path("p5_results"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        freeze(args.root, args.cache, args.base, args.out)
