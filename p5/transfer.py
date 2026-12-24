"""Matched ablation of layout and relative recurrence on disjoint language folds."""
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .metrics import score
from .run import table
from .style_train import fit, cut, partition, load, known_report


def forest(x, y):
    return ExtraTreesClassifier(n_estimators=80, min_samples_leaf=12, class_weight="balanced",
                                n_jobs=4, random_state=42).fit(x, y)


def compare(samples, x, names, inner=False):
    """Inner screen uses 1/5 of the train groups per language for diagnostics only."""
    y = np.array([s.label for s in samples.values()])
    languages = sorted({s.language for s in samples.values()})
    if inner:
        from dataclasses import replace
        groups = set()
        for lang in languages:
            eligible = {s.group for s in samples.values() if s.split == "train" and s.language == lang}
            groups.update(sorted(eligible)[:len(eligible)//5])
        indices = [j for j,s in enumerate(samples.values()) if s.split == "train"]
        samples = {i: replace(s, split="val") if s.group in groups else s
                   for i,s in samples.items() if s.split == "train"}
        y, x = y[indices], x[indices]
    boundary = names.index("near1")
    candidates = {"layout": x[:, :boundary], "relative": x[:, boundary:],
                  "combined": x, "forest": x}
    report = []
    for lang in languages:
        tr, cal, ev = partition(samples, lang)
        for name, matrix in candidates.items():
            if name == "forest":
                model = forest(matrix[tr], y[tr])
                z = model.predict_proba(matrix[cal+ev])[:, 1]
            else:
                model = fit(matrix[tr], y[tr])
                z = model.decision_function(matrix[cal+ev])
            tau = cut(y[cal], z[:len(cal)])
            held = z[len(cal):]
            stats = score(y[ev].tolist(), held.tolist(), tau)
            report.append(dict(language=lang, model=name, train=len(tr), calibration=len(cal),
                               **stats, auc=float(roc_auc_score(y[ev], held))))
    return report


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path(".local/p1"))
    p.add_argument("--base", type=Path, default=Path("p5_results"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        samples, x, names = load(args.root, args.cache, relative=True)
        args.out.mkdir(parents=True, exist_ok=False)
        for inner, filename in [(True, "train_screen"), (False, "lolo")]:
            report = compare(samples, x, names, inner)
            (args.out / (filename + ".csv")).write_text(table(report))
            print(filename, table(report), flush=True)
        train, valid, _ = partition(samples)
        val = {i:s for i,s in samples.items() if s.split == "val"}
        y = np.array([s.label for s in samples.values()])
        model = fit(x[train], y[train])
        known = known_report(args.base, val, model.decision_function(x[valid]))
        (args.out / "known.csv").write_text(table(known))
        print(table([r for r in known if r["language"] == "overall"]))
