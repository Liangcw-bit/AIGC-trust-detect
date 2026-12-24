"""Validation-only five-fold check for incremental value beyond language calibration."""

from collections import defaultdict
from math import log

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import best_threshold, evaluate


def folds(val):
    by_language = defaultdict(set)
    for s in val.values():
        if s.split != "val":
            raise ValueError("Fusion diagnostics require validation samples only")
        by_language[s.language].add(s.group)
    # Group IDs are hashes. Round-robin within language keeps the folds balanced.
    return {g: j % 5 for groups in by_language.values() for j, g in enumerate(sorted(groups))}


def _stack(columns, y):
    """Last rows belong to the held fold. Return margins against the fitted cutoff."""
    x = np.column_stack(columns)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
    model.fit(x[:len(y)], y)
    logits = model.decision_function(x).tolist()
    cut = best_threshold(y, logits[:len(y)])
    return [z - cut for z in logits[len(y):]]


def crossfit(val, rows, experiment_ids, control=None):
    """Fit on four folds per rotation. No held-fold labels enter its calibration."""
    if rows.keys() != val.keys() or (control is not None and control.keys() != val.keys()):
        raise ValueError("Scores must cover exactly the validation IDs")
    fold = folds(val)
    by_language = defaultdict(list)
    for i, s in val.items():
        by_language[s.language].append(i)
    margins = defaultdict(dict)
    sources = {"B0": {i: rows[i]["s"] for i in val}}
    if control is not None:
        sources["A"] = control
    for held in range(5):
        fit = [i for i in val if fold[val[i].group] != held]
        cuts = {k: best_threshold([val[i].label for i in fit], [v[i] for i in fit])
                for k, v in sources.items()}
        for ids in by_language.values():
            fit_ids = [i for i in ids if fold[val[i].group] != held]
            eval_ids = [i for i in ids if fold[val[i].group] == held]
            order = fit_ids + eval_ids
            n = len(fit_ids)
            y = [val[i].label for i in fit_ids]
            columns = {name: [source[i] for i in order] for name, source in sources.items()}
            for name, values in columns.items():
                local = best_threshold(y, values[:n])
                for i in eval_ids:
                    margins[name + "-global"][i] = sources[name][i] - cuts[name]
                    margins[name + "-lang"][i] = sources[name][i] - local
            base = {"": ("B0-lang", [columns["B0"]])}
            if control is not None:
                pair = [columns["A"], columns["B0"]]
                margins["A+B0"].update(zip(eval_ids, _stack(pair, y)))
                base["A+"] = ("A+B0", pair)
            for exp in experiment_ids:
                probs = [rows[i][f"p_s:{exp}"] for i in order]
                if any(p is None for p in probs):
                    if not all(p is None for p in probs):
                        raise ValueError("Partial student coverage for language")
                    for prefix, (fallback, _) in base.items():
                        margins[prefix + exp].update((i, margins[fallback][i]) for i in eval_ids)
                    continue
                logits = [log(p / (1-p)) for p in np.clip(probs, 1e-7, 1 - 1e-7)]
                for prefix, (_, inputs) in base.items():
                    margins[prefix + exp].update(zip(eval_ids, _stack([*inputs, logits], y)))
    return dict(margins)


def check(val, rows, experiment_ids):
    margins = crossfit(val, rows, experiment_ids)
    return [dict(model=name, language=lang, macro_f1=stats["macro_f1"])
            for name, values in margins.items()
            for lang, stats in evaluate(val, values, 0.).items()]
