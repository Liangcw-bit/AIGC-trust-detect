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


def check(val, rows, experiment_ids):
    """Fit thresholds and stacking on four folds. Score the fifth once per rotation."""
    fold = folds(val)
    by_language = defaultdict(list)
    for i, s in val.items():
        by_language[s.language].append(i)
    pred = {name: {} for name in ["B0-global", "B0-lang", *experiment_ids]}
    for held in range(5):
        fit = [i for i in val if fold[val[i].group] != held]
        tau = best_threshold([val[i].label for i in fit], [rows[i]["s"] for i in fit])
        for ids in by_language.values():
            fit_ids = [i for i in ids if fold[val[i].group] != held]
            eval_ids = [i for i in ids if fold[val[i].group] == held]
            order = fit_ids + eval_ids
            n = len(fit_ids)
            y = [val[i].label for i in fit_ids]
            raw = [rows[i]["s"] for i in order]
            local_tau = best_threshold(y, raw[:n])
            for i in eval_ids:
                pred["B0-global"][i] = int(rows[i]["s"] > tau)
                pred["B0-lang"][i] = int(rows[i]["s"] > local_tau)
            for exp in experiment_ids:
                probs = [rows[i][f"p_s:{exp}"] for i in order]
                if all(p is None for p in probs):
                    for i in eval_ids:
                        pred[exp][i] = pred["B0-lang"][i]
                    continue
                clipped = np.clip(probs, 1e-7, 1 - 1e-7)
                x = np.column_stack((raw, [log(p / (1-p)) for p in clipped]))
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
                model.fit(x[:n], y)
                logits = model.decision_function(x).tolist()
                cut = best_threshold(y, logits[:n])
                for i, z in zip(eval_ids, logits[n:]):
                    pred[exp][i] = int(z > cut)
    return [dict(model=name, language=lang, macro_f1=stats["macro_f1"])
            for name, predictions in pred.items()
            for lang, stats in evaluate(val, predictions, .5).items()]
