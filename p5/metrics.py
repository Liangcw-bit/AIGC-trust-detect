"""Validation diagnostics for P2 review. Predict generated iff value > threshold."""

import math
from itertools import groupby
from operator import itemgetter

from .data import Sample


def _check(labels, values):
    if not labels or len(labels) != len(values):
        raise ValueError("expected nonempty, equally sized labels and scores")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("expected binary labels")
    if not all(map(math.isfinite, values)):
        raise ValueError("expected finite scores")


def _macro_f1(tn, fp, fn, tp):
    # Both classes count, with zero for an undefined class F1 (P6 binaryMetrics).
    errors = fp + fn
    return tn / max(1, 2 * tn + errors) + tp / max(1, 2 * tp + errors)


def score(labels: list[int], values: list[float], threshold: float) -> dict:
    _check(labels, values)
    if not math.isfinite(threshold):
        raise ValueError("expected finite threshold")
    matrix = [[0, 0], [0, 0]]
    for y, value in zip(labels, values):
        matrix[int(y)][value > threshold] += 1
    (tn, fp), (fn, tp) = matrix
    return dict(n=len(labels), threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                macro_f1=_macro_f1(tn, fp, fn, tp))


def best_threshold(labels: list[int], values: list[float], *, fixed=None) -> float:
    """Maximize overall macro-F1, keeping any B0 fallback decisions fixed."""
    _check(labels, values)
    rows = sorted(zip(values, labels))
    # Start with all predictions positive. Each tied block switches as a unit.
    tn, fp, fn, tp = (fixed[k] for k in ("tn", "fp", "fn", "tp")) if fixed else (0, 0, 0, 0)
    tp += sum(labels)
    fp += len(labels) - sum(labels)
    threshold = math.nextafter(rows[0][0], -math.inf)
    best = _macro_f1(tn, fp, fn, tp) if math.isfinite(threshold) else -1
    for value, block in groupby(rows, key=itemgetter(0)):
        for _, y in block:
            if y:
                tp -= 1
                fn += 1
            else:
                fp -= 1
                tn += 1
        candidate = _macro_f1(tn, fp, fn, tp)
        if candidate > best:
            best, threshold = candidate, value
    return threshold


def evaluate(samples: dict[str, Sample], values: dict[str, float], threshold: float) -> dict:
    """Apply the same fixed threshold overall and within each validation language."""
    val_ids = [key for key, row in samples.items() if row.split == "val"]
    if values.keys() != set(val_ids):
        raise ValueError("scores must cover exactly the validation IDs")
    slices = {}
    for key in val_ids:
        slices.setdefault(samples[key].language, []).append(key)
    return {
        name: score([samples[i].label for i in ids], [values[i] for i in ids], threshold)
        for name, ids in {"overall": val_ids, **slices}.items()
    }
