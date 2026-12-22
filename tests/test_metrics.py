import math
import unittest
from itertools import product

from p5.data import Sample
from p5.metrics import best_threshold, evaluate, score


class MetricsTests(unittest.TestCase):
    def test_strict_threshold_and_macro_average(self):
        result = score([1, 0, 1, 0, 1], [0.4, 0.5, 0.6, 0.7, 0.8], 0.5)
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 2])
        self.assertAlmostEqual(result["macro_f1"], (1/2 + 2/3) / 2)
        self.assertEqual(score([1], [1.0], 0)["macro_f1"], 0.5)

    def test_threshold_sweep_against_exhaustive_search(self):
        # Include ties, one-class labels, both constant predictors and negative scores.
        values = [0.4, -1.0, 0.4, 0.0, -1.0, 1.0]
        candidates = [math.nextafter(-1.0, -math.inf), *sorted(set(values))]
        for ys in product([0, 1], repeat=len(values)):
            labels = list(ys)
            expected = max(candidates, key=lambda t: score(labels, values, t)["macro_f1"])
            self.assertEqual(best_threshold(labels, values), expected)
            self.assertEqual(best_threshold(labels[::-1], values[::-1]), expected)

    def test_invalid_input(self):
        for labels, values in [([], []), ([0], []), ([2], [0]), ([1], [math.nan]),
                               ([1], [math.inf])]:
            with self.assertRaises(ValueError):
                best_threshold(labels, values)
            with self.assertRaises(ValueError):
                score(labels, values, 0)
        with self.assertRaises(ValueError):
            score([1], [1.0], math.nan)

    def test_val_scope_and_language_breakdown(self):
        samples = {
            "a": Sample("a", "a", "Latin", 0, "val"),
            "b": Sample("b", "a", "Latin", 1, "val"),
            "c": Sample("c", "c", "Arabic", 0, "val"),
            "t": Sample("t", "t", "Arabic", 0, "train"),
        }
        values = {"b": 0.7, "c": 0.6, "a": 0.5}
        report = evaluate(samples, values, 0.5)
        self.assertEqual(report["Latin"]["macro_f1"], 1)
        self.assertEqual(report["Arabic"]["fp"], 1)
        self.assertEqual(report["overall"]["n"], 3)
        self.assertAlmostEqual(report["overall"]["macro_f1"], 2/3)
        for invalid in [{"b": 0.7}, {**values, "t": 0.8}, {**values, "x": 0.4}]:
            with self.assertRaises(ValueError):
                evaluate(samples, invalid, 0.5)
