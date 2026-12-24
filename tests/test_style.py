import math
import unittest
from pathlib import Path

import numpy as np

from p5.data import Sample
from p5.fusion_check import folds
from p5.style import features, StyleDetector
from p5.style_train import partition, cross_predictions


class StyleTests(unittest.TestCase):
    def test_document_only_and_script_invariance(self):
        a = features("ab ab, cab.\nabc")
        self.assertEqual(a, features("αβ αβ, γαβ.\nαβγ"))
        self.assertEqual(features("a\u0301b"), features("áb"))
        self.assertNotEqual(a, features("ab ab, cab. abc"))
        for text in ["?", "x", "𐐀。", "a\n\n a", "a" * 200]:
            self.assertTrue(all(math.isfinite(v) for v in features(text).values()))
        with self.assertRaises(ValueError):
            features("  ")

    def test_unseen_language_partition(self):
        rows = {str(i): Sample(str(i), str(i), lang, 0, part)
                for i, (lang, part) in enumerate([("a","train"), ("b","train"),
                                                   ("a","val"), ("b","val")])}
        self.assertEqual(partition(rows, "b"), ([0], [2], [3]))
        rows["other"] = Sample("other","other","a",0,"holdout")
        with self.assertRaises(ValueError):
            partition(rows, "b")

    def test_held_labels_do_not_change_predictions(self):
        val = {str(i): Sample(str(i), str(i//6), "X", int(i%6 != 0), "val") for i in range(60)}
        fold = folds(val)
        held = [j for j, s in enumerate(val.values()) if fold[s.group] == 0]
        changed = {i: Sample(i,s.group,"X",1-s.label if int(i) in held else s.label,"val")
                   for i,s in val.items()}
        x = np.random.default_rng(42).normal(size=(3,len(val)))
        first, second = cross_predictions(val,*x), cross_predictions(changed,*x)
        for k in first:
            np.testing.assert_array_equal(first[k][held],second[k][held])

    def test_portable(self):
        detector = StyleDetector(Path("p5_results/style1/model.json"))
        first = detector.one("text.\ntext.")
        detector.one("另一段。")
        self.assertEqual(first, detector.one("text.\ntext."))
        self.assertTrue(0 < first["p_s"] < 1)
        self.assertEqual(first["label"], int(first["score"] > detector.state["threshold"]))
