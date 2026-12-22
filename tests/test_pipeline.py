import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from p5.data import Sample, Target
from p5.fusion_check import folds
from p5.metrics import score
from p5.predict import Predictor
from p5.reference import encode, positions
from p5.run import run_seed, select


def fixture():
    rows = {}
    for split, lang, j in itertools.product(["train", "val"], ["Arabic", "Latin"], range(5)):
        group = f"{split}-{lang}-{j}"
        for index in range(6):
            key = f"{group}-{index}" if index else group
            rows[key] = Sample(key, group, lang, int(index > 0), split)
    return rows


class PipelineTests(unittest.TestCase):
    def test_windows_and_balanced_training_only_sampler(self):
        w = encode("a b", {"a": 2, "b": 3})
        self.assertEqual(w.tolist(), [[0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 2],
                                      [0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 3]])
        with self.assertRaises(ValueError):
            encode("???", {"a": 2})
        samples = fixture()
        rows = list(samples.values())
        for side, idx in enumerate(positions(samples, np.full(len(rows), 140), np.random.default_rng(42))):
            selected = [rows[i // 140] for i in idx]
            self.assertEqual(len(selected), 1280)
            self.assertTrue(all(s.split == "train" and s.label == side for s in selected))
            self.assertEqual(sum(s.language == "Latin" for s in selected), 640)

    def test_fallback_fixed_when_optimizing_student(self):
        ps = {"0": .2, "1": .4, "2": .4}
        raw = {str(i): i - 4 for i in range(6)}
        for ys in itertools.product([0, 1], repeat=6):
            val = {str(i): Sample(str(i), "g", "Latin" if i < 3 else "Arabic", y, "val")
                   for i, y in enumerate(ys)}
            tau, pred = select(val, raw, ps, 0)
            self.assertEqual(list(pred.values())[3:], [0, 0, 1])
            candidates = [math.nextafter(.2, 0), .2, .4]
            def value(t):
                labels = [int(p > t) for p in ps.values()] + [0, 0, 1]
                return score(ys, labels, .5)["macro_f1"]
            self.assertEqual(tau, max(candidates, key=value))

    def test_training_fusion_and_versioned_inference(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        samples = fixture()
        val = {i: s for i, s in samples.items() if s.split == "val"}
        self.assertEqual(sorted(folds(val).values()), sorted(list(range(5)) * 2))
        with self.assertRaises(ValueError):
            folds(samples)
        targets = {i: Target(.9 if s.label else .1, .9) for i, s in samples.items()
                   if s.language == "Latin" and s.split == "train"}
        scores = {i: (2. if s.label else .5, 1.) for i, s in samples.items()}
        cfg = dict(version="test", epochs=3, lr=.01,
                   experiments={"K2": dict(kd_weight=.5, confidence="all")})
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            metrics, cv = run_seed(samples, {"Latin"}, targets, scores, "twin42", cfg, 42, out)
            self.assertEqual(metrics["K2"]["Arabic"], metrics["B0"]["Arabic"])
            self.assertTrue(all(row["macro_f1"] == 1. for row in cv))
            path = out / "K2-seed42.json"
            with self.assertRaises(ValueError):
                Predictor(path, "other")
            predict = Predictor(path, "twin42")
            self.assertIsNotNone(predict.one("Latin", 2., 1.)["p_s"])
            fallback = predict.one("Arabic", 2., 1.)
            self.assertIsNone(fallback["p_s"])
            self.assertEqual(fallback["candidate_label"], fallback["label"])
            with self.assertRaises(ValueError):
                predict.one("Arabic", float("nan"), 1.)
