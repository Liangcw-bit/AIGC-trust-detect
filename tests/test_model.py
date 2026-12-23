import json
import unittest

import torch

from p5.data import Sample, Target
from p5.model import Student, train


class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        # Only one complete Latin group has scores. Other IDs must never be read.
        self.rows = {str(i): Sample(str(i), "0", "Latin", int(i > 0), "train")
                     for i in reversed(range(6))}
        self.scores = {i: (3., 1.) if s.label else (1., 3.) for i, s in self.rows.items()}
        self.targets = {i: Target(0.85 if s.label else 0.05, 0.9) for i, s in self.rows.items()}

    def fit(self, **options):
        config = dict(seed=42, kd_weight=0., confidence="all", epochs=10)
        config.update(options)
        return train(self.rows, self.scores, self.targets, {"Latin"}, **config)

    def test_standardization_and_ranking_use_only_enabled_train_rows(self):
        expected = self.fit(rank_weight=0.5)
        self.assertAlmostEqual(expected.mean[2], (5 * 2 - 2) / 6)
        self.rows["val"] = Sample("val", "val", "Latin", 0, "val")
        self.rows["off"] = Sample("off", "off", "Arabic", 0, "train")
        self.rows = dict(reversed(self.rows.items()))
        self.assertEqual(expected, self.fit(rank_weight=0.5))
        self.assertNotEqual(expected, self.fit())
        self.rows.pop("0")
        with self.assertRaisesRegex(ValueError, "ranking"):
            self.fit(rank_weight=0.5)

    def test_kd_confidence_masks_only_teacher_loss(self):
        self.targets["1"] = Target(0.4, 0.6)
        configs = {c: self.fit(kd_weight=1., confidence=c) for c in ("high", "all", "downweight")}
        self.assertNotEqual(configs["all"], configs["downweight"])
        self.assertNotEqual(configs["high"], configs["downweight"])
        self.targets["1"] = Target(0.6, 0.6)
        self.assertEqual(configs["high"], self.fit(kd_weight=1., confidence="high"))
        self.assertNotEqual(configs["all"], self.fit(kd_weight=1.))
        self.targets.clear()
        self.assertNotEqual(configs["all"], self.fit())
        with self.assertRaisesRegex(ValueError, "teacher targets"):
            self.fit(kd_weight=1.)

    def test_json_inference(self):
        trained = self.fit(epochs=60)
        model = Student.from_dict(json.loads(json.dumps(trained.to_dict())))
        self.assertEqual(model, trained)
        self.assertGreater(model.predict("Latin", 3., 1.), 0.9)
        self.assertLess(model.predict("Latin", 1., 3.), 0.1)
        with self.assertRaisesRegex(ValueError, "B0"):
            model.predict("Arabic", 1., 3.)
        with self.assertRaises(ValueError):
            model.predict("Latin", 0., float("nan"))
        with self.assertRaises(ValueError):
            Student.from_dict({**model.to_dict(), "out": []})
