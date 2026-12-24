import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from p5.detector import Detector, predict
from p5.rhythm import rhythm
from p5.run import digest


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Detector()

    def test_relative_features(self):
        self.assertEqual(rhythm("aba abá, cba"), rhythm("αβα αβα, γβα"))
        for text in ["!", "x", "𐐀。", "a" * 200]:
            values = rhythm(text)
            self.assertEqual(len(values), 35)
            self.assertTrue(all(math.isfinite(v) for v in values.values()))

    def test_routing_and_independence(self):
        one = self.model.one
        known = one("Latin", "A.\nAb ab.")
        unknown = one("unseen", "A.\nAb ab.")
        self.assertEqual(known["route"], "A+style")
        self.assertEqual(unknown["route"], "forest")
        self.assertEqual(unknown, one(None, "A.\nAb ab."))
        self.assertEqual(known, one("Latin", "A.\nAb ab."))
        for result in [known, unknown]:
            self.assertTrue(0 <= result["p_s"] <= 1)
            threshold = self.model.state["thresholds"][result["route"]]
            self.assertEqual(result["label"], int(result["score"] > threshold))
        with self.assertRaises(ValueError):
            one("Latin", " \n ")

    def test_archive(self):
        records = [dict(id="z", language="Latin", text="Ab."),
                   dict(id="甲", language="other", text="甲乙。")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.zip"
            predict(records, self.model, path)
            with ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), ["prediction.json"])
                rows = json.loads(archive.read("prediction.json"))
            self.assertEqual(rows, [dict(id=r["id"], label=self.model.one(
                r["language"], r["text"])["label"]) for r in records])

    def test_integrity(self):
        for name in ("style1", "style2"):
            root = Path("p5_results") / name
            manifest = json.loads((root / "manifest.json").read_bytes())
            for file, expected in manifest["outputs_sha256"].items():
                self.assertEqual(digest(root / file), expected)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text(json.dumps(manifest))
            (folder / "detector.json.gz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                Detector(folder)
