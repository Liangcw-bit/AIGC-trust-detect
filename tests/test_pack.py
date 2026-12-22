import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from p5.pack import pack


class PackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "validation.zip"
        self.ids = ["001", "古"]
        self.rows = [{"id": "001", "label": 1}, {"id": "古", "label": 0}]

    def test_utf8_single_root_file(self):
        pack(iter(self.rows), iter(self.ids), self.path)
        with ZipFile(self.path) as archive:
            self.assertEqual(archive.namelist(), ["prediction.json"])
            payload = archive.read("prediction.json").decode("utf-8")
            self.assertIn("古", payload)
            self.assertEqual(json.loads(payload), self.rows)

    def test_require_exact_order_and_coverage(self):
        for rows, ids in [([], []), (self.rows[::-1], self.ids), (self.rows[:1], self.ids),
                          (self.rows, self.ids[:1]), (self.rows[:1] * 2, self.ids),
                          (self.rows[:1] * 2, self.ids[:1] * 2)]:
            with self.subTest(rows=rows, ids=ids), self.assertRaises(ValueError):
                pack(rows, ids, self.path)
            self.assertFalse(self.path.exists())

    def test_reject_bad_records(self):
        first = self.rows[0]
        invalid = [dict(first, label=x) for x in [True, 0.0, -1, 2, "1", None]]
        invalid += [dict(first, score=0.9), dict(first, id=1), {"id": "001"}, None]
        for bad in invalid:
            with self.subTest(row=bad), self.assertRaises(ValueError):
                pack([bad], self.ids[:1], self.path)
            self.assertFalse(self.path.exists())
