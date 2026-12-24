import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from p5.align import aligned_rows
from p5.bridge import CharacterScorer, Handoff
from p5.data import Sample
from p5.fusion_check import crossfit, folds
from p5.run import experiment_id
from p5.verify import interior_cut


class IntegrationTests(unittest.TestCase):
    def test_midpoint_preserves_ties_and_absorbs_roundoff(self):
        values = [-.4, -.1, -.1, -.09, .2]
        cut = interior_cut(values, -.1)
        self.assertAlmostEqual(cut, -.095)
        for v in values:
            for offset in [-1e-5, 0, 1e-5]:
                self.assertEqual(v > -.1, v + offset > cut)
        self.assertEqual(interior_cut(values, -.5), -.5)
        self.assertEqual(interior_cut(values, .2), .2)

    def test_alignment_preserves_original_id_and_detects_collapsed_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            path = root / "data/texts.jsonl"
            samples = {}
            lines = []
            for text in ("a  b", "a b"):
                uid = hashlib.sha256(text.encode()).hexdigest()
                samples[uid] = Sample(uid, uid, "Latin", 0, "train")
                lines.append(json.dumps(dict(text_id=uid, text=text, group_id=uid, language="Latin",
                                             split="train", y_true=0, record_ids=["a"])))
            path.write_text("\n".join(lines))
            rows = aligned_rows(root, samples, lambda s: " ".join(s.split()))
            first = next(rows)
            self.assertEqual(first["text"], "a b")
            self.assertEqual(first["text_id"], next(iter(samples)))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                next(rows)

    def test_crossfit_preserves_disabled_language_and_separates_held_labels(self):
        val, rows, control = {}, {}, {}
        for language in ("Latin", "Arabic"):
            for group in range(10):
                for j in range(6):
                    g = f"{language}-{group}"
                    key = f"{g}-{j}"
                    val[key] = Sample(key, g, language, int(j != 0), "val")
                    rows[key] = {"s": float(j), "p_s:K2": .1 * (j+1) if language == "Latin" else None}
                    control[key] = float(j) + (group % 2)
        before = crossfit(val, rows, ["K2"], control)
        held = [k for k, s in val.items() if folds(val)[s.group] == 0]
        changed = {k: replace(s, label=1-s.label) if k in held else s for k, s in val.items()}
        after = crossfit(changed, rows, ["K2"], control)
        for name in before:
            self.assertEqual(set(before[name]), set(val))
            self.assertTrue(all(before[name][k] == after[name][k] for k in held))
        for k, s in val.items():
            if s.language == "Arabic":
                self.assertEqual(before["K2"][k], before["B0-lang"][k])
                self.assertEqual(before["A+K2"][k], before["A+B0"][k])
        rows["Latin-1-0"]["p_s:K2"] = None
        with self.assertRaisesRegex(ValueError, "Partial"):
            crossfit(val, rows, ["K2"], control)

    def test_scoped_experiment_ids_and_stale_checkpoint(self):
        self.assertEqual(experiment_id({}, "K1", 42), "K1-seed42")
        self.assertEqual(experiment_id({"prefix": "V2-"}, "K1", 42), "V2-K1-seed42")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.pt"
            path.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                CharacterScorer(path, "old")

    def test_handoff_defers_unknown_and_high_oov(self):
        adapter = Handoff.__new__(Handoff)
        adapter.thresholds = {"Latin": .1}
        adapter.scorer = Mock(vocab={"a": 3}, version="p1")
        adapter.scorer.one.return_value = (1., .95)
        adapter.student = Mock()
        adapter.student.one.return_value = dict(p_s=.99, exp_id="K2", config_version="v")
        with patch.dict("sys.modules", {"cbow.data.prepare": Mock(normalize=str.strip)}):
            self.assertIsNone(adapter.one("unknown", "aa"))
            self.assertIsNone(adapter.one("Latin", "a" * 19 + "?"))
            self.assertIsNone(adapter.one("Latin", " "))
            adapter.scorer.one.assert_not_called()
            result = adapter.one("Latin", "a" * 20 + "?")
            self.assertEqual((result["route"], result["label"], result["p_s"]), ("B0-lang", 0, .99))
