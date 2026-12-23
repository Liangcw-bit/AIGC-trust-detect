import csv
import json
import tempfile
import unittest
from pathlib import Path

from p5.data import Target, load_scores, load_split, load_teacher


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class StudentDataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "split.json"
        self.rows = []
        for part in ("train", "val", "holdout"):
            for lang in ("Latin", "Arabic"):
                group = f"{part}-{lang}"
                for i in range(6):
                    self.rows.append(dict(id=f"{group}-{i}" if i else group, group=group,
                                          label=int(i > 0), language=lang, split=part))
        self.manifest.write_text(json.dumps(self.rows))
        self.samples = load_split(self.manifest)

    def test_split_checks_groups_and_excludes_holdout(self):
        self.assertEqual(len(self.samples), 24)
        self.assertNotIn("holdout-Latin", self.samples)
        for rows in (self.rows[1:], self.rows + self.rows[:1],
                     [dict(self.rows[0], label=1), *self.rows[1:]],
                     [dict(self.rows[0], split="val"), *self.rows[1:]],
                     [dict(self.rows[0], split="holdout"), *self.rows[1:]]):
            self.manifest.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                load_split(self.manifest)

    def test_teacher_requires_approval_and_exact_e4_coverage(self):
        gate = dict(schema="p6-teacher-gate-v1", G0_status="allowed_offline_distill",
                    test_data_used=False, holdout_used=False, prompt_id="TP1", model="M",
                    prompt_sha_by_language={"Latin": "abc"},
                    summary=dict(E4_languages=["Latin"], E4_n_texts=6),
                    languages={"Latin": dict(tier="B", soft_label_enabled=True),
                               "Arabic": dict(tier="C", soft_label_enabled=False)})
        gate_path = self.root / "teacher_gate.json"
        gate_path.write_text(json.dumps(gate))
        labels = self.root / "teacher_soft_labels.csv"
        rows = [dict(text_id=s.id, group_id=s.group, y_true=s.label, language=s.language,
                     split=s.split, teacher_status="ok", teacher_gate="soft_label_enabled",
                     gate_tier="B", prompt_id="TP1", model="M", prompt_sha="abc",
                     n_requested=10, n_valid=10, n_ai=2, p_ai_smooth=0.2273, majority_frac=0.8)
                for s in self.samples.values() if s.split == "train" and s.language == "Latin"]
        write_csv(labels, rows)
        enabled, targets = load_teacher(self.root, self.samples)
        self.assertEqual(enabled, {"Latin"})
        self.assertEqual(targets, {row["text_id"]: Target(0.2273, 0.8) for row in rows})
        for change in (dict(G0_status="pending"), dict(holdout_used=True),
                       dict(languages={"Latin": dict(soft_label_enabled="false"),
                                       "Arabic": dict(soft_label_enabled=False)})):
            gate_path.write_text(json.dumps({**gate, **change}))
            with self.assertRaises(ValueError):
                load_teacher(self.root, self.samples)
        gate_path.write_text(json.dumps(gate))
        for change in (dict(prompt_sha="other"), dict(text_id="train-Arabic"),
                       dict(text_id="val-Latin"), dict(split="val"), dict(n_valid=9),
                       dict(p_ai_smooth="nan"), dict(majority_frac=1), dict(teacher_status="low_n"),
                       dict(group_id="unknown"), dict(y_true=1), dict(gate_tier="C")):
            write_csv(labels, [dict(rows[0], **change), *rows[1:]])
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_teacher(self.root, self.samples)
        write_csv(labels, rows[1:])
        with self.assertRaises(ValueError):
            load_teacher(self.root, self.samples)

    def test_b0_scores_match_by_id_and_reject_corruption(self):
        path = self.root / "scores.csv"
        rows = [dict(id=s.id, split=s.split, language=s.language, group_id=s.group,
                     y_true=s.label, L_H=3, L_G=4, s=-1, model_version="frozen")
                for s in reversed(list(self.samples.values()))]
        write_csv(path, rows)
        version, scores = load_scores(path, self.samples)
        self.assertEqual(version, "frozen")
        self.assertEqual(scores, {key: (3, 4) for key in self.samples})
        for change in (dict(id="holdout-Latin"), dict(model_version="stale"), dict(s=1),
                       dict(L_H="inf"), dict(L_G="nan"), dict(L_H=-1), dict(y_true=0),
                       dict(group_id="unknown"), dict(language="Latin")):
            write_csv(path, [dict(rows[0], **change), *rows[1:]])
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_scores(path, self.samples)
        for invalid in (rows[1:], rows + rows[:1]):
            write_csv(path, invalid)
            with self.assertRaises(ValueError):
                load_scores(path, self.samples)
