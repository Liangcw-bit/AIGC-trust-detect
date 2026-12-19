import unittest
from src.data.core import build, normalize
from src.data.reports import report, near


def row(i, h, l, lang="en", split="train"):
    return {"id": i, "HWT": h, "LGT": l, "language": lang, "split": split}


class TestCore(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("e\u0301  a\tb\nc"), "\u00e9 a b c")
        self.assertEqual(normalize("  x   y  "), "x y")

    def test_same_label_dedup(self):
        rows = [row("a", "hello", "x"), row("b", " hello ", "y")]
        samples, conflicts, gm = build(rows)
        self.assertEqual(len(samples), 3)
        samples.sort(key=lambda s: s["label"])
        self.assertEqual(samples[0]["source_ids"], ["a", "b"])
        self.assertEqual(samples[0]["label"], 0)
        self.assertEqual(conflicts, [])

    def test_transitive_conflict(self):
        rows = [row("a", "A", "B"), row("b", "B", "C"), row("c", "D", "C")]
        samples, conflicts, gm = build(rows)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["h_ids"], ["b"])
        self.assertEqual(conflicts[0]["g_ids"], ["a"])
        self.assertEqual(len(samples), 3)
        self.assertEqual(len(set(gm.values())), 1)
        self.assertEqual(set(gm.keys()), {"a", "b", "c"})

    def test_shuffled_reproducible(self):
        rows = [row("a", "A", "B"), row("b", "B", "C"), row("c", "D", "C")]
        r1 = build(rows)
        r2 = build(list(reversed(rows)))
        self.assertEqual(r1, r2)

    def test_four_languages_ratio(self):
        rows = []
        for li in range(4):
            for gi in range(20):
                for k in range(5):
                    rows.append(row(f"{li}-{gi}-{k}", f"h{li}{gi}", f"g{li}{gi}{k}", f"L{li}"))
        samples, conflicts, gm = build(rows)
        self.assertEqual(len(samples), 4 * 20 * 6)
        self.assertEqual(conflicts, [])
        for li in range(4):
            for part, size in zip(("train","val","holdout"),(14,3,3)):
                self.assertEqual(len({s["group"] for s in samples
                                      if s["language"] == f"L{li}" and s["split"] == part}), size)
        for s in samples:
            self.assertIn(s["split"], ("train", "val", "holdout"))
        self.assertEqual(len({s["language"] for s in samples}), 4)

    def test_validation(self):
        with self.assertRaises(ValueError):
            build([row("a", "x", "y"), row("a", "z", "w")])
        with self.assertRaises(ValueError):
            build([row("a", "", "y")])
        with self.assertRaises(ValueError):
            build([row("a", "x", "y", split="val")])

    def test_vocab_train_only(self):
        rows = [row("a", "abc", "def"), row("b", "XWZ", "QRS", split="train")]
        rows.append(row("c", "ONLYVAL", "zz"))
        samples, _, _ = build(rows)
        for s in samples:
            s["split"] = "val" if "c" in s["source_ids"] else "train"
        stats, unk_rows, vocab = report(samples)
        self.assertIn("<PAD>", vocab)
        self.assertIn("<UNK>", vocab)
        for ch in "ONLYVAL":
            self.assertNotIn(ch, vocab)
        self.assertIsInstance(unk_rows, list)
        for u in unk_rows:
            self.assertIn("id", u)
            self.assertIn("unk_rate", u)

    def test_near(self):
        rows = [row("a", "Hello, World!", "x"), row("b", "hello world", "y")]
        samples, _, _ = build(rows)
        near_out = near(samples)
        self.assertEqual(len(near_out), 1)
        m = near_out[0]
        self.assertEqual({m["id1"], m["id2"]}, {s["id"] for s in samples if not s["label"]})
        self.assertGreaterEqual(m["similarity"], 0.85)
        self.assertIn("cross_split", m)



class TestAudit(unittest.TestCase):
    def test_tamper(self):
        from src.data.audit import audit
        rows = [row("a", "A", "B"), row("b", "B", "C"), row("c", "D", "C")]
        samples, conflicts, groups = build(rows)
        audit(rows, samples, conflicts, groups)
        samples[0]["split"] = "val"
        with self.assertRaises(ValueError):
            audit(rows, samples, conflicts, groups)

    def test_brute_force(self):
        from itertools import combinations
        from src.data.reports import _grams, _norm_near
        base = "abcdefghijklmnopqrstuvwxyz" * 2 + "0123456789"
        docs = [dict(id=str(i), text=base[:i]+"!X"+base[i:], split=str(i%2))
                for i in range(len(base))]
        grams = {x["id"]: _grams(_norm_near(x["text"])) for x in docs}
        expected = {(a,b) for a,b in combinations(sorted(grams),2)
                    if len(grams[a]&grams[b]) / len(grams[a]|grams[b]) >= .85}
        actual = near(docs)
        self.assertTrue(expected)
        self.assertEqual(expected, {(x["id1"],x["id2"]) for x in actual})
        for x in actual:
            self.assertEqual(x["cross_split"], int(x["id1"])%2 != int(x["id2"])%2)

    def test_bind_near_groups(self):
        from src.data.core import assign
        rows = [row(str(i), f"H{i}", f"G{i}") for i in range(20)]
        samples, _, _ = build(rows)
        train = next(x for x in samples if x["split"] == "train")
        val = next(x for x in samples if x["split"] == "val")
        assign(samples, {s["group"]: 1 for s in samples},
               [dict(id1=train["id"], id2=val["id"])])
        self.assertNotEqual(train["group"], val["group"])
        self.assertEqual(train["split"], val["split"])
        self.assertEqual(sum(x["split"] == "train" for x in samples), 28)


if __name__ == "__main__":
    unittest.main()
