import unittest
from collections import Counter
from hashlib import sha256

from src.data.core import build, normalize
from src.data.audit import quarantine
from src.data.reports import near, report


def row(i, h, g, lang="Latin"):
    return dict(id=str(i), language=lang, HWT=h, LGT=g, split="train")


class TestP6(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("\ufeff e\u0301  x\ny\t"), "é  x\ny")
        self.assertEqual(normalize("\u0085abc"), "\u0085abc")

    def test_invalid(self):
        for data in [[row(1," ","g")], [dict(row(2,"h","g"), split="test")],
                     [row(1,"h","g"),row(1,"h","g2")]]:
            with self.assertRaises(ValueError):
                build(data)

    def test_conflicts(self):
        for second in [row(2,"g","g2"),row(2,"a","g"),row(2,"h","y","Arabic")]:
            with self.assertRaises(ValueError):
                build([row(1,"h","g"),second])

    def test_seed_and_ids(self):
        rows = [row(f"{lang}-{i}-{j}", f"{lang}{i}", f"{lang}{i}-{j}", lang)
                for lang in ("Arabic","Latin") for i in range(20) for j in range(5)]
        samples = build(rows)
        self.assertEqual(samples, build(reversed(rows)))
        self.assertEqual(len(samples), 240)
        for lang in ("Arabic","Latin"):
            group = [s for s in samples if s["language"] == lang]
            self.assertEqual(Counter(s["split"] for s in group),
                             dict(train=84, val=18, holdout=18))
            for s in group:
                self.assertEqual(s["id"], sha256(s["text"].encode()).hexdigest())
                self.assertEqual(len(s["source_ids"]), 1 if s["label"] else 5)
                self.assertEqual(s["group"] == s["id"], s["label"] == 0)

    def test_vocab(self):
        samples = build([row(1,"abc","a z")])
        samples[0]["split"] = "train"
        _, unk, vocab = report(samples)
        self.assertEqual(set(vocab)-{"<PAD>","<UNK>"}, set(samples[0]["text"])-{" "})
        self.assertGreater(unk[1]["unk_count"], 0)

    def test_flag_entire_group(self):
        docs = [dict(id=str(i),group=i//6,language="Latin",
                     split="train" if i<6 else "holdout") for i in range(18)]
        pair = dict(id1="7",id2="1",similarity=.91,cross_split=True)
        flags, eligible = quarantine(docs,[pair])
        self.assertEqual(set(flags[0]["text_ids"]), set(map(str,range(6,12))))
        self.assertEqual(set(eligible), set(map(str,range(12,18))))
        self.assertEqual(docs[7]["split"], "holdout")
        with self.assertRaises(ValueError):
            quarantine(docs,[dict(pair,cross_split=False)])
        docs[7]["split"] = "val"
        with self.assertRaises(ValueError):
            quarantine(docs,[pair])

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
