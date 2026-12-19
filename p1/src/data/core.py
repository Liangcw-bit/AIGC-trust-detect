import random
import hashlib
import re
import unicodedata
from collections import defaultdict


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("text must be str")
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _UF:
    def __init__(self):
        self.p = {}

    def add(self, x):
        if x not in self.p:
            self.p[x] = x

    def find(self, x):
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            nxt = self.p[x]
            self.p[x] = root
            x = nxt
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.p[rb] = ra
        else:
            self.p[ra] = rb


def _valid_schema(rows):
    if not isinstance(rows, list):
        raise ValueError("rows must be list")
    seen = set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"row {i} not dict")
        for k in ("id", "HWT", "LGT", "language", "split"):
            if k not in r:
                raise ValueError(f"row {i} missing {k}")
        rid = r["id"]
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"row {i} invalid id")
        if rid in seen:
            raise ValueError(f"duplicate id {rid}")
        seen.add(rid)
        for k in ("HWT", "LGT"):
            v = r[k]
            if not isinstance(v, str):
                raise ValueError(f"row {i} {k} not str")
        if not isinstance(r["language"], str) or not r["language"]:
            raise ValueError(f"row {i} invalid language")
        if r["split"] != "train":
            raise ValueError(f"row {i} split must be train")


def build(rows):
    _valid_schema(rows)
    if not rows:
        raise ValueError("invalid schema")
    uf = _UF()
    by_text = defaultdict(lambda: [[], []])
    lang = defaultdict(set)
    for r in rows:
        h, g = normalize(r["HWT"]), normalize(r["LGT"])
        if not h or not g:
            raise ValueError("empty normalized text")
        uf.add(h)
        uf.add(g)
        uf.union(h, g)
        by_text[h][0].append(r["id"])
        by_text[g][1].append(r["id"])
        lang[h].add(r["language"])
        lang[g].add(r["language"])
    conflicts = []
    for t, (h_ids, g_ids) in sorted(by_text.items(), key=lambda kv: _h(kv[0])):
        if h_ids and g_ids:
            conflicts.append({"id": _h(t), "h_ids": sorted(h_ids), "g_ids": sorted(g_ids)})
    comps = defaultdict(list)
    for t in by_text:
        comps[uf.find(t)].append(t)
    group_map = {}
    group_id = {}
    weights = {}
    for root, texts in comps.items():
        h_texts = [t for t in texts if by_text[t][0]]
        if not h_texts:
            raise ValueError("component without HWT")
        langs = set()
        for t in texts:
            langs |= lang[t]
        if len(langs) > 1:
            raise ValueError("mixed language component")
        gid = min("H:" + _h(t) for t in h_texts)
        group_id[root] = gid
        weights[gid] = len(h_texts)
        for t in texts:
            for raw in by_text[t][0] + by_text[t][1]:
                group_map[raw] = gid
    samples = []
    for t, (h_ids, g_ids) in by_text.items():
        if h_ids and g_ids:
            continue
        root = uf.find(t)
        label = 0 if h_ids else 1
        raw_ids = sorted(h_ids + g_ids)
        samples.append({
            "id": ("H:" if label == 0 else "G:") + _h(t),
            "label": label,
            "group": group_id[root],
            "language": sorted(lang[t])[0],
            "split": "train",
            "text": t,
            "source_ids": raw_ids,
        })
    assign(samples, weights)
    samples.sort(key=lambda s: (s["language"], s["group"], s["id"]))
    conflicts.sort(key=lambda c: c["id"])
    return samples, conflicts, group_map


def assign(samples, weights, matches=()):
    """Keep exact group identities for ranking, bind similar groups for splitting."""
    blocks = _UF()
    index = {s["id"]: s for s in samples}
    for gid in weights:
        blocks.add(gid)
    for pair in matches:
        a, b = index[pair["id1"]], index[pair["id2"]]
        if a["language"] != b["language"]:
            raise ValueError("Review multilingual near duplicate")
        blocks.union(a["group"], b["group"])
    groups_by_lang = defaultdict(set)
    sizes = defaultdict(int)
    for gid, weight in weights.items():
        sizes[blocks.find(gid)] += weight
    for s in samples:
        groups_by_lang[s["language"]].add(blocks.find(s["group"]))
    rng = random.Random(42)
    assignment = {}
    for lg in sorted(groups_by_lang):
        ids = sorted(groups_by_lang[lg])
        rng.shuffle(ids)
        ids.sort(key=sizes.get, reverse=True)
        total = sum(sizes[g] for g in ids)
        remaining = {"train": 70 * total, "val": 15 * total, "holdout": 15 * total}
        for g in ids:
            part = max(remaining, key=remaining.get)
            assignment[g] = part
            remaining[part] -= 100 * sizes[g]
    for s in samples:
        s["split"] = assignment[blocks.find(s["group"])]
