from collections import defaultdict, Counter
import unicodedata


def _punct_table():
    return "".join(chr(i) for i in range(0x110000) if unicodedata.category(chr(i))[0] in "PZS")


_PUNCT = str.maketrans("", "", _punct_table())


def _norm_near(text):
    return "".join(text.casefold().translate(_PUNCT).split())


def _grams(s):
    if len(s) < 5:
        return {s} if s else set()
    return {s[i:i + 5] for i in range(len(s) - 4)}


def report(samples):
    stats = {}
    unk_rows = []
    vocab = None
    freq = {}
    for s in samples:
        split = s["split"]
        text = s["text"]
        n = len(text)
        ns = sum(1 for c in text if not c.isspace())
        label = s["label"]
        group = s["group"]
        lang = s["language"]
        rows = [
            stats.setdefault(split, {}).setdefault("overall", {}),
            stats[split].setdefault(lang, {}),
        ]
        for d in rows:
            e = d.setdefault(str(label), {"docs": 0, "chars": 0, "groups": set(),
                                          "lengths": [], "unk": 0, "nonspace": 0})
            e["docs"] += 1
            e["chars"] += n
            e["groups"].add(group)
            e["lengths"].append(n)
            e["nonspace"] += ns
    # second pass for unk after vocab known
    if samples and any(s.get("split") == "train" for s in samples):
        for s in samples:
            if s.get("split") != "train":
                continue
            for c in s["text"]:
                if not c.isspace():
                    freq[c] = freq.get(c, 0) + 1
    chars = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:20000]
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, (c, _) in enumerate(chars, start=2):
        vocab[c] = i
    known = {c for c, _ in chars}
    for s in samples:
        split = s["split"]
        text = s["text"]
        ns = sum(1 for c in text if not c.isspace())
        unk = sum(1 for c in text if not c.isspace() and c not in known)
        lang = s["language"]
        for d in (stats[split]["overall"], stats[split][lang]):
            e = d[str(s["label"])]
            e["unk"] += unk
        unk_rows.append({"id": s["id"], "unk_count": unk,
                         "nonspace_chars": ns,
                         "unk_rate": unk / ns if ns else 0.0})
    for split, d in stats.items():
        for lang, labels in d.items():
            for lab, e in labels.items():
                lens = e["lengths"]
                e["groups"] = len(e["groups"])
                e["mean_length"] = sum(lens) / len(lens) if lens else 0.0
                e["min_length"] = min(lens) if lens else 0
                e["max_length"] = max(lens) if lens else 0
                e["unk_rate"] = e["unk"] / e["nonspace"] if e["nonspace"] else 0.0
                del e["lengths"], e["unk"], e["nonspace"]
    unk_rows.sort(key=lambda r: r["id"])
    return stats, unk_rows, vocab


def near(samples):
    # A common global order makes prefixes intersect for every qualifying pair.
    docs = []
    freq = Counter()
    for s in samples:
        t = _norm_near(s["text"])
        grams = _grams(t)
        if grams:
            docs.append((len(grams), s["id"], s["split"], t))
            freq.update(grams)
    docs.sort()
    inv = defaultdict(list)
    out = []
    for i, (n, ident, part, t) in enumerate(docs):
        grams = _grams(t)
        need = (85*n + 99)//100
        # Unique grams sort first and cannot yield a match. Extending both
        # prefixes by k requires k+1 shared grams (or all if shorter).
        extra = min(6, need - 1)
        limit = n - need + 1 + extra
        shared = [x for x in grams if freq[x] > 1]
        limit -= n - len(shared)
        if limit <= 0:
            continue
        prefix = sorted(shared, key=lambda x: (freq[x], x))[:limit]
        candidates = Counter()
        for gram in prefix:
            candidates.update(j for j in inv[gram] if docs[j][0] >= need)
            inv[gram].append(i)
        for j, hits in candidates.items():
            if hits <= min(extra, (85*docs[j][0]+99)//100 - 1):
                continue
            m, other, other_part, u = docs[j]
            common = len(grams & _grams(u))
            sim = common / (n + m - common)
            if sim >= .85:
                a, b = sorted((ident, other))
                out.append(dict(id1=a, id2=b, similarity=sim, cross_split=part != other_part))
    return sorted(out, key=lambda r: (r["id1"], r["id2"]))
