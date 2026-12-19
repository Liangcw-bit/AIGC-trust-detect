import hashlib
import unicodedata

SEED = "p6-split-v1-2026"

_ws = "\t\n\x0b\x0c\r \u00a0\u1680" + "".join(chr(c) for c in range(0x2000, 0x200b)) + "\u2028\u2029\u202f\u205f\u3000\ufeff"

def normalize(text):
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return unicodedata.normalize("NFC", text).strip(_ws)

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def build(rows):
    seen = set()
    agg = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("row must be dict")
        rid = row.get("id")
        hwt, lgt = row.get("HWT"), row.get("LGT")
        lang, split = row.get("language"), row.get("split")
        if not all(isinstance(x, str) and x for x in (rid, hwt, lgt, lang)):
            raise ValueError("invalid row fields")
        if rid in seen:
            raise ValueError("duplicate record id")
        seen.add(rid)
        if split != "train":
            raise ValueError("split must be train")
        nh, nl = normalize(hwt), normalize(lgt)
        if not nh or not nl:
            raise ValueError("empty text")
        h_id, l_id = sha(nh), sha(nl)
        if h_id == l_id:
            raise ValueError("identical/duplicate text in row")
        g = h_id
        for lid, label in ((h_id, 0), (l_id, 1)):
            rec = agg.get(lid)
            if rec is None:
                agg[lid] = {"group": g, "label": label, "lang": lang, "text": nh if label == 0 else nl, "sources": {rid}}
            else:
                if rec["group"] != g or rec["label"] != label or rec["lang"] != lang:
                    raise ValueError("conflict: group/label/language")
                rec["sources"].add(rid)
    by_lang = {}
    for rec in agg.values():
        by_lang.setdefault(rec["lang"], set()).add(rec["group"])
    split_of = {}
    for lang, groups in by_lang.items():
        ordered = sorted(groups, key=lambda g: sha(f"{SEED}:split:{g}"))
        n = len(ordered)
        nt, nv = n * 70 // 100, n * 15 // 100
        for i, g in enumerate(ordered):
            split_of[(lang, g)] = "train" if i < nt else ("val" if i < nt + nv else "holdout")
    out = []
    for lid, rec in agg.items():
        out.append({"id": lid, "group": rec["group"], "text": rec["text"], "label": rec["label"],
                    "language": rec["lang"], "split": split_of[(rec["lang"], rec["group"])],
                    "source_ids": sorted(rec["sources"])})
    out.sort(key=lambda r: r["id"])
    return out
