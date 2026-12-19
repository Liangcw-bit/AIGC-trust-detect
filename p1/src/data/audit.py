import hashlib
from .core import normalize
from collections import defaultdict

def audit(rows, samples, conflicts, group_map):
    by_raw = {r["id"]: r for r in rows}
    if len(by_raw) != len(rows):
        raise ValueError("duplicate raw id")
    h_norm = {}; g_norm = {}
    for r in rows:
        hn = normalize(r["HWT"]); gn = normalize(r["LGT"])
        if not hn or not gn:
            raise ValueError(f"empty text id={r['id']}")
        h_norm.setdefault(hn, []).append(r["id"])
        g_norm.setdefault(gn, []).append(r["id"])
    expected = {}
    for hn, ids in h_norm.items():
        if hn in g_norm:
            continue
        expected["H:" + hashlib.sha256(hn.encode()).hexdigest()] = ("H", hn, sorted(ids))
    for gn, ids in g_norm.items():
        if gn in h_norm:
            continue
        expected["G:" + hashlib.sha256(gn.encode()).hexdigest()] = ("G", gn, sorted(ids))
    seen_ids = set(); seen_texts = set()
    split_groups = defaultdict(set); group_splits = defaultdict(set)
    for s in samples:
        sid = s["id"]
        if sid in seen_ids:
            raise ValueError(f"duplicate sample id {sid}")
        seen_ids.add(sid)
        if sid not in expected:
            raise ValueError(f"unknown sample id {sid}")
        lbl, txt, sids = expected[sid]
        want = 0 if lbl == "H" else 1
        if s["label"] != want:
            raise ValueError(f"label mismatch {sid}")
        if s["text"] != txt or s["source_ids"] != sids:
            raise ValueError(f"text/source mismatch {sid}")
        if txt in seen_texts:
            raise ValueError(f"duplicate sample text {sid}")
        seen_texts.add(txt)
        if s["split"] not in ("train", "val", "holdout"):
            raise ValueError(f"bad split {s['split']}")
        for rid in sids:
            if by_raw[rid]["language"] != s["language"]:
                raise ValueError("language mismatch")
            if group_map.get(rid) != s["group"]:
                raise ValueError(f"group_map mismatch {rid}")
        group_splits[s["group"]].add(s["split"])
        split_groups[s["split"]].add(s["group"])
    for t in h_norm.keys() | g_norm.keys():
        ids = h_norm.get(t, []) + g_norm.get(t, [])
        if len({group_map.get(i) for i in ids}) != 1:
            raise ValueError("same text assigned to distinct groups")
    if set(group_map) != set(by_raw):
        raise ValueError("group_map coverage mismatch")
    if set(expected) != seen_ids:
        raise ValueError("samples missing expected ids")
    for g, sp in group_splits.items():
        if len(sp) > 1:
            raise ValueError(f"group split leak {g}")
    exp_conf = {}
    for hn, hids in h_norm.items():
        gn = hn
        if gn in g_norm:
            hid = "H:" + hashlib.sha256(hn.encode()).hexdigest()
            exp_conf[hid[2:]] = (sorted(hids), sorted(g_norm[gn]))
    got_conf = {}
    for c in conflicts:
        cid = c["id"]
        if cid in got_conf:
            raise ValueError(f"dup conflict {cid}")
        if cid not in exp_conf:
            raise ValueError(f"unexpected conflict {cid}")
        if c["h_ids"] != exp_conf[cid][0] or c["g_ids"] != exp_conf[cid][1]:
            raise ValueError(f"conflict ids mismatch {cid}")
        got_conf[cid] = c
    if set(got_conf) != set(exp_conf):
        raise ValueError("missing conflicts")
    splits = ("train", "val", "holdout")
    per_split = {sp: len(split_groups[sp]) for sp in splits}
    cross = 0
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            cross += len(split_groups[splits[i]] & split_groups[splits[j]])
    return {
        "raw_pairs": len(rows),
        "unique_hwt": len(h_norm),
        "unique_lgt": len(g_norm),
        "removed_hwt_repetitions": len(rows) - len(h_norm),
        "duplicate_lgt_count": len(rows) - len(g_norm),
        "groups_after_merge": len(set(group_map.values())),
        "conflicts": len(got_conf),
        "group_totals_per_split": {sp: per_split[sp] for sp in splits},
        "cross_split_overlap": cross,
    }
