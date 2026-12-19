import csv
import json
from collections import Counter, defaultdict

from .core import SEED


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_p6(root, samples):
    data = root / "data"
    summary = json.loads((data / "split.json").read_bytes())
    require(summary["seed"] == SEED, "seed mismatch")
    index = {s["id"]: s for s in samples}
    require(len(index) == len(samples) == 24000, "text count")
    remaining = set(index)
    members = defaultdict(set)
    with (data / "texts.jsonl").open(encoding="utf8") as f:
        for t in map(json.loads, f):
            tid = t["text_id"]
            remaining.remove(tid)
            s = index[tid]
            require((s["text"], s["group"], s["language"], s["split"], s["label"],
                     s["source_ids"], len(s["text"]), ("HWT", "LGT")[s["label"]]) ==
                    (t["text"], t["group_id"], t["language"], t["split"], t["y_true"],
                     sorted(t["record_ids"]), t["n_chars"], t["side"]), tid)
            members[s["group"]].add(tid)
    require(not remaining and len(members) == 4000, "missing texts or groups")
    strata = Counter()
    with (data / "groups.jsonl").open(encoding="utf8") as f:
        for g in map(json.loads, f):
            gid = g["group_id"]
            h = index[gid]
            ids = members.pop(gid)
            require(len(ids) == 6 and ids == {gid, *g["lgt_text_ids"]}
                    and g["hwt_text_id"] == gid and h["label"] == 0
                    and h["source_ids"] == sorted(g["record_ids"])
                    and len(h["source_ids"]) == 5
                    and all(index[i]["split"] == g["split"] and
                            index[i]["language"] == g["language"] for i in ids), gid)
            strata[g["language"], g["split"]] += 1
    require(not members, "missing group")
    expected = {"train": 700, "val": 150, "holdout": 150}
    require(len(strata) == 12 and len(summary["groups_by_language"]) == 4, "strata")
    for lang, counts in summary["groups_by_language"].items():
        require(counts == expected and all(strata[lang,k] == n for k,n in expected.items()), lang)

    teachers = {}
    for filename, part, n in [("teacher_soft_labels.csv", "train", 12600),
                              ("teacher_val_predictions.csv", "val", 1200),
                              ("teacher_attributes.csv", "train", 900)]:
        seen = set()
        with (root / filename).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                tid = r["text_id"]
                s = index[tid]
                require(tid not in seen and s["split"] == part == r.get("split", part)
                        and s["group"] == r["group_id"] and s["label"] == int(r["y_true"])
                        and s["language"] == r["language"], filename + " " + tid)
                seen.add(tid)
        require(len(seen) == n, filename)
        teachers[filename] = dict(split=part, matched=n)
    return dict(texts=len(index), groups=4000, teachers=teachers, seed=SEED,
                cross_split_groups=0, exact_duplicates=0, conflicts=0)


def quarantine(samples, matches):
    by_id = {s["id"]: s for s in samples}
    flags = {}
    for m in matches:
        a, b = by_id[m["id1"]], by_id[m["id2"]]
        if m["cross_split"] != (a["split"] != b["split"]):
            raise ValueError("inconsistent cross_split flag")
        if not m["cross_split"]:
            continue
        splits = {a["split"], b["split"]}
        if splits != {"train", "holdout"}:
            raise ValueError("cross_split pair must be train vs holdout")
        tr, ho = (a, b) if a["split"] == "train" else (b, a)
        f = flags.setdefault(ho["group"], {
            "group_id": ho["group"], "language": ho["language"],
            "text_ids": set(), "pairs": []})

        f["pairs"].append({"train_id": tr["id"], "holdout_id": ho["id"],
                           "similarity": m["similarity"]})
    for s in samples:
        if s["group"] in flags:
            if s["split"] != "holdout":
                raise ValueError("group crosses partitions")
            flags[s["group"]]["text_ids"].add(s["id"])
    out = []
    for f in flags.values():
        f = dict(f)
        f["text_ids"] = sorted(f["text_ids"])
        f["pairs"] = sorted(f["pairs"], key=lambda p: (p["train_id"], p["holdout_id"]))
        out.append(f)
    out.sort(key=lambda f: f["group_id"])
    flagged_ids = {i for f in out for i in f["text_ids"]}
    eligible = sorted(s["id"] for s in samples
                      if s["split"] == "holdout" and s["id"] not in flagged_ids)
    return out, eligible
