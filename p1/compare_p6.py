"""Offline comparison only. No teacher scores are exported."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.data.core import normalize

root = Path(__file__).resolve().parent
out = root / "reports"
index = {s["id"]: s for s in json.loads((out / "split.json").read_bytes())}
rows = {}
groups = {}
changed = 0
with (root.parent / "data/texts.jsonl").open(encoding="utf8") as f:
    for line in f:
        t = json.loads(line)
        text = normalize(t["text"])
        changed += text != t["text"]
        key = ("H:", "G:")[t["y_true"]] + hashlib.sha256(text.encode()).hexdigest()
        s = index.pop(key)
        tid = t["text_id"]
        if tid in rows or s["language"] != t["language"] or s["label"] != t["y_true"]:
            raise ValueError("Duplicate or inconsistent metadata")
        if groups.setdefault(t["group_id"], s["group"]) != s["group"]:
            raise ValueError("Group mismatch")
        rows[tid] = dict(text_id=tid, p1_id=key, p6_split=t["split"], p1_split=s["split"])
if index or len(rows) != 24000 or len(groups) != len(set(groups.values())) or len(groups) != 4000:
    raise ValueError("Incomplete mapping")

summary = dict(mapped=len(rows), changed_text=changed,
               different_split=sum(r["p6_split"] != r["p1_split"] for r in rows.values()))
for file, expected in [("teacher_soft_labels.csv","train"), ("teacher_val_predictions.csv","val")]:
    with (root.parent / file).open(encoding="utf-8-sig", newline="") as f:
        ids = [r["text_id"] for r in csv.DictReader(f)]
    if len(set(ids)) != len(ids) or any(rows[i]["p6_split"] != expected for i in ids):
        raise ValueError(file)
    summary[file] = dict(Counter(rows[i]["p1_split"] for i in ids))

with (out / "p6_mapping.csv").open("w", encoding="utf8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[i] for i in sorted(rows))
result = json.dumps(summary, indent=2, sort_keys=True)
(out / "p6_overlap.json").write_text(result + "\n", encoding="utf8", newline="\n")
print(result)
