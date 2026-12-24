"""Map P2/P3/P4 group assignments to P1 IDs and prepare train/val for CBOW."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import load_split, load_teacher
from .run import digest, dump


def aligned_rows(root, samples, normalize):
    seen = set()
    normalized = set()
    with (root / "data/texts.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            key = row["text_id"]
            if key not in samples:
                continue
            s = samples[key]
            if (key in seen or hashlib.sha256(row["text"].encode()).hexdigest() != key
                    or (s.split, s.label, s.language, s.group) !=
                    (row["split"], row["y_true"], row["language"], row["group_id"])):
                raise ValueError(f"Unexpected P1/P6 text: {key}")
            text = normalize(row["text"])
            if not text or text in normalized:
                raise ValueError("Empty or duplicate normalized text across development rows")
            normalized.add(text)
            seen.add(key)
            yield dict(text_id=key, group_id=s.group, language=s.language, label=s.label,
                       text=text, split=s.split, record_ids=row["record_ids"])
    if seen != samples.keys():
        raise ValueError("Missing P1 development texts")


def prepare(root, team):
    from cbow.data import prepare as upstream
    from cbow.data.dataset import DATA

    split = root / "p1/reports/split.json"
    samples = load_split(split)
    enabled, targets = load_teacher(root, samples)
    if DATA.resolve() != (team / "p34/data/processed").resolve():
        raise ValueError("Use the isolated P3/P4 source tree via PYTHONPATH")
    upstream.RAW = team / "2_train.json"
    if digest(upstream.RAW) != "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840":
        raise ValueError("Official training file differs from P1")
    # Reconstruct only the original group membership for the overlap audit.
    groups = upstream.prepare()[1]
    p2 = {s["id"]: s["split"] for s in json.loads((team / "p2/results/split.json").read_bytes())}
    rows = {"train": [], "val": []}
    overlap = Counter()
    counts = Counter()
    for row in aligned_rows(root, samples, upstream.normalize):
        part, ids = row.pop("split"), row.pop("record_ids")
        text = row["text"]
        if row["label"] == 0:
            old = groups[upstream.digest(text)]
            if sorted(ids) != sorted(old["ids"]) or old["language"] != row["language"]:
                raise ValueError("P3/P4 group records disagree with P1")
            old_split = "holdout" if old["split"] == "test" else old["split"]
            if p2["H:" + min(ids)] != old_split or any(p2["G:" + i] != old_split for i in ids):
                raise ValueError("P2 and P3/P4 split mismatch")
            overlap[part + "_in_upstream_" + old_split] += 1
        if part == "train":
            counts.update(text)
        rows[part].append(row)
    if (len(rows["train"]), len(rows["val"])) != (16800, 3600):
        raise ValueError("Expected frozen P1 development split")
    chars = sorted(counts, key=lambda c: (-counts[c], c))
    vocab = {c: i for i, c in enumerate(["<PAD>", "<UNK>"] + chars)}
    DATA.mkdir(parents=True, exist_ok=False)
    dump(DATA / "vocab.json", vocab)
    for part, subset in rows.items():
        with (DATA / f"{part}.jsonl").open("w", encoding="utf8") as f:
            for row in sorted(subset, key=lambda r: r["text_id"]):
                print(json.dumps(row, ensure_ascii=False), file=f)
    audit = dict(split_sha256=digest(split), source_sha256=digest(upstream.RAW),
                 vocab_sha256=digest(DATA / "vocab.json"), vocab_size=len(vocab),
                 p1_groups_by_p2_and_p34_split=overlap, enabled=sorted(enabled),
                 teacher_targets=len(targets), development_rows={p: len(v) for p, v in rows.items()})
    dump(DATA / "alignment.json", audit)
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/p1"))
    parser.add_argument("--team", type=Path, default=Path(".local/team"))
    args = parser.parse_args()
    prepare(args.root, args.team)
