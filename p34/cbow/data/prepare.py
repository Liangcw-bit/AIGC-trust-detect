"""Task 2 数据准备。运行 python -m cbow.data.prepare --check 只读核验。"""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/2_train.json"
OUT = ROOT / "data/processed"
SEED = 42


def normalize(text):
    # 保留标点、大小写和阿拉伯语附标，仅统一 Unicode 和连续空白。
    return " ".join(unicodedata.normalize("NFC", text).split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare():
    raw = RAW.read_bytes()
    records = json.loads(raw)
    groups = defaultdict(list)
    labels = defaultdict(set)
    for row in records:
        human, generated = normalize(row["HWT"]), normalize(row["LGT"])
        if not human or not generated:
            raise ValueError(row["id"])
        groups[human].append((row["language"], str(row["id"]), generated))
        labels[human].add(0)
        labels[generated].add(1)

    # 生成文本重复时，将涉及的原文组并为同一个划分单元。
    parent = {h: h for h in groups}

    def find(h):
        while parent[h] != h:
            parent[h] = parent[parent[h]]
            h = parent[h]
        return h

    owner = {}
    for h, pairs in groups.items():
        for _, _, g in pairs:
            other = owner.setdefault(g, h)
            parent[find(h)] = find(other)

    units = defaultdict(list)
    for h in sorted(groups):
        units[find(h)].append(h)
    by_language = defaultdict(list)
    for members in units.values():
        languages = {lang for h in members for lang, _, _ in groups[h]}
        if len(languages) != 1:
            raise ValueError("跨语言重复组需核查")
        by_language[languages.pop()].append(members)

    rng = random.Random(SEED)
    splits = {name: [] for name in ("train", "val", "test")}
    manifest = {}
    seen = set()
    for lang, blocks in sorted(by_language.items()):
        rng.shuffle(blocks)
        total = sum(map(len, blocks))
        offset = 0
        for members in blocks:
            # 只在组边界切分，避免同源文本泄漏。test 是本地留出集。
            name = "train" if offset < .70 * total else "val" if offset < .85 * total else "test"
            offset += len(members)
            for h in members:
                key = digest(h)
                manifest[key] = dict(split=name, language=lang, unit=digest(members[0]),
                                     ids=[p[1] for p in groups[h]])
                for label, text in [(0, h)] + [(1, p[2]) for p in groups[h]]:
                    # 两类都出现的文本剔除，其余相同文本仅保留一次。
                    if len(labels[text]) > 1 or text in seen:
                        continue
                    seen.add(text)
                    splits[name].append(dict(group_id=key, language=lang, label=label, text=text))

    counts = Counter(ch for row in splits["train"] for ch in row["text"])
    # 两套模型使用同一份训练字符表。按频率降序，同频按码点排序。
    chars = sorted(counts, key=lambda ch: (-counts[ch], ch))
    vocab = {ch: i for i, ch in enumerate(["<PAD>", "<UNK>"] + chars)}
    stats = dict(seed=SEED, sha256=hashlib.sha256(raw).hexdigest(), records=len(records),
                 groups=len(groups), units=len(units), vocab_size=len(vocab),
                 conflicts=sum(len(v) > 1 for v in labels.values()),
                 repeated_hwt=len(records)-len(groups), repeated_lgt=len(records)-len(owner))
    for name, rows in splits.items():
        stats[name] = dict(documents=len(rows), characters=sum(len(r["text"]) for r in rows),
                           by_language_label=dict(Counter(f"{r['language']}:{r['label']}" for r in rows)))
    return splits, manifest, vocab, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    splits, manifest, vocab, stats = prepare()
    if not args.check:
        OUT.mkdir(parents=True, exist_ok=True)

    def save_or_check(filename, content):
        path = OUT / filename
        if args.check:
            if path.read_text(encoding="utf8") != content:
                raise ValueError(f"文件与原始数据重算结果不一致 {filename}")
        else:
            temp = path.with_suffix(".tmp")
            temp.write_text(content, encoding="utf8")
            temp.replace(path)

    for name, rows in splits.items():
        save_or_check(name + ".jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for name, obj in [("manifest", manifest), ("vocab", vocab), ("stats", stats)]:
        save_or_check(name + ".json", json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))
    print(json.dumps(stats, ensure_ascii=False))
    if args.check:
        texts, units = set(), set()
        for name in splits:
            rows = [json.loads(line) for line in (OUT / (name + ".jsonl")).read_text().splitlines()]
            current = {r["text"] for r in rows}
            group_units = {manifest[r["group_id"]]["unit"] for r in rows}
            if len(current) != len(rows) or texts & current or units & group_units:
                raise ValueError("重复文本或同源组泄漏")
            texts.update(current)
            units.update(group_units)
            if name == "train" and set("".join(current)) != set(vocab) - {"<PAD>", "<UNK>"}:
                raise ValueError("词表与训练集不一致")
        print("PASS: reproducible files, disjoint groups and texts, train-only vocabulary")


if __name__ == "__main__":
    main()
