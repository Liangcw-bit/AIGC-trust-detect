"""仅从内部 train、val 创建 LOLO。各折单独构建训练词表。"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data"
LANGS = ["Classical Chinese", "Arabic", "Ancient Greek", "Latin"]
def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def main(check):
    base = ROOT / "processed"
    dest = ROOT / "lolo"
    def save(name, content):
        path = dest / name
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, indent=2)
        if check or path.exists():
            require(path.read_text() == content, str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as f:
                f.write(content)

    rows = {s: [json.loads(line) for line in (base / (s+".jsonl")).open()]
            for s in ("train", "val")}
    for i, lang in enumerate(LANGS, 1):
        fold = f"F{i}"
        parts = {s: [r for r in items if r["language"] != lang]
                 for s, items in rows.items()}
        parts["cross"] = [r for r in rows["val"] if r["language"] == lang]
        # 先排除整种语言，再按与 preprocess.py 相同的规则生成词表。
        counts = Counter(c for r in parts["train"] for c in r["text"])
        chars = ["<PAD>", "<UNK>"] + sorted(counts, key=lambda c: (-counts[c], c))
        vocab = {c:j for j,c in enumerate(chars)}
        save(f"{fold}/vocab.json", vocab)
        seen, texts, stats = set(), set(), {}
        for s, items in parts.items():
            langs = {lang} if s=="cross" else set(LANGS)-{lang}
            n = 700 if s=="train" else 150
            expected = {(l,y): n*(1 if y==0 else 5) for l in langs for y in (0,1)}
            require(Counter((r["language"],r["label"]) for r in items)==expected,s)
            groups = Counter(r["group_id"] for r in items)
            unique = {r["text"] for r in items}
            require(set(groups.values())=={6} and seen.isdisjoint(groups)
                    and texts.isdisjoint(unique) and len(unique)==len(items), "leak")
            seen.update(groups)
            texts.update(unique)
            valid = total = empty = 0
            # 训练行在每一折均由本折词表完全覆盖；验证时未知字符必须保留类别。
            for r in items:
                t = r["text"]
                k = [c != " " for c in t]
                m = [c in counts and c != " " for c in t]
                valid += sum(m)
                total += sum(k)
                empty += int(not any(m))
            if s=="train":
                require(valid==total,"train OOV")
            stats[s] = dict(docs=len(items), groups=len(groups), valid=valid,
                            nonspace=total, no_char_target=empty)
            save(f"{fold}/{s}.jsonl", "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items))
        save(f"{fold}/stats.json",dict(held_out=lang,vocab=len(vocab),splits=stats))
        print("PASS",fold,lang,len(vocab),stats["val"],stats["cross"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true",help="只读重算并逐文件比较")
    main(p.parse_args().check)
