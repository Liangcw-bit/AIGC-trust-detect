"""Build and verify the frozen Task 2 release from the official train file."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from .audit import audit
from .core import assign, build, normalize
from .reports import near, report

RAW = Path("data/2_train.json")
SHA = "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840"
PARTS = ("train", "val", "holdout")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(out):
    def save(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                            indent=2) + "\n", encoding="utf8", newline="\n")

    if digest(RAW) != SHA:
        raise ValueError("Unexpected training file SHA256. Review version before freezing.")
    rows = json.loads(RAW.read_bytes())
    counts = Counter(normalize(r["HWT"]) for r in rows)
    if len(counts) != 4000 or set(counts.values()) != {5}:
        raise ValueError("Expected 4000 x 5")
    samples, conflicts, groups = build(rows)
    matches = near(samples)
    assign(samples, Counter(s["group"] for s in samples if s["label"] == 0), matches)
    parts = {s["id"]: s["split"] for s in samples}
    for pair in matches:
        pair["cross_split"] = parts[pair["id1"]] != parts[pair["id2"]]
        if pair["cross_split"]:
            raise ValueError("Near duplicate crosses partitions")
    checks = audit(rows, samples, conflicts, groups)
    stats, unk, vocab = report(samples)
    for part, target in zip(PARTS, (700, 150, 150)):
        for lang in ("Arabic", "Latin", "Classical Chinese", "Ancient Greek"):
            if [stats[part][lang][k]["docs"] for k in "01"] != [target, 5 * target]:
                raise ValueError(f"Unexpected stratum {part} {lang}")
        with (out / (part + ".jsonl")).open("w", encoding="utf8", newline="\n") as f:
            for s in samples:
                if s["split"] == part:
                    print(json.dumps(s, sort_keys=True, ensure_ascii=False), file=f)
    save("split.json", [{k: s[k] for k in ("id", "label", "group", "language", "split")}
                        for s in samples])
    save("conflicts.json", conflicts)
    save("stats.json", stats)
    save("unk.json", unk)
    save("reference_vocab.json", vocab)
    checks.update(near_pairs=len(matches), near_cross_split=sum(x["cross_split"] for x in matches),
                  vocab_chars=len(vocab)-2, normalized_changes={
                      k: sum(normalize(r[k]) != r[k] for r in rows) for k in ("HWT","LGT")})
    save("near.json", matches)
    save("audit.json", checks)
    save("manifest.json", dict(seed=42, raw_sha256=SHA, version=1,
                               files={p.name: digest(p) for p in out.iterdir()},
                               code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}))
    print(checks, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("data/frozen"))
    args = parser.parse_args()
    if not args.verify and args.out.exists():
        parser.error("Destination exists. Use --verify or a new --out path.")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        make(stage)
        if args.verify:
            if {p.name: digest(p) for p in stage.iterdir()} != {
                    p.name: digest(p) for p in args.out.iterdir()}:
                raise ValueError("Release differs from fresh build")
            print("Verified all files against a fresh build.")
        else:
            stage.rename(args.out)


if __name__ == "__main__":
    main()
