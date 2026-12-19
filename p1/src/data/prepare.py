"""Build and verify the frozen Task 2 release from the official train file."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from .audit import check_p6, quarantine, require
from .core import build, SEED
from .reports import near, report

SHA = "260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840"
PARTS = ("train", "val", "holdout")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make(raw, root, out):
    def save(name, obj):
        text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)
        (out / name).write_text(text + "\n", encoding="utf8", newline="\n")

    require(digest(raw) == SHA, "unexpected official train SHA-256")
    rows = json.loads(raw.read_bytes())
    samples = build(rows)
    checks = check_p6(root, samples)
    matches = near(samples)
    flags, eligible = quarantine(samples, matches)
    require(len(flags) == 1 and len(flags[0]["text_ids"]) == 6 and
            len(eligible) == 3594, "review near-duplicate policy")
    stats, unk, vocab = report(samples)
    checks.update(raw_pairs=len(rows), removed_hwt_repetitions=len(rows)-4000,
                  near_pairs=len(matches), near_cross_split=sum(m["cross_split"] for m in matches),
                  flagged_groups=len(flags), eligible_holdout=len(eligible),
                  vocab_chars=len(vocab)-2,
                  split_counts={k: sum(s["split"] == k for s in samples) for k in PARTS})
    save("audit.json", checks)
    save("split.json", [{k: s[k] for k in ("id", "label", "group", "language", "split")}
                        for s in samples])
    save("near.json", matches)
    save("holdout_flags.json", flags)
    save("holdout_eligible.json", eligible)
    save("stats.json", stats)
    save("unk.json", unk)
    save("reference_vocab.json", vocab)
    inputs = ["data/split.json", "data/texts.jsonl", "data/groups.jsonl", *checks["teachers"]]
    save("manifest.json", dict(version=2, seed=SEED, raw_sha256=SHA,
                               p6_inputs={name: digest(root / name) for name in inputs},
                               files={p.name: digest(p) for p in out.iterdir()},
                               code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}))
    print(checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("../raw_data/2_train.json"))
    parser.add_argument("--p6", type=Path, default=Path(".."))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and args.out.exists():
        parser.error("Use --verify or choose a new --out directory.")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        make(args.raw, args.p6, stage)
        if args.verify:
            for p in stage.iterdir():
                require(digest(p) == digest(args.out / p.name), "mismatch: " + p.name)
            print("All regenerated reports match.")
        else:
            stage.rename(args.out)


if __name__ == "__main__":
    main()
