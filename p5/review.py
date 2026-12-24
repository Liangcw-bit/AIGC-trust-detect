"""Check fold predictions with P2's evaluator, without registering or retuning them."""

import argparse
import csv
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .data import load_split
from .fusion_check import crossfit
from .metrics import evaluate
from .run import digest, dump, experiment_id, table


def summarize(rows):
    values = defaultdict(dict)
    for row in rows:
        values[row["model"], row["language"]][row["seed"]] = row["macro_f1"]
    for (name, lang), scores in values.items():
        if name.startswith("A+"):
            base = "A-global" if name == "A+B0" else "A+B0"
        elif name.startswith("A-"):
            base = "A-global"
        else:
            base = "B0-lang"
        delta = [v - values[base, lang][seed] for seed, v in scores.items()]
        yield dict(model=name, language=lang, mean=statistics.mean(scores.values()),
                   sd=statistics.stdev(scores.values()), baseline=base,
                   delta=statistics.mean(delta), min_delta=min(delta),
                   wins=sum(v > 0 for v in delta))


def review(split, directory, control_dir, export, out):
    # Import the pinned upstream script from its isolated extraction, never its main/registry.
    from evaluate import evaluate as p2_evaluate

    manifest = json.loads((directory / "manifest.json").read_bytes())
    if digest(split) != manifest["inputs_sha256"]["p1/reports/split.json"]:
        raise ValueError("P1 split does not match KD results")
    val = {k: s for k, s in load_split(split).items() if s.split == "val"}
    export.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    metrics, standalone = [], []
    for seed, version in manifest["model_versions"].items():
        a_path = control_dir / f"A-{seed}.json"
        payload = (a_path.read_bytes() if a_path.exists()
                   else gzip.decompress(a_path.with_suffix(".json.gz").read_bytes()))
        control = json.loads(payload)
        if control["split_sha256"] != digest(split) or control["exp_id"] != f"P5-P1-A-seed{seed}":
            raise ValueError("A control split or seed mismatch")
        standalone_path = export / f"P5-P1-A-seed{seed}.json"
        dump(standalone_path, control)
        standalone.append(p2_evaluate(standalone_path, split))
        path = directory / f"val-{seed}.csv.gz"
        if digest(path) != manifest["outputs_sha256"][path.name]:
            raise ValueError("Changed validation scores")
        with gzip.open(path, "rt", encoding="utf8") as f:
            records = list(csv.DictReader(f))
        rows = {}
        for r in records:
            key = r["text_id"]
            if (key in rows or key not in val or r["split"] != "val" or r["model_version"] != version
                    or r["language"] != val[key].language or int(r["y_true"]) != val[key].label):
                raise ValueError("Misaligned validation rows")
            rows[key] = {"s": float(r["s"])}
            for name in manifest["config"]["experiments"]:
                exp = experiment_id(manifest["config"], name, seed)
                prob = r[f"p_s:{exp}"]
                if bool(prob) != (val[key].language in manifest["enabled"]):
                    raise ValueError("Student coverage mismatch")
                rows[key]["p_s:" + name] = float(prob) if prob else None
        margins = crossfit(val, rows, manifest["config"]["experiments"], control["scores"])
        for name, scores in margins.items():
            exp = f"P5-cbow-p1-cv-{name}-seed{seed}"
            result = export / f"{exp}.json"
            dump(result, dict(exp_id=exp, model=name, owner="P5", config=version,
                              split_seed="p6-split-v1-2026", split_sha256=control["split_sha256"],
                              source_sha256=control["source_sha256"], scores=scores))
            # P2's zero column exactly preserves the four-fold cutoffs. Ignore its tuned column.
            independent = p2_evaluate(result, split)
            for lang, stats in evaluate(val, scores, 0.).items():
                other = independent["zero"][lang]
                if (abs(stats["macro_f1"] - other["macro"]) > 1e-12 or other["matrix"] !=
                        [[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]]):
                    raise ValueError(f"P2 disagreement: {exp}/{lang}")
                metrics.append(dict(seed=seed, model=name, language=lang, **stats,
                                    scores_sha256=independent["scores_sha256"]))
        # Keep the P1-aligned control scores so P7 can reproduce all comparisons.
        (out / f"A-{seed}.json.gz").write_bytes(gzip.compress(json.dumps(control).encode(), mtime=0))
    dump(out / "A-validation.json", standalone)
    summary = list(summarize(metrics))
    (out / "cv_metrics.csv").write_text(table(metrics), encoding="utf8")
    (out / "cv_summary.csv").write_text(table(summary), encoding="utf8")
    print(table([r for r in summary if r["language"] == "overall"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path(".local/p1/p1/reports/split.json"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.split, args.directory, args.control, args.export, args.out)
