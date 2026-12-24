"""Train the KD-L grid, exporting validation predictions and portable checkpoints."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

from .data import load_scores, load_split, load_teacher
from .metrics import best_threshold, evaluate, score
from .model import Student, train


def experiment_id(config, name, seed):
    return f"{config.get('prefix', '')}{name}-seed{seed}"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def select(val, raw, probs, b0_threshold):
    """Search one student threshold. Disabled languages retain frozen B0 decisions."""
    off = [i for i in val if i not in probs]
    fixed = score([val[i].label for i in off], [raw[i] for i in off], b0_threshold) if off else None
    tau = best_threshold([val[i].label for i in probs], list(probs.values()), fixed=fixed)
    pred = {i: int(probs[i] > tau if i in probs else raw[i] > b0_threshold) for i in val}
    return tau, pred


def run_seed(samples, enabled, targets, scores, version, config, seed, out):
    from .fusion_check import check

    val = {i: s for i, s in samples.items() if s.split == "val"}
    raw = {i: scores[i][0] - scores[i][1] for i in val}
    tau = best_threshold([s.label for s in val.values()], list(raw.values()))
    rows = {i: dict(text_id=i, language=s.language, split="val", y_true=s.label,
                    model_version=version, config_version=config["version"],
                    L_H=scores[i][0], L_G=scores[i][1], s=raw[i],
                    pred_b0=int(raw[i] > tau)) for i, s in val.items()}
    results = {"B0-zero": evaluate(val, raw, 0.), "B0": evaluate(val, raw, tau)}
    for name, params in config["experiments"].items():
        exp_id = experiment_id(config, name, seed)
        options = dict(seed=seed, lr=config["lr"], epochs=config["epochs"], **params)
        model = train(samples, scores, targets, enabled, **options)
        # Use the deployable CPU implementation for every validation prediction.
        student = Student.from_dict(model.to_dict())
        probs = {i: student.predict(s.language, *scores[i]) for i, s in val.items()
                 if s.language in enabled}
        threshold, pred = select(val, raw, probs, tau)
        results[name] = evaluate(val, pred, .5)
        for lang, stats in results[name].items():
            stats["threshold"] = threshold if lang in enabled or lang == "overall" else tau
        for i, row in rows.items():
            row[f"p_s:{exp_id}"] = probs.get(i)
            row[f"pred:{exp_id}"] = pred[i]
        dump(out / f"{exp_id}.json", dict(exp_id=exp_id, config_version=config["version"],
             model_version=version, options=options, b0_threshold=tau, student_threshold=threshold,
             student=student.to_dict(), status="validation_only"))
    data = table(list(rows.values())).encode()
    (out / f"val-{seed}.csv.gz").write_bytes(gzip.compress(data, mtime=0))
    ids = [experiment_id(config, name, seed) for name in config["experiments"]]
    return results, check(val, rows, ids)


def summarize(reports, config, out):
    experiments, summary, matrices = [], [], []
    first = next(iter(reports.values()))
    for name, slices in first.items():
        for seed, result in reports.items():
            metrics = result[name]
            exp_id = experiment_id(config, name, seed)
            for language, row in metrics.items():
                matrices.append(dict(exp_id=exp_id, language=language, **row))
            per_lang = {k: v["macro_f1"] for k, v in metrics.items() if k != "overall"}
            experiments.append(dict(exp_id=exp_id, owner="P5", date=date.today().isoformat(),
                split_seed="p6-split-v1-2026", model=name, config=config["version"],
                val_macro_f1_overall=metrics["overall"]["macro_f1"],
                val_macro_f1_per_lang=json.dumps(per_lang), holdout_macro_f1="",
                decision="validation_only", notes="P2 review pending"))
        for lang in slices:
            values = [r[name][lang]["macro_f1"] for r in reports.values()]
            delta = [v - r["B0"][lang]["macro_f1"] for v, r in zip(values, reports.values())]
            summary.append(dict(model=name, language=lang, mean=statistics.mean(values),
                                sd=statistics.stdev(values), delta_b0=statistics.mean(delta),
                                min_delta_b0=min(delta)))
    for file, rows in [("experiments", experiments), ("summary", summary), ("metrics", matrices)]:
        (out / f"{file}.csv").write_text(table(rows), encoding="utf8")
    print(table([r for r in summary if r["language"] == "overall"]))


def run(root, score_dir, config_path, out):
    import sklearn
    import torch

    torch.set_num_threads(1)
    config = json.loads(config_path.read_bytes())
    if config["seeds"] != [42, 43, 44]:
        raise ValueError("Expected all three paired seeds")
    split = root / "p1/reports/split.json"
    samples = load_split(split)
    if Counter(s.split for s in samples.values()) != {"train": 16800, "val": 3600}:
        raise ValueError("Unexpected P1 split counts")
    enabled, targets = load_teacher(root, samples)
    inputs = {f: digest(root / f) for f in ("p1/reports/split.json", "teacher_gate.json",
                                           "teacher_soft_labels.csv")}
    reports, versions, fusion = {}, {}, []
    out.mkdir(exist_ok=False, parents=True)
    for seed in config["seeds"]:
        path = score_dir / f"scores-{seed}.csv"
        version, scores = load_scores(path, samples)
        if config["version"] == "p1-cbow-v1":
            report = json.loads((score_dir / f"train-{seed}.json").read_bytes())
            if (version != report["model_version"] or not version.startswith(f"cbow-p1-seed{seed}-")
                    or report["checkpoint_sha256"] != digest(score_dir / f"cbow-{seed}.pt")
                    or inputs["p1/reports/split.json"] != "b12cd50c6e086ba9974eb3ff4fc7efa3c4df96d0e1488d8abd430fe11c944cb2"):
                raise ValueError("Unexpected P1 split, seed or Character CBOW checkpoint")
        if version in versions.values():
            raise ValueError("Expected a distinct B0 model version per seed")
        versions[seed] = version
        inputs[path.name] = digest(path)
        reports[seed], checks = run_seed(samples, enabled, targets, scores, version, config, seed, out)
        fusion.extend(dict(seed=seed, **row) for row in checks)
    (out / "fusion_cv.csv").write_text(table(fusion), encoding="utf8")
    summarize(reports, config, out)
    dump(out / "manifest.json", dict(config=config, torch=torch.__version__, sklearn=sklearn.__version__,
         model_versions=versions,
         enabled=sorted(enabled), n_targets=len(targets), inputs_sha256=inputs,
         outputs_sha256={p.name: digest(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/p1"))
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/p5.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.scores, args.config, args.out)
