"""Replay exported validation scores one at a time and rehearse the P7 ZIP format."""

import argparse
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from .metrics import best_threshold
from .pack import pack
from .predict import Predictor
from .run import digest, dump, experiment_id


def interior_cut(scores, threshold):
    """Keep the validation decisions while avoiding a tie on the CPU/GPU boundary."""
    upper = min((s for s in scores if s > threshold), default=None)
    if upper is None or threshold < min(scores):
        return threshold
    midpoint = threshold + (upper - threshold) / 2
    return midpoint if midpoint < upper else threshold


def check_text(path, texts, rows, seed, model):
    """Smoke-test both classes of each language from the validation export."""
    import torch
    from .reference import ReferenceScorer

    torch.set_num_threads(2)
    if model.meta["model_version"].startswith("cbow-p1-"):
        from .bridge import CharacterScorer
        scorer = CharacterScorer(path / f"cbow-{seed}.pt", model.meta["model_version"])
    else:
        scorer = ReferenceScorer(path / f"twin-{seed}.pt")
    if scorer.version != model.meta["model_version"]:
        raise ValueError("Different reference checkpoint")
    selected = {(r["language"], r["y_true"]): r for r in rows}
    expected = {r["text_id"]: r for r in selected.values()}
    with texts.open(encoding="utf8") as f:
        for record in map(json.loads, f):
            r = expected.pop(record["text_id"], None)
            if r is None:
                continue
            if record["split"] != "val":
                raise ValueError("Expected validation text")
            h, g = scorer.one(record["text"])
            prediction = model.one(r["language"], h, g)
            if (not isclose(h, float(r["L_H"]), abs_tol=1e-5)
                    or not isclose(g, float(r["L_G"]), abs_tol=1e-5)
                    or prediction["label"] != int(r["pred_b0"])
                    or prediction["candidate_label"] != int(r[f"pred:{model.meta['exp_id']}"])):
                raise ValueError("Reference single-passage scoring drift")
    if expected:
        raise ValueError("Incomplete validation text coverage")
    return len(selected)


def verify(directory, out, reference=None, texts=None):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    for name, expected in manifest["outputs_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed result file: {name}")
    out.mkdir(parents=True, exist_ok=False)
    expected_ids = None
    for seed, version in manifest["model_versions"].items():
        with gzip.open(directory / f"val-{seed}.csv.gz", "rt", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        ids = [r["text_id"] for r in rows]
        if len(ids) != 3600 or (expected_ids is not None and ids != expected_ids):
            raise ValueError("Expected identical validation IDs across seeds")
        expected_ids = ids
        for r in rows:
            if (r["split"] != "val" or r["model_version"] != version
                    or float(r["L_H"]) - float(r["L_G"]) != float(r["s"])):
                raise ValueError("Invalid validation row")
        latencies = {}
        for name in manifest["config"]["experiments"]:
            exp = experiment_id(manifest["config"], name, seed)
            model = Predictor(directory / f"{exp}.json", version)
            start = perf_counter()
            for r in rows:
                p = model.one(r["language"], float(r["L_H"]), float(r["L_G"]))
                prob = r[f"p_s:{exp}"]
                if (p["exp_id"] != exp or p["config_version"] != r["config_version"]
                        or p["label"] != int(r["pred_b0"])
                        or p["candidate_label"] != int(r[f"pred:{exp}"])
                        or p["p_s"] != (float(prob) if prob else None)):
                    raise ValueError(f"Prediction drift: {exp} / {r['text_id']}")
            latencies[exp] = round((perf_counter() - start) * 1e6 / len(rows), 2)

        # Diagnostic threshold candidates only. Fit to development data, never test.
        thresholds = {}
        for lang in sorted({r["language"] for r in rows}):
            subset = [r for r in rows if r["language"] == lang]
            values = [float(r["s"]) for r in subset]
            cutoff = best_threshold([int(r["y_true"]) for r in subset], values)
            thresholds[lang] = interior_cut(values, cutoff) if version.startswith("cbow-p1-") else cutoff
        output = [dict(id=r["text_id"], label=int(float(r["s"]) > thresholds[r["language"]]))
                  for r in rows]
        path = out / f"VALIDATION-ONLY-{seed}.zip"
        pack(output, ids, path)
        with ZipFile(path) as archive:
            if (archive.namelist() != ["prediction.json"]
                    or json.loads(archive.read("prediction.json")) != output):
                raise ValueError("ZIP round-trip failed")
        report = dict(model_version=version, status="validation_only", thresholds=thresholds,
                      rows=len(rows), zip_sha256=digest(path), replay_us_per_row=latencies)
        if reference:
            exp = experiment_id(manifest["config"], "K2", seed)
            student = Predictor(directory / f"{exp}.json", version)
            report["raw_text_checks"] = check_text(reference, texts, rows, seed, student)
        print(report)
        dump(out / f"dryrun-{seed}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Also smoke-test local raw text scoring")
    parser.add_argument("--texts", type=Path, default=Path(".local/p1/data/texts.jsonl"))
    args = parser.parse_args()
    verify(args.directory, args.out, args.reference, args.texts)
