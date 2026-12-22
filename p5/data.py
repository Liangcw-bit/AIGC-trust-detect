"""Read frozen P1, P6 and B0 artifacts. Only text IDs join the three tables."""

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    id: str
    group: str
    language: str
    label: int
    split: str


@dataclass(frozen=True)
class Target:
    prob: float
    agreement: float


def load_split(path: Path) -> dict[str, Sample]:
    """Check the P1 manifest before excluding holdout IDs from all downstream joins."""
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list):
        raise ValueError("Expected the per-text P1 manifest (p1/reports/split.json)")
    samples = {}
    groups = defaultdict(list)
    for row in rows:
        try:
            s = Sample(**row)
        except TypeError as exc:
            raise ValueError(f"Invalid P1 manifest entry: {exc}") from exc
        if (not all(isinstance(v, str) and v.strip() for v in (s.id, s.group, s.language))
                or s.id in samples or s.split not in ("train", "val", "holdout")
                or type(s.label) is not int or s.label not in (0, 1)
                or (s.id == s.group) != (s.label == 0)):
            raise ValueError(f"Invalid or duplicate P1 sample: {s.id}")
        samples[s.id] = s
        groups[s.group].append(s)

    for group, members in groups.items():
        if (len(members) != 6 or sum(s.label for s in members) != 5
                or len({(s.language, s.split) for s in members}) != 1):
            raise ValueError(f"Invalid 1:5 group or partition leakage: {group}")
    train = {s.language for s in samples.values() if s.split == "train"}
    if not train or train != {s.language for s in samples.values() if s.split == "val"}:
        raise ValueError("Expected train and val for each development language")
    return {k: s for k, s in samples.items() if s.split != "holdout"}


def _aligned_rows(path, expected, required):
    """Join one CSV row per expected sample, validating redundant metadata if present."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        missing = {"split", "language", *required} - set(fields)
        if missing or not ({"id", "text_id"} & set(fields)) or len(set(fields)) != len(fields):
            raise ValueError(f"{path}: need unique headers and text_id or id, missing {sorted(missing)}")
        seen = set()
        for row in reader:
            key = row.get("text_id", row.get("id"))
            if key not in expected or key in seen or None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: unexpected, duplicate or malformed row {key}")
            seen.add(key)
            s = expected[key]
            if (s.split not in ("train", "val") or row["split"] != s.split
                    or row["language"] != s.language or row.get("id", key) != key
                    or row.get("group_id", s.group) != s.group
                    or row.get("y_true", str(s.label)) != str(s.label)):
                raise ValueError(f"{path}:{reader.line_num}: P1 metadata mismatch for {key}")
            yield s, row
        if len(seen) != len(expected):
            raise ValueError(f"{path}: missing {len(expected) - len(seen)} rows")


def load_teacher(root: Path, samples: dict[str, Sample]) -> tuple[set[str], dict[str, Target]]:
    """Use only the gated E4 train snapshot. No E3, E5 or replacement labels."""
    gate = json.loads((root / "teacher_gate.json").read_bytes())
    if (gate.get("schema") != "p6-teacher-gate-v1"
            or gate.get("G0_status") != "allowed_offline_distill"
            or gate.get("test_data_used") is not False or gate.get("holdout_used") is not False):
        raise ValueError("P6 G0 or data provenance check failed")
    languages = gate["languages"]
    if (set(languages) != {s.language for s in samples.values()}
            or any(type(g.get("soft_label_enabled")) is not bool for g in languages.values())):
        raise ValueError("P6 G1 language gates are incomplete")
    enabled = {lang for lang, g in languages.items() if g["soft_label_enabled"]}
    expected = {s.id: s for s in samples.values() if s.split == "train" and s.language in enabled}
    if (not expected or enabled != set(gate["summary"]["E4_languages"])
            or len(expected) != gate["summary"]["E4_n_texts"]):
        raise ValueError("P6 E4 summary does not match P1 train and G1")

    required = {"text_id", "group_id", "y_true", "teacher_gate", "gate_tier", "teacher_status",
                "model", "prompt_id", "prompt_sha", "n_requested", "n_valid", "n_ai",
                "p_ai_smooth", "majority_frac"}
    targets = {}
    for s, row in _aligned_rows(root / "teacher_soft_labels.csv", expected, required):
        if (row["teacher_gate"] != "soft_label_enabled" or row["teacher_status"] != "ok"
                or row["gate_tier"] not in ("A", "B") or row["gate_tier"] != languages[s.language]["tier"]
                or row["model"] != gate["model"] or row["prompt_id"] != gate["prompt_id"]
                or row["prompt_sha"] != gate["prompt_sha_by_language"][s.language]):
            raise ValueError(f"P6 gate, status or prompt mismatch for {s.id}")
        n, ai = int(row["n_valid"]), int(row["n_ai"])
        target = Target(float(row["p_ai_smooth"]), float(row["majority_frac"]))
        # P6 E4 uses ten votes, alpha=0.5 and rounds probabilities to four decimals.
        if (n != 10 or int(row["n_requested"]) != n or not 0 <= ai <= n
                or not math.isclose(target.prob, (ai + 0.5) / (n + 1), abs_tol=5e-5)
                or target.agreement != max(ai, n - ai) / n):
            raise ValueError(f"Inconsistent P6 E4 vote counts or target for {s.id}")
        targets[s.id] = target
    return enabled, targets


def load_scores(path: Path, samples: dict[str, Sample]) -> tuple[str, dict[str, tuple[float, float]]]:
    """Require all development texts from a single B0 model version."""
    scores = {}
    versions = set()
    for s, row in _aligned_rows(path, samples, {"L_H", "L_G", "model_version"}):
        h, g = float(row["L_H"]), float(row["L_G"])
        if not all(math.isfinite(v) and v >= 0 for v in (h, g)):
            raise ValueError(f"Invalid B0 cross-entropy for {s.id}")
        if "s" in row and not math.isclose(float(row["s"]), h - g, abs_tol=2e-6):
            raise ValueError(f"B0 score disagrees with L_H - L_G for {s.id}")
        versions.add(row["model_version"].strip())
        scores[s.id] = h, g
    if len(versions) != 1 or "" in versions:
        raise ValueError("Expected one non-empty B0 model_version")
    return versions.pop(), scores
