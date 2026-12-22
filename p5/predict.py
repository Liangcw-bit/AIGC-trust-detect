"""Score a single P3/P4 loss pair locally. No training data or teacher needed."""

import argparse
import json
import math
from pathlib import Path

from .model import Student


class Predictor:
    def __init__(self, checkpoint: Path, model_version: str):
        data = json.loads(checkpoint.read_bytes())
        if data["model_version"] != model_version:
            raise ValueError("B0 model version does not match student checkpoint")
        self.student = Student.from_dict(data["student"])
        self.tau = data["b0_threshold"]
        self.cut = data["student_threshold"]
        if not all(math.isfinite(v) for v in (self.tau, self.cut)):
            raise ValueError("Invalid threshold")
        self.meta = {k: data[k] for k in ("exp_id", "config_version", "model_version", "status")}

    def one(self, language: str, L_H: float, L_G: float) -> dict:
        """Expose candidate p_s for P7. The default label stays on B0 pending G2/G3."""
        if not all(math.isfinite(x) and x >= 0 for x in (L_H, L_G)):
            raise ValueError("Expected nonnegative finite B0 losses")
        label = int(L_H - L_G > self.tau)
        prob = None
        if language in self.student.languages:
            prob = self.student.predict(language, L_H, L_G)
        return dict(**self.meta, p_s=prob, label=label,
                    candidate_label=label if prob is None else int(prob > self.cut))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--lh", required=True, type=float)
    parser.add_argument("--lg", required=True, type=float)
    args = parser.parse_args()
    scorer = Predictor(args.checkpoint, args.model_version)
    print(json.dumps(scorer.one(args.language, args.lh, args.lg), allow_nan=False))
