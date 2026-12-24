"""Self-contained P5 single-passage inference and P7-compatible prediction packaging."""
import argparse
import gzip
import json
import math
from pathlib import Path
import unicodedata

import numpy as np

from .baseline import character_features
from .pack import pack
from .run import digest
from .style import tree_score
from .style_data import extended


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


class Detector:
    def __init__(self, root=Path("p5_results/style2")):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_bytes())
        for file in ("detector.json.gz", "svm.npz"):
            if digest(root / file) != manifest["outputs_sha256"][file]:
                raise ValueError(f"Model hash mismatch: {file}")
        with gzip.open(root / "detector.json.gz", "rt") as f:
            self.state = json.load(f)
        self.vectorizer = character_features()
        with np.load(root / "svm.npz", allow_pickle=False) as data:
            self.vectorizer[1].idf_ = data["idf"]
            self.coef = data["coef"]
            self.bias = data["bias"].item()

    def one(self, language, text):
        """Label depends only on the current input. No record ID or corpus state."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected one non-empty passage")
        cfg = self.state
        values = extended(text)
        vector = [values[k] for k in cfg["features"]]
        if language in cfg["languages"]:
            route = "A+style"
            matrix = self.vectorizer.transform([normalize(text)])
            a = (matrix @ self.coef).item() + self.bias
            z = tree_score(cfg["style"], vector)
            p = 1 / (1 + math.exp(-z))
            w = cfg["fusion"]["weight"]
            score = a*w[0] + z*w[1] + cfg["fusion"]["bias"]
        else:
            route = "forest"
            # sklearn's tree traversal casts numeric inputs to float32.
            p = tree_score(cfg["forest"], np.asarray(vector, dtype=np.float32).tolist())
            score = p
        return dict(label=int(score > cfg["thresholds"][route]), route=route, score=float(score),
                    p_s=float(p), config_version=cfg["schema"], exp_id=cfg["exp_id"])


def predict(records, detector, out):
    ids, predictions = [], []
    for row in records:
        result = detector.one(row.get("language"), row["text"])
        ids.append(row["id"])
        predictions.append(dict(id=row["id"], label=result["label"]))
    pack(predictions, ids, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("p5_results/style2"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    predict(json.loads(args.input.read_bytes()), Detector(args.root), args.out)
